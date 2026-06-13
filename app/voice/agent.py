r"""
app/voice/agent.py - LiveKit Agents worker for the Thai voice recovery front-end.

Run (web voice; audio transport via LiveKit Cloud, brain/PII/audit all LOCAL):

    .\venv\Scripts\Activate.ps1
    python -m app.voice.agent dev          # dev mode (auto-reload, verbose)
    # or: python -m app.voice.agent start   # production-style

The worker registers with LiveKit and is auto-dispatched into every new room
(no agent_name set). For each call it:
  1. derives session_id = room name  → one RecoveryCase for the whole call,
  2. wires Azure th-TH STT + a BrainLLM (the recovery brain) + Azure th-TH TTS
     + Silero VAD (barge-in),
  3. speaks a static Thai greeting on connect (the brain FSM does NOT greet —
     see README "Greeting decision"),
  4. on RecoveryResponse.should_escalate, speaks the handoff line (already in the
     brain's message) and publishes a non-secret handoff packet on the room data
     channel (the web demo renders it as a handoff view).

Everything except audio runs in this one local process, so the in-memory
case_store stays consistent across all turns of a call.
"""
from __future__ import annotations

import json
import logging

from livekit.agents import (
    Agent,
    AgentSession,
    AudioConfig,
    BackgroundAudioPlayer,
    BuiltinAudioClip,
    JobContext,
    RoomInputOptions,
    RunContext,
    StopResponse,
    WorkerOptions,
    cli,
    function_tool,
    get_job_context,
)
from livekit.plugins import silero

from app.observability import configure_logging
from app.schemas.recovery import RecoveryResponse
from app.services.case_store import get_case_store
from app.voice.brain_llm import BrainLLM
from app.voice.config import get_voice_config
from app.voice.handoff import HANDOFF_TOPIC, build_handoff_packet
from app.voice.providers import build_stt, build_tts
from app.voice.trace import TRACE_TOPIC, build_trace_event

logger = logging.getLogger("app.voice.agent")

# Minimal agent persona text. NOTE: the recovery brain owns its real persona
# (rag_service.SYSTEM_PROMPT); BrainLLM ignores these instructions and reads only
# the latest user utterance. Kept short for the AgentSession contract.
_AGENT_INSTRUCTIONS = (
    "You are the voice front-end for a Thai banking identity-recovery assistant. "
    "The recovery brain produces every reply; do not invent content."
)


# Data-channel topic the web client renders agent bubbles from (the FULL answer +
# citations) — decoupled from the SHORT spoken text / LiveKit agent transcription.
AGENT_ANSWER_TOPIC = "agent_answer"


async def _publish_handoff(room, packet: dict) -> None:
    """Publish the non-secret handoff packet to the room data channel (handoff view)."""
    payload = json.dumps(packet, ensure_ascii=False)
    await room.local_participant.publish_data(payload, topic=HANDOFF_TOPIC, reliable=True)
    logger.info("handoff published: case=%s reason=%s sop=%s",
                packet.get("case_id"), packet.get("reason"), packet.get("recommended_sop"))


async def _publish_agent_text(room, *, text: str, kind: str, sources=None) -> None:
    """Publish the FULL agent text (with citations) to the transcript panel.

    The browser renders agent bubbles from THIS (not LiveKit's agent
    transcription), so the panel shows the complete grounded answer even though
    TTS speaks a short localized version. `kind` is "greeting" or "answer".
    """
    payload = json.dumps(
        {
            "type": "agent_answer",
            "kind": kind,
            "text": text,
            "sources": [
                {"source_file": s.source_file, "category": s.category}
                for s in (sources or [])
            ],
        },
        ensure_ascii=False,
    )
    await room.local_participant.publish_data(payload, topic=AGENT_ANSWER_TOPIC, reliable=True)


async def _publish_trace(room, event: dict) -> None:
    """Publish a per-turn audit-timeline event to the trace panel (read-only).

    Same data-channel mechanism as the handoff panel, on its own topic; the web
    client dispatches by topic/type. Built from existing turn-result + case
    observability — no brain changes.
    """
    payload = json.dumps(event, ensure_ascii=False)
    await room.local_participant.publish_data(payload, topic=TRACE_TOPIC, reliable=True)
    logger.info("trace published: turn=%s state=%s escalate=%s",
                event.get("turn"), event.get("state"), event.get("escalate", {}).get("flag"))


@function_tool
async def transfer_to_human(context: RunContext, summary: str, sop: str, reason: str) -> None:
    """Transfer the conversation to a human agent.

    Registered on the Agent to demonstrate the explicit-handoff tool pattern. In
    this build the brain decides escalation deterministically (FSM/guards), so the
    handoff is normally triggered imperatively from BrainLLM.on_response via the
    same publish path; this tool is the LLM-callable equivalent and publishes an
    equivalent packet, then stops further generation.
    """
    ctx = get_job_context()
    packet = {
        "type": HANDOFF_TOPIC,
        "session_id": ctx.room.name,
        "reason": reason,
        "recommended_sop": sop,
        "handoff_message": summary,
    }
    await _publish_handoff(ctx.room, packet)
    raise StopResponse()


async def entrypoint(ctx: JobContext) -> None:
    cfg = get_voice_config()
    cfg.validate()  # fail fast with a clear message if any env is missing

    await ctx.connect()
    session_id = ctx.room.name  # stable across the whole call
    logger.info("voice call connected: room/session=%s", session_id)

    # Handoff side-effect fired by the brain on should_escalate.
    async def on_response(response: RecoveryResponse) -> None:
        packet = build_handoff_packet(session_id, response)
        await _publish_handoff(ctx.room, packet)

    # Every turn (EARLY, before localize/verbalize): publish the FULL answer +
    # citations to the transcript panel so it updates promptly with the ORIGINAL
    # formatted text (e.g. "฿12,500.75"), even though TTS speaks a shorter,
    # number-verbalized version.
    async def on_turn(response: RecoveryResponse, user_text: str) -> None:
        await _publish_agent_text(ctx.room, text=response.message, kind="answer",
                                  sources=response.sources)

    # Every turn (AFTER the spoken text is finalized): publish a read-only
    # audit-timeline trace event. `tts_original`/`tts_spoken` are the pre/post
    # verbalizer strings → the trace's `tts` node audits exactly what numbers were
    # voiced. (escalation reason + turn no come from the case observability, the
    # same source handoff.py reads.)
    async def on_trace(response: RecoveryResponse, user_text: str,
                       tts_original: str, tts_spoken: str, ack_info: dict) -> None:
        case = get_case_store().get_by_session(session_id)
        event = build_trace_event(
            response,
            turn_no=(case.turn_count if case else 0),
            user_text=user_text,
            escalation_reason=(case.escalation_reason if case else None),
            tts_original=tts_original,
            tts_spoken=tts_spoken,
            ack=ack_info,
        )
        await _publish_trace(ctx.room, event)

    brain = BrainLLM(
        session_id=session_id,
        user_id=None,  # demo: server derives cust_{session_id}; IDOR overwrite protects
        filler_text=cfg.filler_text,
        filler_delay_ms=cfg.filler_delay_ms,
        # Contextual-ack filler (VOICE_ACK_MODE=static restores the prior
        # static-filler behaviour exactly; see app/voice/ack_filler.py).
        ack_mode=cfg.ack_mode,
        ack_timeout=cfg.ack_timeout,
        spoken_localizer=cfg.spoken_localizer,
        spoken_offer_text=cfg.spoken_offer_text,
        on_response=on_response,
        on_turn=on_turn,
        on_trace=on_trace,
    )

    session = AgentSession(
        stt=build_stt(cfg),
        llm=brain,
        tts=build_tts(cfg),
        # Reuse the single tuned VAD loaded in prewarm() (its min_silence /
        # activation_threshold come from cfg) — the params live in exactly one place.
        vad=ctx.proc.userdata["vad"],
        allow_interruptions=True,       # barge-in: user speech cancels in-flight TTS+turn
        # VAD endpointing (NOT the multilingual turn-detector — it has no Thai support).
        # All knobs are env-tunable (VOICE_*; see app/voice/config.py) for live A/B:
        # endpointing_delay = trailing-silence wait before finishing the turn (so
        # natural Thai pauses don't cut the user off); interruption_duration = min
        # speech to count as a real barge-in (filters coughs/back-channel "ครับ/ค่ะ").
        turn_detection="vad",
        min_endpointing_delay=cfg.endpointing_delay,
        min_interruption_duration=cfg.interruption_duration,
    )

    agent = Agent(instructions=_AGENT_INSTRUCTIONS, tools=[transfer_to_human])

    # ── Krisp BVC noise cancellation on the inbound (caller) audio ──
    # NOTE: BVC is a LiveKit Cloud feature — the plugin model is licensed for
    # LiveKit Cloud projects only; a self-hosted / BYOC LiveKit deployment needs
    # a separate Krisp license (recorded in docs/BACKLOG.md). Imported inside the
    # toggle so VOICE_BVC_ENABLED=false is byte-for-byte the prior behaviour.
    # ⚠️ "not authenticated" / "failed to initialize the audio filter": the filter
    # validates the Cloud project's entitlement in the NATIVE layer when the
    # caller's audio stream starts (AFTER session.start — not catchable here).
    # It is a WARNING-level degradation: the rust SDK falls back to passing
    # unfiltered frames through, the call continues (livekit/agents#4369; no
    # upstream fix). Python BVC() is just an options object — auth/timing can't
    # be influenced from this code; check the LiveKit Cloud project's noise-
    # cancellation entitlement (Krisp is billed) and the machine clock if seen.
    start_kwargs: dict = {}
    if cfg.bvc_enabled:
        # Fail-open: BVC is an inbound-only enhancement — if the plugin import or
        # model load fails, continue WITHOUT noise cancellation rather than
        # killing the call (main audio must never depend on an optional extra).
        try:
            from livekit.plugins import noise_cancellation

            start_kwargs["room_input_options"] = RoomInputOptions(
                noise_cancellation=noise_cancellation.BVC()
            )
            logger.info("Krisp BVC noise cancellation enabled on inbound audio")
        except Exception:
            start_kwargs.pop("room_input_options", None)
            logger.exception("BVC unavailable — continuing WITHOUT noise cancellation")

    await session.start(agent=agent, room=ctx.room, **start_kwargs)

    # ── Soft keyboard-typing SFX during the agent's "thinking" state ──
    # Framework-managed (BackgroundAudioPlayer subscribes to agent_state_changed):
    # plays when state → "thinking" (user turn committed → reply audio starts) and
    # stops/fades the moment the agent starts speaking. Because the filler/ack is
    # part of the same reply stream, the SFX covers the FIRST gap (~0.7-1.5s up to
    # the filler), not the long post-filler brain wait (state is "speaking" then).
    # ⚠️ This publishes a SECOND audio track ("background_audio") — it does NOT
    # mix into the voice track. The web client must therefore attach one element
    # per track (see web/app.js TrackSubscribed); a single shared <audio> element
    # plays only the last-attached track → the voice goes silent.
    if cfg.thinking_sfx_enabled:
        # Fail-open: the SFX is a nicety — if the clip/track setup fails, log and
        # continue so the greeting + TTS voice are unaffected.
        try:
            background_audio = BackgroundAudioPlayer(
                thinking_sound=AudioConfig(
                    BuiltinAudioClip.KEYBOARD_TYPING,
                    volume=cfg.thinking_sfx_volume,
                    fade_in=0.2,
                    fade_out=0.2,
                ),
            )
            await background_audio.start(room=ctx.room, agent_session=session)
            logger.info("thinking SFX enabled (keyboard typing, volume=%.2f)",
                        cfg.thinking_sfx_volume)
        except Exception:
            logger.exception("thinking SFX failed to start — continuing WITHOUT it")

    # Static Thai greeting BEFORE any brain turn (does not consume an FSM turn).
    # Spoken once via TTS, and published once to the panel (the browser ignores
    # LiveKit's agent transcription, so this is the single render source — no
    # more double-greeting).
    await session.say(cfg.greeting_text, allow_interruptions=True)
    await _publish_agent_text(ctx.room, text=cfg.greeting_text, kind="greeting")


def prewarm(proc) -> None:
    """Warm the tuned VAD once per worker process (faster first call). The session
    reuses this exact instance, so the VAD params live in one place (env-tunable
    via VOICE_VAD_MIN_SILENCE / VOICE_VAD_ACTIVATION_THRESHOLD; see config.py)."""
    cfg = get_voice_config()
    proc.userdata["vad"] = silero.VAD.load(
        min_silence_duration=cfg.vad_min_silence,
        activation_threshold=cfg.vad_activation_threshold,
    )

    # Warm the recovery brain's Azure clients once per worker process so the
    # FIRST turn of the FIRST call doesn't pay the cold init (client build +
    # credential resolution + TLS handshakes — several seconds on top of the
    # normal turn latency). check_dependencies() does one tiny REAL round-trip
    # per backend (an embedding ping + a document count; result cached), which
    # is what actually opens the connections. Fail-open: a transient Azure
    # error here must not kill the worker — the first turn simply retries cold.
    try:
        from app.services.rag_service import get_rag_service

        deps = get_rag_service().check_dependencies()
        logger.info("RAGService prewarmed: %s", deps)
    except Exception:
        logger.exception("RAGService prewarm failed — first turn will pay the cold init")


if __name__ == "__main__":
    configure_logging()
    # Validate config early so a misconfigured worker fails before registering.
    get_voice_config().validate()
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, prewarm_fnc=prewarm))
