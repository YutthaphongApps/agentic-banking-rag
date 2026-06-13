"""
app/voice/brain_llm.py - Custom LiveKit llm.LLM that IS the recovery brain.

The seam between LiveKit's voice pipeline and the existing recovery dialogue.
Instead of calling a chat model, this LLM calls
`dialogue_service.process_recovery_turn(...)` IN-PROCESS for every user turn:

    STT text  →  BrainLLM.chat()  →  process_recovery_turn(RecoveryRequest)  →  message  →  TTS

Why this and not a LangGraph-style LLMAdapter: the brain already owns the whole
loop (guards → PII redaction → FSM → ReAct tools → RAG + confidence gate). We do
NOT want LiveKit to drive an LLM or pick tools — we want the brain's single
non-streaming `message` spoken. So this LLM yields that message as one stream.

Key behaviours:
  • session_id = LiveKit room name (passed in at construction) → ONE RecoveryCase
    for the whole call; the in-memory case_store stays consistent because every
    turn runs in this one worker process.
  • channel="voice" (the RecoveryRequest schema already supports it).
  • user_id is omitted for the demo → the brain derives cust_{session_id}; the
    agent_loop's IDOR overwrite still pins every tool call to the server id.
  • Per-turn request_id (observability.new_request_id, the same "req_..." form as
    the HTTP path) → the voice call's audit trail is identical to /api/v1/recovery.
  • Latency masking: the blocking brain runs in asyncio.to_thread; if it hasn't
    returned within filler_delay_ms, a short Thai filler is spoken first.
  • Barge-in: when the user interrupts, LiveKit cancels this stream. We CANNOT
    kill the worker thread, so the brain call is allowed to finish in the
    background (it still saves the case); only the spoken output is discarded.
    ⚠️ This means an interrupted turn may still have advanced the FSM — the known
    barge-in/case-mutation race (production follow-up: serialize turns).
"""
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from typing import Awaitable, Callable, Optional

from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    APIConnectOptions,
)
from livekit.agents import llm
from livekit.agents.llm import ChatChunk, ChatContext, ChoiceDelta

from app.observability import new_request_id
from app.schemas.recovery import RecoveryRequest, RecoveryResponse
from app.services import dialogue_service
from app.voice import ack_filler, localizer
from app.voice.verbalizer import verbalize_th

logger = logging.getLogger("app.voice.brain_llm")

# Strong refs to detached brain calls (barge-in) so they aren't GC'd mid-flight.
_BG_BRAIN_TASKS: set[asyncio.Task] = set()

# Callback fired with the RecoveryResponse after a turn (handoff side-effects).
HandoffCallback = Callable[[RecoveryResponse], Awaitable[None]]
# Callback fired every turn with the FULL response (+ the user's STT text) so the
# agent can publish the full answer + citations to the transcript panel
# (decoupled from spoken text). Fired EARLY (before localize/verbalize) so the
# panel updates promptly.
TurnCallback = Callable[[RecoveryResponse, str], Awaitable[None]]
# Callback fired AFTER the spoken text is finalized (localized + verbalized), with
# (response, user_text, tts_original, tts_spoken, ack_info), so the agent can
# publish a per-turn trace event whose `tts` node audits exactly what numbers were
# voiced and whose `ack_filler` node audits what masked the brain latency
# (ack_info = {"used": "llm"|"static"|"skipped", "text", "latency_ms"}).
TraceCallback = Callable[[RecoveryResponse, str, str, str, dict], Awaitable[None]]


def _latest_user_text(chat_ctx: ChatContext) -> str:
    """The newest user utterance in the context (what STT just produced)."""
    for item in reversed(chat_ctx.items):
        if getattr(item, "role", None) == "user":
            text = (item.text_content or "").strip()
            if text:
                return text
    return ""


class BrainLLM(llm.LLM):
    """A livekit LLM whose 'completion' is the recovery brain's turn message."""

    def __init__(
        self,
        *,
        session_id: str,
        user_id: str | None = None,
        filler_text: str = "ขอสักครู่นะคะ",
        filler_delay_ms: int = 700,
        # Contextual-ack filler (Phase 3). Constructor default is "static" (the
        # prior behaviour, and keeps self-tests Azure-free); agent.py passes the
        # env value (VOICE_ACK_MODE, default "llm").
        ack_mode: str = "static",
        ack_timeout: float = 0.8,
        generate_ack: Optional[Callable[..., Awaitable[Optional[str]]]] = None,
        spoken_localizer: bool = True,
        spoken_offer_text: str = "อยากให้อ่านทีละขั้นไหมคะ",
        summarize: Optional[Callable[[str], str]] = None,
        on_response: HandoffCallback | None = None,
        on_turn: TurnCallback | None = None,
        on_trace: TraceCallback | None = None,
    ) -> None:
        super().__init__()
        self._session_id = session_id
        self._user_id = user_id
        self._filler_text = filler_text
        self._filler_delay = max(0.0, filler_delay_ms / 1000.0)
        self._ack_mode = ack_mode
        self._ack_timeout = ack_timeout
        self._generate_ack = generate_ack  # injectable (tests); None → ack_filler
        self._spoken_localizer = spoken_localizer
        self._spoken_offer_text = spoken_offer_text
        self._summarize = summarize  # injectable (tests); None → localizer's Azure call
        self._on_response = on_response  # handoff side-effects (escalation only)
        self._on_turn = on_turn          # publish FULL answer to the UI (every turn)
        self._on_trace = on_trace        # publish trace + voiced-number audit (every turn)
        # Most recent turn's response (handy for the agent / tests).
        self.last_response: RecoveryResponse | None = None

    @property
    def model(self) -> str:
        return "recovery-fsm-react"

    @property
    def provider(self) -> str:
        return "banking-rag-brain"

    def chat(
        self,
        *,
        chat_ctx: ChatContext,
        tools: list | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        **kwargs,
    ) -> "BrainLLMStream":
        return BrainLLMStream(
            self, chat_ctx=chat_ctx, tools=tools or [], conn_options=conn_options
        )


class BrainLLMStream(llm.LLMStream):
    """Runs one recovery turn and streams its message text as ChatChunks."""

    def _send_text(self, text: str) -> None:
        if not text:
            return
        self._event_ch.send_nowait(
            ChatChunk(
                id=str(uuid.uuid4()),
                delta=ChoiceDelta(role="assistant", content=text),
            )
        )

    async def _run(self) -> None:
        brain: BrainLLM = self._llm  # type: ignore[assignment]
        user_text = _latest_user_text(self._chat_ctx)
        if not user_text:
            logger.debug("[%s] empty user turn; nothing to process", brain._session_id)
            return

        request_id = new_request_id()
        req = RecoveryRequest(
            query=user_text,
            session_id=brain._session_id,   # == room name → one case per call
            channel="voice",
            user_id=brain._user_id,         # None for demo (server derives cust_*)
        )

        logger.info("[%s] voice turn (session=%s): %r",
                    request_id, brain._session_id, user_text[:80])

        # Blocking brain (Azure I/O) off the event loop.
        brain_task = asyncio.create_task(
            asyncio.to_thread(dialogue_service.process_recovery_turn, req, request_id)
        )
        _BG_BRAIN_TASKS.add(brain_task)
        brain_task.add_done_callback(_BG_BRAIN_TASKS.discard)

        # ── Contextual ack (Phase 3): generate a short acknowledge-only filler
        # CONCURRENTLY with the brain so it's ready by the filler gate. It can
        # only improve the filler, never delay the brain; any failure/timeout/
        # validation reject falls back to the static filler.
        ack_task: asyncio.Task | None = None
        ack_started = time.perf_counter()
        if brain._ack_mode == "llm":
            gen = brain._generate_ack or ack_filler.generate_ack
            ack_task = asyncio.create_task(gen(user_text, brain._ack_timeout))

        # Audited on the trace timeline (the `ack_filler` node):
        # skipped = no filler spoken at all (brain fast, or brain beat the ack).
        ack_info: dict = {"used": "skipped", "text": None, "latency_ms": 0.0}

        # ── Latency masking: speak a filler if the brain is slow ──
        try:
            done, _ = await asyncio.wait({brain_task}, timeout=brain._filler_delay)
            if not done:
                filler: str | None = brain._filler_text
                used = "static"
                if ack_task is not None:
                    # Wait for the ack OR the brain, whichever first. Bounded:
                    # generate_ack self-terminates within ack_timeout.
                    done2, _ = await asyncio.wait(
                        {brain_task, ack_task}, return_when=asyncio.FIRST_COMPLETED
                    )
                    if brain_task in done2:
                        filler = None  # brain beat the ack → speak the real answer
                    else:
                        try:
                            ack = ack_task.result()  # str | None (never raises by design)
                        except Exception:  # belt-and-suspenders
                            ack = None
                        if ack:
                            filler, used = ack, "llm"
                if filler:
                    ack_info = {
                        "used": used,
                        "text": filler,
                        "latency_ms": round((time.perf_counter() - ack_started) * 1000, 1),
                    }
                    logger.debug("[%s] brain >%.0fms — speaking %s filler: %r",
                                 request_id, brain._filler_delay * 1000, used, filler)
                    # Female-persona particles, like every other spoken string
                    # (the ack LLM is already prompted/validated female, but an
                    # injected generator or static override must not regress it).
                    self._send_text(localizer.normalize_polite_particles(filler) + " ")

            if ack_task is not None and not ack_task.done():
                ack_task.cancel()
            response: RecoveryResponse = await brain_task
        except asyncio.CancelledError:
            # Barge-in. Do NOT cancel brain_task — let it finish + persist the
            # case (we can't kill the OS thread anyway). Discard spoken output.
            if ack_task is not None:
                ack_task.cancel()
            logger.info("[%s] turn interrupted (barge-in); brain continues in background",
                        request_id)
            raise

        brain.last_response = response

        # Publish the FULL grounded answer (with citations) to the UI panel EVERY
        # turn, so the transcript stays complete even though we SPEAK a short
        # version. Decoupled from TTS on purpose (see app.js: agent bubbles come
        # from this data channel, not from LiveKit's agent transcription).
        if brain._on_turn is not None:
            try:
                await brain._on_turn(response, user_text)
            except Exception:  # UI publish must never break the turn
                logger.exception("[%s] on_turn (full-answer/trace publish) failed", request_id)

        # Compute the SPOKEN text: citations always stripped; a long grounded SOP
        # answer is compressed to a short faithful spoken version (localizer on).
        # Off the event loop — may do one Azure round-trip (~1-2s on SOP turns).
        loc_start = time.perf_counter()
        spoken = await asyncio.to_thread(
            localizer.to_spoken,
            response,
            enabled=brain._spoken_localizer,
            offer_text=brain._spoken_offer_text,
            detail_requested=localizer.wants_detail(user_text),
            summarize=brain._summarize,
        )
        localize_ms = round((time.perf_counter() - loc_start) * 1000, 1)

        # Verbalize Thai numbers/currency/dates so the TTS engine never sees raw
        # "$1,900" / "฿12,500.75" / "012-3-45678-9" (inconsistent or crash-prone).
        # Deterministic + I/O-free, so it runs inline. Applied to the COMPLETE
        # localized string in ONE pass — never per stream-chunk (a split "$1,900"
        # would break the regex). The panel/handoff/transcript keep the original
        # formatted text (response.message); ONLY the audio consumes `voiced`.
        voiced = verbalize_th(spoken)

        # Speak the verbalized text; TTS sentence-chunks it.
        self._send_text(voiced)

        # Audit what was actually VOICED (the number-reading) + what masked the
        # brain latency (the ack/static/skipped filler), on the trace timeline.
        if brain._on_trace is not None:
            try:
                await brain._on_trace(response, user_text, spoken, voiced, ack_info)
            except Exception:  # trace/audit publish must never break the turn
                logger.exception("[%s] on_trace (voiced-number audit) failed", request_id)

        logger.info(
            "[%s] state=%s intent=%s refused=%s escalate=%s sop=%s "
            "full_len=%d spoken_len=%d voiced_len=%d verbalized=%s localize_ms=%.1f",
            request_id, response.current_state, response.intent, response.refused,
            response.should_escalate,
            response.sources[0].source_file if response.sources else None,
            len(response.message or ""), len(spoken or ""), len(voiced or ""),
            voiced != spoken, localize_ms,
        )

        # ── Handoff side-effects (publish packet / bring in human) ──
        if response.should_escalate and brain._on_response is not None:
            try:
                await brain._on_response(response)
            except Exception:  # never let handoff plumbing break the turn
                logger.exception("[%s] handoff callback failed", request_id)


# ─────────────────────────────────────────────────────────────────────────────
# Self-test: stub process_recovery_turn, drive the stream, assert behaviour.
# (No Azure, no LiveKit room, no network. Importing dialogue_service requires the
# brain's endpoints in .env — Settings() reads them but makes no network call.)
# ─────────────────────────────────────────────────────────────────────────────
def _run_self_test() -> int:
    import sys
    import time
    from datetime import datetime

    try:  # robust Thai/→ output on a cp1252 Windows console
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    passed = failed = 0

    def check(name: str, condition: bool, detail: str = "") -> None:
        nonlocal passed, failed
        passed += condition
        failed += not condition
        print(f"[{'PASS' if condition else 'FAIL'}] {name}" + (f" :: {detail}" if detail else ""))

    def make_response(**over) -> RecoveryResponse:
        base = dict(
            request_id="req_x", case_id="case_x", session_id="room_1",
            message="ทดสอบข้อความตอบกลับ", current_state="gather_context",
            intent="device_change", should_escalate=False, escalation_status="none",
            processing_time_ms=1.0, timestamp=datetime.utcnow(),
        )
        base.update(over)
        return RecoveryResponse(**base)

    async def collect(stream: BrainLLMStream) -> str:
        out = []
        async for chunk in stream:
            if chunk.delta and chunk.delta.content:
                out.append(chunk.delta.content)
        return "".join(out)

    async def scenario_basic():
        captured = {}

        def fake_process(req, request_id=None):
            captured["session_id"] = req.session_id
            captured["channel"] = req.channel
            captured["user_id"] = req.user_id
            captured["request_id"] = request_id
            return make_response(session_id=req.session_id)

        orig = dialogue_service.process_recovery_turn
        dialogue_service.process_recovery_turn = fake_process
        try:
            brain = BrainLLM(session_id="room_42", user_id=None,
                             filler_delay_ms=700, filler_text="ขอสักครู่นะคะ")
            ctx = ChatContext.empty()
            ctx.add_message(role="user", content="เปลี่ยนมือถือเครื่องใหม่แล้วเข้าแอปไม่ได้")
            text = await collect(brain.chat(chat_ctx=ctx))
            check("speaks the brain message", "ทดสอบข้อความตอบกลับ" in text, text)
            check("no filler when brain is fast", "ขอสักครู่" not in text, text)
            check("session_id == room name", captured["session_id"] == "room_42")
            check("channel == voice", captured["channel"] == "voice")
            check("user_id omitted (None) for demo", captured["user_id"] is None)
            check("per-turn request_id minted (req_*)",
                  str(captured["request_id"]).startswith("req_"), str(captured["request_id"]))
            check("last_response stored", brain.last_response is not None)
        finally:
            dialogue_service.process_recovery_turn = orig

    async def scenario_filler():
        def slow_process(req, request_id=None):
            time.sleep(0.25)  # slower than the 50ms filler delay
            return make_response(session_id=req.session_id)

        orig = dialogue_service.process_recovery_turn
        dialogue_service.process_recovery_turn = slow_process
        try:
            brain = BrainLLM(session_id="room_slow", filler_delay_ms=50,
                             filler_text="ขอสักครู่นะคะ")
            ctx = ChatContext.empty()
            ctx.add_message(role="user", content="ไม่ได้รับ OTP")
            text = await collect(brain.chat(chat_ctx=ctx))
            check("filler spoken when brain is slow", "ขอสักครู่" in text, text)
            check("answer still follows filler", "ทดสอบข้อความตอบกลับ" in text, text)
        finally:
            dialogue_service.process_recovery_turn = orig

    async def scenario_handoff():
        fired = {}

        def esc_process(req, request_id=None):
            return make_response(session_id=req.session_id, should_escalate=True,
                                 escalation_status="escalated", current_state="escalate",
                                 message="ขอโอนเรื่องให้เจ้าหน้าที่นะคะ")

        async def on_resp(resp):
            fired["escalate"] = resp.should_escalate

        orig = dialogue_service.process_recovery_turn
        dialogue_service.process_recovery_turn = esc_process
        try:
            brain = BrainLLM(session_id="room_esc", filler_delay_ms=700, on_response=on_resp)
            ctx = ChatContext.empty()
            ctx.add_message(role="user", content="บัญชีโดนแฮก")
            await collect(brain.chat(chat_ctx=ctx))
            check("handoff callback fired on should_escalate", fired.get("escalate") is True)
        finally:
            dialogue_service.process_recovery_turn = orig

    async def scenario_empty():
        called = {"n": 0}

        def proc(req, request_id=None):
            called["n"] += 1
            return make_response()

        orig = dialogue_service.process_recovery_turn
        dialogue_service.process_recovery_turn = proc
        try:
            brain = BrainLLM(session_id="room_empty")
            ctx = ChatContext.empty()  # no user message
            text = await collect(brain.chat(chat_ctx=ctx))
            check("empty turn → brain not called", called["n"] == 0)
            check("empty turn → nothing spoken", text == "", text)
        finally:
            dialogue_service.process_recovery_turn = orig

    async def scenario_verbalize():
        """The TTS path verbalizes numbers; the panel/trace keep the original."""
        captured = {"turn": [], "trace": []}

        async def on_turn(resp, user_text):
            captured["turn"].append(resp.message)  # FULL answer → panel (original)

        async def on_trace(resp, user_text, tts_original, tts_spoken, ack_info):
            captured["trace"].append((tts_original, tts_spoken))

        async def run_once(message: str) -> str:
            # No sources → localizer returns the (citation-stripped) message as-is,
            # so we test the verbalize wiring without any Azure round-trip.
            def proc(req, request_id=None):
                return make_response(session_id=req.session_id, message=message,
                                     sources=[])
            orig = dialogue_service.process_recovery_turn
            dialogue_service.process_recovery_turn = proc
            try:
                brain = BrainLLM(session_id="room_v", filler_delay_ms=700,
                                 on_turn=on_turn, on_trace=on_trace)
                ctx = ChatContext.empty()
                ctx.add_message(role="user", content="ขอทราบยอด")
                return await collect(brain.chat(chat_ctx=ctx))
            finally:
                dialogue_service.process_recovery_turn = orig

        # 1) THB balance: panel keeps ฿12,500.75; audio reads Thai baht/สตางค์.
        spoken = await run_once("ยอดคงเหลือ ฿12,500.75")
        check("verbalize: audio has Thai baht words", "บาทเจ็ดสิบห้าสตางค์" in spoken, spoken)
        check("verbalize: audio has NO ฿ symbol", "฿" not in spoken, spoken)
        check("verbalize: panel keeps ORIGINAL ฿12,500.75",
              captured["turn"][-1] == "ยอดคงเหลือ ฿12,500.75")
        o, s = captured["trace"][-1]
        check("verbalize: trace original keeps ฿12,500.75", "฿12,500.75" in o)
        check("verbalize: trace spoken == voiced text", s == spoken)
        check("verbalize: trace verbalized would be True (o != s)", o != s)

        # 2) "$1,900" must NOT crash and must speak the Thai dollar words.
        spoken_usd = await run_once("ค่าธรรมเนียม $1,900")
        check("verbalize: $1,900 → Thai, no crash",
              "หนึ่งพันเก้าร้อยดอลลาร์สหรัฐ" in spoken_usd, spoken_usd)
        check("verbalize: $ symbol gone from audio", "$" not in spoken_usd, spoken_usd)

        # 3) account number → digit-by-digit in audio; panel keeps the formatted form.
        spoken_acct = await run_once("เลขที่บัญชี 012-3-45678-9")
        check("verbalize: account read digit-by-digit",
              "ศูนย์ หนึ่ง สอง สาม สี่ ห้า หก เจ็ด แปด เก้า" in spoken_acct, spoken_acct)
        check("verbalize: panel keeps formatted account number",
              "012-3-45678-9" in captured["turn"][-1])

        # 4) no-number turn → spoken == original, verbalized False.
        spoken_plain = await run_once("กรุณาติดต่อเจ้าหน้าที่ค่ะ")
        o2, s2 = captured["trace"][-1]
        check("verbalize: no-number turn spoken == original", s2 == o2)
        check("verbalize: no-number turn unchanged text",
              spoken_plain == "กรุณาติดต่อเจ้าหน้าที่ค่ะ", spoken_plain)

    async def scenario_ack():
        """Contextual-ack filler: llm ack replaces the static filler; None/static
        mode/fast brain all preserve the prior behaviour."""
        ACK = "ค่ะ เรื่องเข้าแอปไม่ได้ใช่ไหมคะ ขอสักครู่นะคะ"
        traces = []

        async def on_trace(resp, user_text, tts_original, tts_spoken, ack_info):
            traces.append(ack_info)

        def slow_process(req, request_id=None):
            time.sleep(0.25)  # slower than the 50ms filler delay
            return make_response(session_id=req.session_id)

        async def run(ack_gen, *, mode="llm", slow=True):
            traces.clear()
            orig = dialogue_service.process_recovery_turn
            dialogue_service.process_recovery_turn = (
                slow_process if slow else (lambda req, request_id=None:
                                           make_response(session_id=req.session_id))
            )
            try:
                brain = BrainLLM(session_id="room_ack", filler_delay_ms=50,
                                 filler_text="ขอสักครู่นะคะ", ack_mode=mode,
                                 ack_timeout=1.0, generate_ack=ack_gen,
                                 on_trace=on_trace)
                ctx = ChatContext.empty()
                ctx.add_message(role="user", content="เข้าแอปไม่ได้")
                return await collect(brain.chat(chat_ctx=ctx))
            finally:
                dialogue_service.process_recovery_turn = orig

        # 1) llm ack ready in time → ack spoken INSTEAD of the static filler.
        async def good_ack(user_text, timeout_s):
            return ACK
        text = await run(good_ack)
        check("ack: llm ack spoken", ACK in text, text)
        check("ack: static filler NOT spoken", text.count("ขอสักครู่นะคะ") == 1, text)
        check("ack: answer still follows", "ทดสอบข้อความตอบกลับ" in text, text)
        check("ack: trace used=llm", traces and traces[-1]["used"] == "llm", str(traces))
        check("ack: trace text == ack", traces[-1]["text"] == ACK)
        check("ack: trace latency_ms recorded", traces[-1]["latency_ms"] >= 0)

        # 2) ack returns None (timeout/reject) → static fallback, used=static.
        async def none_ack(user_text, timeout_s):
            return None
        text = await run(none_ack)
        check("ack=None: static filler spoken", "ขอสักครู่นะคะ" in text, text)
        check("ack=None: trace used=static", traces[-1]["used"] == "static", str(traces))
        check("ack=None: trace text == static filler", traces[-1]["text"] == "ขอสักครู่นะคะ")

        # 3) mode=static (the off-toggle) → generator NEVER called; prior behaviour.
        called = {"n": 0}

        async def counting_ack(user_text, timeout_s):
            called["n"] += 1
            return ACK
        text = await run(counting_ack, mode="static")
        check("mode=static: ack generator NOT called", called["n"] == 0)
        check("mode=static: static filler spoken (prior behaviour)",
              "ขอสักครู่นะคะ" in text and ACK not in text, text)
        check("mode=static: trace used=static", traces[-1]["used"] == "static")

        # 4) fast brain → no filler at all, ack skipped.
        text = await run(good_ack, slow=False)
        check("fast brain: no filler spoken", "ขอสักครู่" not in text and ACK not in text, text)
        check("fast brain: trace used=skipped", traces[-1]["used"] == "skipped", str(traces))
        check("fast brain: trace text None", traces[-1]["text"] is None)

    async def main():
        await scenario_basic()
        await scenario_filler()
        await scenario_handoff()
        await scenario_empty()
        await scenario_verbalize()
        await scenario_ack()

    print("=" * 64)
    print("BRAIN LLM — recovery turn over a livekit LLM stream (brain stubbed)")
    print("=" * 64)
    asyncio.run(main())

    print("\n" + "-" * 64)
    total = passed + failed
    print(f"SUMMARY: {passed}/{total} passed, {failed} failed")
    print("-" * 64)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    import sys

    sys.exit(_run_self_test())
