"""
app/voice/config.py - Voice front-end configuration (additive; separate layer).

Kept OUT of app/config.py on purpose (the constraint is additive-only — no edits
to the existing Pydantic Settings). This reads the SAME project-root .env plus
plain environment variables, and fails fast with one clear, aggregated message
listing every missing key.

⚠️ The voice worker runs `process_recovery_turn` IN-PROCESS, so it needs BOTH:
  • the voice transport/speech creds (LiveKit + Azure Speech), AND
  • the brain's Azure creds (Azure OpenAI + Azure AI Search) — exactly what
    /api/v1/recovery needs. Endpoints are required; the API keys are optional
    (the brain falls back to Managed Identity / DefaultAzureCredential, per
    app/services/rag_service.py + Phase 5b).

STT/TTS are provider-swappable via env (VOICE_STT_PROVIDER / VOICE_TTS_PROVIDER)
so a self-hosted Typhoon ASR + custom Thai voice can drop in later — see
providers.py. Nothing here is hardcoded to Azure beyond the default value.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# A friendly, natural Thai greeting spoken on call-connect (see README "Greeting
# decision"): the brain FSM never emits a standalone greeting — turn 1 is the
# user's first utterance, processed from the GREETING state straight into
# intent/context. So this static line cannot duplicate any brain output.
_DEFAULT_GREETING = (
    "สวัสดีค่ะ ยินดีให้บริการนะคะ ไม่ทราบว่าคุณลูกค้าพบปัญหาอะไร เล่าให้ฟังได้เลยค่ะ"
)
# Spoken only if the brain hasn't returned within VOICE_FILLER_DELAY_MS — masks
# the non-streaming brain latency (guards → classify → FSM → ReAct → RAG).
_DEFAULT_FILLER = "ขอสักครู่นะคะ"

# Locked default style prompt for Gemini-TTS (provider=google, a gemini-*-tts
# model). Controls tone/delivery only — Gemini-TTS reads the localized Thai text
# we already produced. Warm + bright, like a caring Thai call-center agent. The
# Chirp 3 HD path ignores this (prompt is Gemini-only). Override per-deploy via
# VOICE_TTS_GOOGLE_PROMPT for A/B voice tuning.
_DEFAULT_GOOGLE_TTS_PROMPT = (
    "Speak in warm, bright, friendly Thai with a calm, reassuring, unhurried tone, "
    "like a caring Thai bank call-center agent helping a worried customer. "
    "Keep it natural and conversational, clear and easy to follow."
)


def _load_dotenv() -> None:
    """Load the project-root .env if present (python-dotenv is already a dep).
    Existing process env always wins (load_dotenv(override=False))."""
    try:
        from dotenv import load_dotenv
    except ImportError:  # pragma: no cover - dotenv is a declared dep
        return
    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        load_dotenv(env_path, override=False)


def _get(name: str, default: str | None = None) -> str | None:
    val = os.environ.get(name)
    return val if (val is not None and val != "") else default


def _get_bool(name: str, default: bool) -> bool:
    val = os.environ.get(name)
    if val is None or val == "":
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


def _get_float(name: str, default: float) -> float:
    val = os.environ.get(name)
    if val is None or val == "":
        return default
    try:
        return float(val)
    except ValueError:
        return default


@dataclass
class VoiceConfig:
    """Resolved voice-layer settings. Build via load_voice_config()."""

    # ── LiveKit (audio transport only) ──
    livekit_url: str | None = None
    livekit_api_key: str | None = None
    livekit_api_secret: str | None = None

    # ── Azure Speech (STT/TTS) ──
    azure_speech_key: str | None = None
    azure_speech_region: str | None = None

    # ── Provider seam (swap providers via env without code changes) ──
    stt_provider: str = "azure"
    tts_provider: str = "azure"           # azure | elevenlabs | google
    stt_language: str = "th-TH"
    tts_voice: str = "th-TH-PremwadeeNeural"   # Azure TTS voice (provider=azure)

    # ── ElevenLabs TTS (provider=elevenlabs) ──
    # NOTE: the real-time v2.5 turbo/flash models do NOT support Thai (Thai is
    # v3-only, and v3 is not a real-time model). Kept selectable for non-Thai A/B;
    # for Thai use provider=google (Chirp 3 HD). See README.
    elevenlabs_api_key: str | None = None
    tts_voice_id: str | None = None       # ElevenLabs voice id
    tts_model: str = "eleven_turbo_v2_5"

    # ── Google Cloud TTS (provider=google) ──
    # Two env-swappable sub-modes (no code change):
    #   • Gemini-TTS (DEFAULT): model=gemini-2.5-flash-tts, bare voice (e.g. Algieba)
    #     + a style `prompt`. ⚠️ Gemini-TTS models are usually only in `global`/`us`,
    #     NOT asia-southeast1 → set VOICE_TTS_GOOGLE_LOCATION=global if it 400s.
    #   • Chirp 3 HD (stock): VOICE_TTS_GOOGLE_MODEL=chirp_3 +
    #     VOICE_TTS_GOOGLE_VOICE=th-TH-Chirp3-HD-<name> (prompt is ignored by Chirp).
    google_credentials_path: str | None = None   # GOOGLE_APPLICATION_CREDENTIALS (sa json)
    tts_google_model: str = "gemini-2.5-flash-tts"  # VOICE_TTS_GOOGLE_MODEL; "chirp_3" to revert to stock
    # TTS locale, DECOUPLED from stt_language (STT stays th-TH). Gemini-TTS with
    # locale=en-US gives a steadier voice (less gender drift) than th-TH even on
    # Thai text — A/B in the real pipeline via VOICE_TTS_GOOGLE_LANGUAGE.
    tts_google_language: str = "th-TH"           # VOICE_TTS_GOOGLE_LANGUAGE
    tts_google_voice: str | None = None          # Gemini voice (Algieba) OR a Chirp 3 HD th-TH voice
    tts_google_prompt: str | None = None         # VOICE_TTS_GOOGLE_PROMPT; Gemini style prompt (None→locked default)
    tts_google_location: str = "asia-southeast1"  # Singapore (SEA); Gemini-TTS may need "global"
    # Per-synthesize timeout (seconds) for the non-streaming Google path. Safety net
    # on top of TTS-side sentence chunking: the plugin default is 10s, which a long
    # answer can blow past. Raised to 30s. Applies to the google branch only.
    tts_timeout: float = 30.0
    # Streaming OFF by default: the google plugin's streaming path has an aclose()
    # race (RuntimeError: aclose(): asynchronous generator is already running) that
    # tears the job down with no audio. Non-streaming synth is fine for our short
    # localized answers. Set VOICE_TTS_GOOGLE_STREAMING=true to opt back in.
    tts_google_streaming: bool = False

    # ── Brain Azure creds (used in-process by process_recovery_turn) ──
    azure_openai_endpoint: str | None = None
    azure_search_endpoint: str | None = None

    # ── Turn-taking / VAD endpointing (env-tunable for A/B; see agent.py) ──
    # Loaded once in prewarm() into a SINGLE silero VAD instance the session reuses,
    # so each knob lives in exactly one place. We stay on VAD endpointing (NOT the
    # multilingual turn-detector — it has no Thai support).
    vad_min_silence: float = 0.8           # trailing silence (s) → user turn ended
    vad_activation_threshold: float = 0.5  # silero speech-prob gate (silero default)
    endpointing_delay: float = 0.8         # min wait (s) before finishing the turn
    interruption_duration: float = 0.3     # min speech (s) to count as a barge-in

    # ── UX knobs ──
    greeting_text: str = _DEFAULT_GREETING
    filler_text: str = _DEFAULT_FILLER
    filler_delay_ms: int = 700

    # ── Spoken localizer (Week 5.1) ──
    # When on, long grounded SOP answers are compressed to a short spoken Thai
    # version (citations always stripped from TTS regardless); the FULL answer +
    # citations still go to the transcript panel. Toggle off to A/B speak-full.
    spoken_localizer: bool = True
    spoken_offer_text: str = "อยากให้อ่านทีละขั้นไหมคะ"

    # ── Phase 3 voice naturalness (each independently env-toggleable; OFF = the
    #    exact prior behaviour) ──
    # Krisp BVC inbound noise cancellation. ⚠️ LiveKit Cloud feature — self-hosted
    # / BYOC LiveKit needs a separate Krisp license (see docs/BACKLOG.md).
    bvc_enabled: bool = True
    # Latency-masking filler mode: "llm" = contextual acknowledge-only ack that
    # mirrors the user's topic (ack_filler.py), falling back to the static
    # filler_text on timeout/validation-reject; "static" = prior behaviour.
    ack_mode: str = "llm"               # llm | static
    # Budget (s) for the ack LLM call. Measured warm latency on gpt-5-mini
    # (reasoning_effort=minimal) is ~1.2s, cold ~3.4s — at the 0.8s default most
    # acks fall back to static; raise to ~1.5 for live A/B if desired.
    ack_timeout: float = 0.8
    # Soft keyboard-typing SFX while the agent is in the "thinking" state (user
    # turn end → first TTS audio). Framework-managed (BackgroundAudioPlayer).
    thinking_sfx_enabled: bool = True
    thinking_sfx_volume: float = 0.12

    # ── Token server / web demo ──
    token_server_host: str = "0.0.0.0"
    token_server_port: int = 8080
    room_prefix: str = "recovery"

    # collected during validate()
    _missing: list[str] = field(default_factory=list)

    def validate(self) -> None:
        """Fail fast with ONE aggregated, human-readable error listing all gaps."""
        required = {
            "LIVEKIT_URL": self.livekit_url,
            "LIVEKIT_API_KEY": self.livekit_api_key,
            "LIVEKIT_API_SECRET": self.livekit_api_secret,
            # Azure Speech is required only when a provider is set to "azure".
            **({"AZURE_SPEECH_KEY": self.azure_speech_key, "AZURE_SPEECH_REGION": self.azure_speech_region}
               if "azure" in (self.stt_provider, self.tts_provider) else {}),
            # ElevenLabs is required only when the TTS provider is set to it.
            **({"ELEVENLABS_API_KEY": self.elevenlabs_api_key,
                "VOICE_TTS_VOICE_ID": self.tts_voice_id,
                "VOICE_TTS_MODEL": self.tts_model}
               if self.tts_provider == "elevenlabs" else {}),
            # Google Cloud TTS is required only when the TTS provider is set to it.
            **({"GOOGLE_APPLICATION_CREDENTIALS": self.google_credentials_path,
                "VOICE_TTS_GOOGLE_VOICE": self.tts_google_voice,
                "VOICE_TTS_GOOGLE_LOCATION": self.tts_google_location}
               if self.tts_provider == "google" else {}),
            # Brain endpoints — the worker calls the recovery brain in-process.
            "AZURE_OPENAI_ENDPOINT": self.azure_openai_endpoint,
            "AZURE_SEARCH_ENDPOINT": self.azure_search_endpoint,
        }
        missing = [k for k, v in required.items() if not v]
        if missing:
            raise RuntimeError(
                "Voice worker config is incomplete. Missing required environment "
                "variable(s): " + ", ".join(missing) + ".\n"
                "Set them in the project-root .env (the worker reads the SAME .env "
                "as the rest of the app).\n"
                "  • LiveKit (audio transport): LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET\n"
                "  • Azure Speech (th-TH STT/TTS): AZURE_SPEECH_KEY, AZURE_SPEECH_REGION\n"
                "  • ElevenLabs TTS (when VOICE_TTS_PROVIDER=elevenlabs): "
                "ELEVENLABS_API_KEY, VOICE_TTS_VOICE_ID, VOICE_TTS_MODEL\n"
                "  • Google TTS (when VOICE_TTS_PROVIDER=google): "
                "GOOGLE_APPLICATION_CREDENTIALS, VOICE_TTS_GOOGLE_VOICE, VOICE_TTS_GOOGLE_LOCATION\n"
                "  • Brain (runs in-process): AZURE_OPENAI_ENDPOINT, AZURE_SEARCH_ENDPOINT "
                "(+ API keys OR Managed Identity per rag_service.py).\n"
                "See app/voice/README.md."
            )

    def redacted(self) -> dict:
        """Safe-to-print view (no secrets) for the self-test / startup log."""
        def mask(v: str | None) -> str:
            return "set" if v else "MISSING"
        return {
            "livekit_url": self.livekit_url or "MISSING",
            "livekit_api_key": mask(self.livekit_api_key),
            "livekit_api_secret": mask(self.livekit_api_secret),
            "azure_speech_key": mask(self.azure_speech_key),
            "azure_speech_region": self.azure_speech_region or "MISSING",
            "stt_provider": self.stt_provider,
            "tts_provider": self.tts_provider,
            "stt_language": self.stt_language,
            "tts_voice": self.tts_voice,
            "elevenlabs_api_key": mask(self.elevenlabs_api_key),
            "tts_voice_id": self.tts_voice_id or "MISSING",
            "tts_model": self.tts_model,
            "google_credentials_path": mask(self.google_credentials_path),
            "tts_google_model": self.tts_google_model,
            "tts_google_language": self.tts_google_language,
            "tts_google_voice": self.tts_google_voice or "MISSING",
            "tts_google_prompt": mask(self.tts_google_prompt),
            "tts_google_location": self.tts_google_location,
            "tts_timeout": self.tts_timeout,
            "tts_google_streaming": self.tts_google_streaming,
            "azure_openai_endpoint": mask(self.azure_openai_endpoint),
            "azure_search_endpoint": mask(self.azure_search_endpoint),
            "vad_min_silence": self.vad_min_silence,
            "vad_activation_threshold": self.vad_activation_threshold,
            "endpointing_delay": self.endpointing_delay,
            "interruption_duration": self.interruption_duration,
            "filler_delay_ms": self.filler_delay_ms,
            "filler_text": self.filler_text,
            "spoken_localizer": self.spoken_localizer,
            "spoken_offer_text": self.spoken_offer_text,
            "bvc_enabled": self.bvc_enabled,
            "ack_mode": self.ack_mode,
            "ack_timeout": self.ack_timeout,
            "thinking_sfx_enabled": self.thinking_sfx_enabled,
            "thinking_sfx_volume": self.thinking_sfx_volume,
            "token_server_port": self.token_server_port,
            "room_prefix": self.room_prefix,
        }


def load_voice_config() -> VoiceConfig:
    """Read .env + environment into a VoiceConfig (does NOT validate; call .validate())."""
    _load_dotenv()
    return VoiceConfig(
        livekit_url=_get("LIVEKIT_URL"),
        livekit_api_key=_get("LIVEKIT_API_KEY"),
        livekit_api_secret=_get("LIVEKIT_API_SECRET"),
        azure_speech_key=_get("AZURE_SPEECH_KEY"),
        azure_speech_region=_get("AZURE_SPEECH_REGION"),
        stt_provider=_get("VOICE_STT_PROVIDER", "azure"),
        tts_provider=_get("VOICE_TTS_PROVIDER", "azure"),
        stt_language=_get("VOICE_STT_LANGUAGE", "th-TH"),
        tts_voice=_get("VOICE_TTS_VOICE", "th-TH-PremwadeeNeural"),
        elevenlabs_api_key=_get("ELEVENLABS_API_KEY"),
        tts_voice_id=_get("VOICE_TTS_VOICE_ID"),
        tts_model=_get("VOICE_TTS_MODEL", "eleven_turbo_v2_5"),
        google_credentials_path=_get("GOOGLE_APPLICATION_CREDENTIALS"),
        tts_google_model=_get("VOICE_TTS_GOOGLE_MODEL", "gemini-2.5-flash-tts"),
        tts_google_language=_get("VOICE_TTS_GOOGLE_LANGUAGE", "th-TH"),
        tts_google_voice=_get("VOICE_TTS_GOOGLE_VOICE"),
        tts_google_prompt=_get("VOICE_TTS_GOOGLE_PROMPT", _DEFAULT_GOOGLE_TTS_PROMPT),
        tts_google_location=_get("VOICE_TTS_GOOGLE_LOCATION", "asia-southeast1"),
        tts_timeout=_get_float("VOICE_TTS_TIMEOUT", 30.0),
        tts_google_streaming=_get_bool("VOICE_TTS_GOOGLE_STREAMING", False),
        azure_openai_endpoint=_get("AZURE_OPENAI_ENDPOINT"),
        azure_search_endpoint=_get("AZURE_SEARCH_ENDPOINT"),
        vad_min_silence=float(_get("VOICE_VAD_MIN_SILENCE", "0.8")),
        vad_activation_threshold=float(_get("VOICE_VAD_ACTIVATION_THRESHOLD", "0.5")),
        endpointing_delay=float(_get("VOICE_ENDPOINTING_DELAY", "0.8")),
        interruption_duration=float(_get("VOICE_INTERRUPTION_DURATION", "0.3")),
        greeting_text=_get("VOICE_GREETING_TEXT", _DEFAULT_GREETING),
        filler_text=_get("VOICE_FILLER_TEXT", _DEFAULT_FILLER),
        filler_delay_ms=int(_get("VOICE_FILLER_DELAY_MS", "700")),
        spoken_localizer=_get_bool("VOICE_SPOKEN_LOCALIZER", True),
        spoken_offer_text=_get("VOICE_SPOKEN_OFFER_TEXT", "อยากให้อ่านทีละขั้นไหมคะ"),
        bvc_enabled=_get_bool("VOICE_BVC_ENABLED", True),
        ack_mode=(_get("VOICE_ACK_MODE", "llm") or "llm").strip().lower(),
        ack_timeout=_get_float("VOICE_ACK_TIMEOUT", 0.8),
        thinking_sfx_enabled=_get_bool("VOICE_THINKING_SFX_ENABLED", True),
        thinking_sfx_volume=_get_float("VOICE_THINKING_SFX_VOLUME", 0.12),
        token_server_host=_get("VOICE_TOKEN_SERVER_HOST", "0.0.0.0"),
        token_server_port=int(_get("VOICE_TOKEN_SERVER_PORT", "8080")),
        room_prefix=_get("VOICE_ROOM_PREFIX", "recovery"),
    )


# Process-wide singleton (lazy).
_config: VoiceConfig | None = None


def get_voice_config() -> VoiceConfig:
    global _config
    if _config is None:
        _config = load_voice_config()
    return _config


def _run_self_test() -> int:
    """Turn-taking knobs: defaults load, and an env override is picked up.
    Needs no secrets (load_voice_config does not validate)."""
    import os

    # The .env is the live A/B tuning surface (e.g. VOICE_ACK_TIMEOUT=1.5 while
    # testing) — it must not skew the DEFAULTS checks below. Disable the dotenv
    # loader for the duration of the self-test (popped vars then stay popped);
    # the explicit os.environ overrides below still apply. Restored at the end.
    global _load_dotenv
    _orig_load_dotenv = _load_dotenv
    _load_dotenv = lambda: None

    passed = failed = 0

    def check(name: str, condition: bool, detail: str = "") -> None:
        nonlocal passed, failed
        passed += condition
        failed += not condition
        print(f"[{'PASS' if condition else 'FAIL'}] {name}" + (f" :: {detail}" if detail else ""))

    # Defaults (ensure no stray env from the shell skews the check).
    for var in ("VOICE_VAD_MIN_SILENCE", "VOICE_VAD_ACTIVATION_THRESHOLD",
                "VOICE_ENDPOINTING_DELAY", "VOICE_INTERRUPTION_DURATION",
                "VOICE_BVC_ENABLED", "VOICE_ACK_MODE", "VOICE_ACK_TIMEOUT",
                "VOICE_THINKING_SFX_ENABLED", "VOICE_THINKING_SFX_VOLUME",
                "VOICE_TTS_GOOGLE_LANGUAGE"):
        os.environ.pop(var, None)
    d = load_voice_config()
    check("default vad_min_silence == 0.8", d.vad_min_silence == 0.8, str(d.vad_min_silence))
    check("default vad_activation_threshold == 0.5 (silero default)",
          d.vad_activation_threshold == 0.5, str(d.vad_activation_threshold))
    check("default endpointing_delay == 0.8", d.endpointing_delay == 0.8, str(d.endpointing_delay))
    check("default interruption_duration == 0.3 (lowered from 0.5)",
          d.interruption_duration == 0.3, str(d.interruption_duration))
    check("all four are floats",
          all(isinstance(v, float) for v in (d.vad_min_silence, d.vad_activation_threshold,
                                             d.endpointing_delay, d.interruption_duration)))

    # Phase 3 naturalness defaults (all ON; OFF restores prior behaviour).
    check("default bvc_enabled True", d.bvc_enabled is True)
    check("default ack_mode == llm", d.ack_mode == "llm", d.ack_mode)
    check("default ack_timeout == 0.8", d.ack_timeout == 0.8, str(d.ack_timeout))
    check("default thinking_sfx_enabled True", d.thinking_sfx_enabled is True)
    check("default thinking_sfx_volume == 0.12",
          d.thinking_sfx_volume == 0.12, str(d.thinking_sfx_volume))

    # TTS language is decoupled from STT language (STT stays th-TH always).
    check("default tts_google_language == th-TH",
          d.tts_google_language == "th-TH", d.tts_google_language)
    os.environ["VOICE_TTS_GOOGLE_LANGUAGE"] = "en-US"
    tl = load_voice_config()
    check("override VOICE_TTS_GOOGLE_LANGUAGE=en-US picked up",
          tl.tts_google_language == "en-US", tl.tts_google_language)
    check("override does NOT touch stt_language", tl.stt_language == "th-TH", tl.stt_language)
    os.environ.pop("VOICE_TTS_GOOGLE_LANGUAGE", None)

    # One env override is honoured.
    os.environ["VOICE_INTERRUPTION_DURATION"] = "0.2"
    o = load_voice_config()
    check("override VOICE_INTERRUPTION_DURATION=0.2 picked up",
          o.interruption_duration == 0.2, str(o.interruption_duration))
    check("override leaves the others at default",
          o.vad_min_silence == 0.8 and o.endpointing_delay == 0.8)
    os.environ.pop("VOICE_INTERRUPTION_DURATION", None)

    # Phase 3 off-toggles (the "exact prior behaviour" switches).
    os.environ["VOICE_BVC_ENABLED"] = "false"
    os.environ["VOICE_ACK_MODE"] = "STATIC"   # case-insensitive
    os.environ["VOICE_THINKING_SFX_ENABLED"] = "false"
    os.environ["VOICE_ACK_TIMEOUT"] = "1.5"
    off = load_voice_config()
    check("override VOICE_BVC_ENABLED=false", off.bvc_enabled is False)
    check("override VOICE_ACK_MODE=STATIC → 'static'", off.ack_mode == "static")
    check("override VOICE_THINKING_SFX_ENABLED=false", off.thinking_sfx_enabled is False)
    check("override VOICE_ACK_TIMEOUT=1.5", off.ack_timeout == 1.5)
    for var in ("VOICE_BVC_ENABLED", "VOICE_ACK_MODE",
                "VOICE_THINKING_SFX_ENABLED", "VOICE_ACK_TIMEOUT"):
        os.environ.pop(var, None)

    _load_dotenv = _orig_load_dotenv

    print("-" * 64)
    total = passed + failed
    print(f"SUMMARY: {passed}/{total} passed, {failed} failed")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    import json
    import sys

    try:  # robust Thai output on a cp1252 Windows console
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    cfg = load_voice_config()
    print("=" * 64)
    print("VOICE CONFIG — resolved (secrets masked)")
    print("=" * 64)
    print(json.dumps(cfg.redacted(), ensure_ascii=False, indent=2))
    try:
        cfg.validate()
        print("\n[OK] all required env present")
    except RuntimeError as e:
        print("\n[INCOMPLETE]\n" + str(e))

    print("\n" + "=" * 64)
    print("TURN-TAKING CONFIG — self-test")
    print("=" * 64)
    sys.exit(_run_self_test())
