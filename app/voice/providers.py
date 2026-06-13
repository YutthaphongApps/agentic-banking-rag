"""
app/voice/providers.py - Swappable STT/TTS factory seam.

The ONLY place that knows which speech vendor is wired. Selection is env-driven
(VOICE_STT_PROVIDER / VOICE_TTS_PROVIDER), default "azure" with Thai (th-TH).
This is the clean seam to drop in self-hosted Typhoon ASR + a custom Thai voice
later — add a branch, no other file changes. Nothing downstream hardcodes Azure.

Per the build decision: do NOT fall back to OpenAI TTS for Thai (quality). If an
unknown provider is configured, fail loudly.
"""
from __future__ import annotations

import dataclasses
import logging

from livekit.agents import stt as stt_base
from livekit.agents import tts as tts_base
from livekit.agents.tts import StreamAdapter
from livekit.agents.tts.stream_adapter import StreamAdapterWrapper
from livekit.agents.types import APIConnectOptions, DEFAULT_API_CONNECT_OPTIONS

from app.voice.thai_tokenizer import MAX_CHUNK_CHARS, ThaiSentenceTokenizer

# IMPORTANT: import speech plugins at MODULE TOP-LEVEL so their
# `Plugin.register_plugin(...)` runs at import time on the MAIN thread. The
# worker entrypoint imports this module on the main thread (via agent.py's
# top-level `from app.voice.providers import build_stt, build_tts`), so by the
# time a job runs in a job-runner thread the plugin is already registered. A lazy
# import inside build_stt/build_tts would register on the worker thread →
# "RuntimeError: Plugins must be registered on the main thread". (silero is
# imported at agent.py top for the same reason.)
from livekit.plugins import azure
from livekit.plugins import elevenlabs
from livekit.plugins import google
from google.cloud import texttospeech  # AudioEncoding enum for the Google TTS fix

# Typhoon / self-hosted is a planned seam — NOT installed yet, so it stays a
# guarded optional import (None when absent) instead of a hard top-level import.
try:  # pragma: no cover - optional, not wired yet
    from livekit.plugins import typhoon as _typhoon  # type: ignore
except Exception:  # noqa: BLE001 - plugin simply not installed
    _typhoon = None

from app.voice.config import VoiceConfig, get_voice_config

logger = logging.getLogger("app.voice.providers")


class _TimeoutStreamAdapter(StreamAdapter):
    """StreamAdapter that forces a per-synthesize `timeout` on the wrapped TTS.

    A non-streaming TTS is normally auto-wrapped by the framework's StreamAdapter
    with (a) the blingfire tokenizer — which DOESN'T split Thai — and (b) the 10s
    default conn timeout. We wrap it ourselves instead with a Thai-aware tokenizer
    (per-sentence synth) AND a longer timeout as a safety net (VOICE_TTS_TIMEOUT).
    The wrapper threads the conn timeout down to each chunk's synthesize() call.
    """

    def __init__(self, *, tts: tts_base.TTS, sentence_tokenizer, timeout: float) -> None:
        super().__init__(tts=tts, sentence_tokenizer=sentence_tokenizer)
        self._synth_timeout = timeout

    def stream(
        self, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> StreamAdapterWrapper:
        conn_options = dataclasses.replace(conn_options, timeout=self._synth_timeout)
        return StreamAdapterWrapper(tts=self, conn_options=conn_options)


def build_stt(cfg: VoiceConfig | None = None) -> stt_base.STT:
    """Construct the speech-to-text engine for the configured provider."""
    cfg = cfg or get_voice_config()
    provider = (cfg.stt_provider or "azure").lower()

    if provider == "azure":
        logger.info("STT provider=azure language=%s", cfg.stt_language)
        return azure.STT(
            speech_key=cfg.azure_speech_key,
            speech_region=cfg.azure_speech_region,
            language=cfg.stt_language,
        )

    # TODO(typhoon): self-hosted Typhoon ASR — wrap as a livekit stt.STT
    # (streaming or a stt.StreamAdapter around a non-streaming recognizer) and
    # return it here. Keep the same signature so nothing downstream changes.
    if provider == "typhoon":
        raise NotImplementedError(
            "VOICE_STT_PROVIDER=typhoon is a planned self-hosted seam, not wired yet. "
            "Use 'azure' for now."
        )

    raise ValueError(
        f"Unknown VOICE_STT_PROVIDER={cfg.stt_provider!r}. Supported: 'azure' (Typhoon planned)."
    )


def build_tts(cfg: VoiceConfig | None = None) -> tts_base.TTS:
    """Construct the text-to-speech engine for the configured provider."""
    cfg = cfg or get_voice_config()
    provider = (cfg.tts_provider or "azure").lower()

    if provider == "azure":
        logger.info("TTS provider=azure voice=%s", cfg.tts_voice)
        return azure.TTS(
            speech_key=cfg.azure_speech_key,
            speech_region=cfg.azure_speech_region,
            voice=cfg.tts_voice,
            language=cfg.stt_language,
        )

    if provider == "elevenlabs":
        # Frontier multilingual TTS (Thai-capable via the v2.5 turbo/flash models).
        # The localizer already produced the spoken text; it's fed to whichever TTS
        # is selected — citation/panel handling is unchanged. NOTE: synthesis runs
        # on ElevenLabs (US) — demo only; prod under PDPA/residency needs a
        # Thai-resident TTS (see README + BACKLOG phase-3 voice item).
        logger.info("TTS provider=elevenlabs voice_id=%s model=%s", cfg.tts_voice_id, cfg.tts_model)
        return elevenlabs.TTS(
            api_key=cfg.elevenlabs_api_key,
            voice_id=cfg.tts_voice_id,
            model=cfg.tts_model,
        )

    if provider == "google":
        # Google Cloud TTS — TWO env-swappable sub-modes (kept so I can A/B the voice
        # with no code change). The localizer already produced the spoken text; it's
        # fed here unchanged (citation/panel handling unchanged).
        #   • Gemini-TTS (DEFAULT): model=gemini-2.5-flash-tts, a bare voice name
        #     (e.g. Algieba) + a style `prompt` controlling tone/delivery.
        #   • Chirp 3 HD (stock, swap-back): VOICE_TTS_GOOGLE_MODEL=chirp_3 +
        #     VOICE_TTS_GOOGLE_VOICE=th-TH-Chirp3-HD-<name> (Chirp ignores `prompt`).
        # NOTE: synthesis runs in `location`. Chirp 3 HD is in asia-southeast1
        # (Singapore, SEA residency tier). ⚠️ Gemini-TTS models are commonly only in
        # `global`/`us` — if Gemini 400s in SEA, set VOICE_TTS_GOOGLE_LOCATION=global.
        is_chirp = (cfg.tts_google_model or "").lower() == "chirp_3"
        logger.info("TTS provider=google model=%s voice=%s language=%s location=%s streaming=%s prompt=%s",
                    cfg.tts_google_model, cfg.tts_google_voice, cfg.tts_google_language,
                    cfg.tts_google_location, cfg.tts_google_streaming,
                    bool(cfg.tts_google_prompt) and not is_chirp)
        kwargs = dict(
            # Decoupled from cfg.stt_language: Gemini-TTS with locale=en-US is
            # steadier (less gender drift) than th-TH even on Thai text — A/B via
            # VOICE_TTS_GOOGLE_LANGUAGE. STT stays th-TH regardless.
            language=cfg.tts_google_language,
            voice_name=cfg.tts_google_voice,      # Gemini voice (Algieba) OR a Chirp 3 HD voice
            location=cfg.tts_google_location,
            credentials_file=cfg.google_credentials_path,
            sample_rate=24000,
            # The plugin defaults audio_encoding to PCM, which Chirp 3 HD rejects
            # (InvalidArgument 400 "...only supports LINEAR16, MP3, OGG_OPUS, MULAW,
            # ALAW"). LINEAR16 is in that set and also valid for Gemini-TTS; the
            # plugin maps it to audio/wav. Safe for both sub-modes.
            audio_encoding=texttospeech.AudioEncoding.LINEAR16,
            # OFF by default: the plugin's streaming path has an aclose() race that
            # tears the job down with no audio. Non-streaming synthesizes the full
            # (short) localized answer in one request. Opt in via VOICE_TTS_GOOGLE_STREAMING.
            use_streaming=cfg.tts_google_streaming,
        )
        if cfg.tts_google_model:
            kwargs["model_name"] = cfg.tts_google_model   # NOTE: param is model_name, not model
        # `prompt` is a Gemini-TTS-only style control. Pass it only for Gemini models
        # (Chirp ignores it) and only when non-empty, so a chirp_3 swap-back is clean.
        if cfg.tts_google_prompt and not is_chirp:
            kwargs["prompt"] = cfg.tts_google_prompt
        engine = google.TTS(**kwargs)

        if cfg.tts_google_streaming:
            # Opt-in plugin streaming path (its own tokenizer); leave as-is.
            return engine
        # DEFAULT (non-streaming): wrap so a long Thai answer is sentence-chunked
        # (the framework's blingfire default never splits Thai → one giant synth →
        # the 10s plugin timeout fires on SOP turns; see thai_tokenizer.py) and each
        # chunk gets the VOICE_TTS_TIMEOUT safety net + lower time-to-first-audio.
        logger.info("TTS google: Thai sentence-chunking ON (max=%d chars, timeout=%.0fs)",
                    MAX_CHUNK_CHARS, cfg.tts_timeout)
        return _TimeoutStreamAdapter(
            tts=engine,
            sentence_tokenizer=ThaiSentenceTokenizer(),
            timeout=cfg.tts_timeout,
        )

    # TODO(typhoon/custom-voice): self-hosted Thai neural voice — wrap as a
    # livekit tts.TTS and return it here.
    if provider in ("typhoon", "custom"):
        raise NotImplementedError(
            f"VOICE_TTS_PROVIDER={provider} is a planned self-hosted seam, not wired yet. "
            "Use 'azure' for now."
        )

    # Deliberately NO OpenAI-TTS fallback: poor Thai quality (build decision).
    raise ValueError(
        f"Unknown VOICE_TTS_PROVIDER={cfg.tts_provider!r}. Supported: 'azure', "
        "'elevenlabs', 'google' (Typhoon/custom planned). OpenAI TTS is "
        "intentionally not offered for Thai."
    )


if __name__ == "__main__":
    import sys
    try:  # robust Thai/→ output on a cp1252 Windows console
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    # Self-test: resolve provider selection WITHOUT constructing live engines
    # (constructing would need real Azure Speech creds + network). We only assert
    # the env→provider routing + unknown-provider rejection.
    passed = failed = 0

    def check(name: str, condition: bool, detail: str = "") -> None:
        global passed, failed
        passed += condition
        failed += not condition
        print(f"[{'PASS' if condition else 'FAIL'}] {name}" + (f" :: {detail}" if detail else ""))

    print("=" * 64)
    print("PROVIDERS — env → provider routing")
    print("=" * 64)

    base = VoiceConfig(azure_speech_key="x", azure_speech_region="swedencentral")
    check("default stt_provider is azure", base.stt_provider == "azure")
    check("default tts_provider is azure", base.tts_provider == "azure")
    check("default tts voice is th-TH", base.tts_voice.startswith("th-TH"))
    check("default stt language is th-TH", base.stt_language == "th-TH")
    check("default elevenlabs model is v2.5 turbo", base.tts_model == "eleven_turbo_v2_5")

    # All three TTS providers must CONSTRUCT without error (fake creds; no live synth).
    az_cfg = VoiceConfig(tts_provider="azure", azure_speech_key="x",
                         azure_speech_region="swedencentral", tts_voice="th-TH-PremwadeeNeural")
    tts_az = build_tts(az_cfg)
    check("build_tts(azure) constructs", isinstance(tts_az, tts_base.TTS), type(tts_az).__name__)

    el_cfg = VoiceConfig(tts_provider="elevenlabs", elevenlabs_api_key="x",
                         tts_voice_id="voice_xyz", tts_model="eleven_turbo_v2_5")
    tts_el = build_tts(el_cfg)
    check("build_tts(elevenlabs) constructs", isinstance(tts_el, tts_base.TTS), type(tts_el).__name__)

    # Chirp 3 HD stock sub-mode (swap-back path). Non-streaming default → wrapped in
    # the Thai-chunking StreamAdapter (so long Thai answers don't hit the 10s timeout).
    gg_cfg = VoiceConfig(tts_provider="google", google_credentials_path="fake.json",
                         tts_google_model="chirp_3",
                         tts_google_voice="th-TH-Chirp3-HD-Achernar", tts_google_location="asia-southeast1")
    tts_gg = build_tts(gg_cfg)
    check("build_tts(google/chirp_3) constructs", isinstance(tts_gg, tts_base.TTS), type(tts_gg).__name__)
    check("non-streaming google is wrapped (Thai chunking)", isinstance(tts_gg, _TimeoutStreamAdapter))
    check("wrapper advertises streaming capability", tts_gg.capabilities.streaming is True)
    check("chirp_3 keeps the chirp model_name (through wrapper)", tts_gg.model == "chirp_3", tts_gg.model)

    # Gemini-TTS sub-mode (the new default): model + voice + style prompt.
    gem_cfg = VoiceConfig(tts_provider="google", google_credentials_path="fake.json",
                          tts_google_model="gemini-2.5-flash-tts", tts_google_voice="Algieba",
                          tts_google_prompt="warm and bright", tts_google_location="global",
                          tts_timeout=25.0)
    tts_gem = build_tts(gem_cfg)
    check("build_tts(google/gemini) constructs", isinstance(tts_gem, tts_base.TTS), type(tts_gem).__name__)
    check("gemini model_name passes through wrapper", tts_gem.model == "gemini-2.5-flash-tts", tts_gem.model)
    check("VOICE_TTS_TIMEOUT applied to wrapper", tts_gem._synth_timeout == 25.0, str(tts_gem._synth_timeout))
    check("wrapper uses ThaiSentenceTokenizer",
          isinstance(tts_gem._sentence_tokenizer, ThaiSentenceTokenizer),
          type(tts_gem._sentence_tokenizer).__name__)

    # TTS language is decoupled from STT language (STT stays th-TH always).
    check("default tts_google_language is th-TH", base.tts_google_language == "th-TH")
    check("google TTS uses tts_google_language (default th-TH)",
          tts_gem._wrapped_tts._opts.voice.language_code == "th-TH",
          tts_gem._wrapped_tts._opts.voice.language_code)
    en_cfg = dataclasses.replace(gem_cfg, tts_google_language="en-US")
    tts_en = build_tts(en_cfg)
    check("tts_google_language=en-US reaches the google engine",
          tts_en._wrapped_tts._opts.voice.language_code == "en-US",
          tts_en._wrapped_tts._opts.voice.language_code)
    check("en-US TTS override leaves stt_language th-TH", en_cfg.stt_language == "th-TH")

    # Opt-in streaming path is NOT wrapped (uses the plugin's own stream).
    gem_str = VoiceConfig(tts_provider="google", google_credentials_path="fake.json",
                          tts_google_model="gemini-2.5-flash-tts", tts_google_voice="Algieba",
                          tts_google_streaming=True)
    tts_str = build_tts(gem_str)
    check("streaming opt-in is NOT wrapped", not isinstance(tts_str, _TimeoutStreamAdapter),
          type(tts_str).__name__)

    for bad in ("openai", "bogus", "deepgram"):
        cfg = VoiceConfig(stt_provider=bad, tts_provider=bad)
        try:
            build_tts(cfg)
            check(f"unknown tts provider {bad!r} rejected", False)
        except (ValueError, NotImplementedError):
            check(f"unknown/unsupported tts provider {bad!r} rejected", True)
        try:
            build_stt(cfg)
            check(f"unknown stt provider {bad!r} rejected", False)
        except (ValueError, NotImplementedError):
            check(f"unknown/unsupported stt provider {bad!r} rejected", True)

    print("\n" + "-" * 64)
    total = passed + failed
    print(f"SUMMARY: {passed}/{total} passed, {failed} failed")
    print("-" * 64)
    raise SystemExit(0 if failed == 0 else 1)
