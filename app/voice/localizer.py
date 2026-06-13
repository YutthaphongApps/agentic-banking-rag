"""
app/voice/localizer.py - Spoken localizer for the voice layer (additive).

Turns the brain's full, chat-style answer into something natural to SPEAK,
WITHOUT touching the brain. `RecoveryResponse.message` is never mutated — this
only computes a derived string for TTS. The full answer + citations still go to
the transcript panel (via the data channel) and to the handoff/audit (via the
case + response, both untouched).

Two transforms:
  1. strip_citations()  - deterministic, 0 ms, ALWAYS applied to spoken text:
     remove every "[Source: ...]" tag. Citations remain in the panel/audit.
  2. to_spoken()        - on a long grounded SOP answer (and only then), compress
     to 2-3 spoken Thai sentences via a FAITHFUL summarizer, then append a short
     "want the full steps?" offer. Short/critical turns (greeting, prompts,
     handoff, refusal) are spoken as-is (just citation-stripped).

The summarizer is strictly a COMPRESSOR: the system prompt forbids adding,
removing, or changing any fact/number/step (banking accuracy). It uses its own
lightweight Azure OpenAI client built from app.config.settings (same key /
managed-identity logic as rag_service, but the voice layer never reaches into
rag_service internals). If the LLM call fails or returns empty, a deterministic
fallback (first 2-3 lines/sentences of the stripped answer + offer) is used —
localization must NEVER block or break a turn.
"""
from __future__ import annotations

import logging
import re
from typing import Callable, Optional

from app.schemas.recovery import RecoveryResponse

logger = logging.getLogger("app.voice.localizer")

# Matches "[Source: file.txt]", "[ Source : a.txt, b.txt ]", case-insensitive,
# plus any leading whitespace so removal doesn't leave double spaces.
_CITATION_RE = re.compile(r"\s*\[\s*source\s*:[^\]]*\]", re.IGNORECASE)

# Deterministic "I want the full thing" detector → speak the full (stripped)
# answer instead of the short version.
_DETAIL_KEYWORDS = [
    "อ่านทีละขั้น", "ทีละขั้น", "ทีละข้อ", "ละเอียด", "ทั้งหมด", "อ่านเลย",
    "อ่านให้ฟัง", "ขอแบบเต็ม", "เต็มๆ", "step by step", "read all", "read it all",
    "in full", "details", "full version",
]

# Faithful-compression system prompt. COMPRESS, do not rewrite or invent.
_LOCALIZE_SYSTEM = (
    "คุณคือผู้ช่วยที่ย่อคำตอบให้สั้นลงสำหรับ 'การพูดออกเสียง' (TTS) เป็นภาษาไทย\n"
    "งานของคุณ: บีบอัดข้อความที่ได้รับให้เหลือ 2-3 ประโยคสั้นๆ เป็นภาษาพูดที่เป็นธรรมชาติ "
    "สุภาพ ผู้พูดเป็นผู้หญิง ลงท้ายด้วย ค่ะ หรือ นะคะ เท่านั้น (ห้ามใช้ ครับ และห้ามเขียน "
    "ครับ/ค่ะ) โดยเน้นการกระทำหลักที่ผู้ใช้ต้องทำก่อน\n"
    "\n"
    "ข้อบังคับเด็ดขาด (ห้ามฝ่าฝืน — เป็นข้อมูลธนาคาร ต้องถูกต้อง 100%):\n"
    "- นี่คือการ 'บีบอัด' ไม่ใช่การเขียนใหม่ ใช้เฉพาะข้อมูลที่อยู่ในต้นฉบับเท่านั้น\n"
    "- ห้ามเพิ่ม เปลี่ยน หรือแต่งข้อเท็จจริง ตัวเลข ระยะเวลา จำนวน เงื่อนไข หรือขั้นตอนใดๆ "
    "ที่ไม่มีในต้นฉบับ\n"
    "- ห้ามคาดเดาหรือเติมรายละเอียดเฉพาะที่ไม่ได้ระบุไว้\n"
    "- ห้ามใส่ [Source: ...] หรือ citation ใดๆ\n"
    "- ตอบเป็นข้อความพูดล้วนๆ ไม่ต้องมีหัวข้อ ไม่ต้องมี bullet ไม่ต้องมีเครื่องหมายมาร์กดาวน์"
)

# chat_model_deployment is gpt-5-mini, a REASONING model: with default effort the
# compression call burns 8-12s AND often spends the whole token budget on hidden
# reasoning, returning empty content. This is a trivial compression, so request
# minimal reasoning → ~1.6-4s and reliably non-empty (measured). If a deployment
# rejects the param the call raises and to_spoken() degrades to the deterministic
# fallback. 600 completion tokens comfortably fits a 2-3 sentence Thai reply.
_LOCALIZE_REASONING_EFFORT = "minimal"
_LOCALIZE_MAX_TOKENS = 600

# Lazily-built, process-wide client (built once on first SOP-answer turn).
_client = None


# ── Male→female polite-particle normalization (SPOKEN text only) ──
# The TTS persona is FEMALE (Premwadee / the locked Gemini style prompt), but the
# brain's canned prompts/refusals (dialogue_service, security_guard) end in
# "ครับ/นะครับ", and chat-style text sometimes writes the literal slash pair
# "ครับ/ค่ะ" — which TTS reads out loud. Normalize deterministically before TTS;
# response.message is never mutated (panel/handoff/audit keep the original).
# Thai grammar: the female QUESTION particle is "คะ" (ใช่ไหมคะ), the STATEMENT
# particle is "ค่ะ" — so a question word right before (or a "?" right after)
# "ครับ" maps to "คะ", everything else to "ค่ะ". "นะครับ" is always "นะคะ".
# NOTE: colloquial "คับ" is deliberately NOT mapped (it is also a real word,
# เสื้อคับ; the brain never writes it). Pronouns (ผม→ดิฉัน) are out of scope.
_FEMALE_PARTICLE = r"นะคะ|ค่ะ|คะ"
_MALE_PARTICLE = r"นะครับ|ครับผม|ครับ"
# Slash pairs in either order, optional spaces → keep the female member.
_PAIR_MF_RE = re.compile(rf"(?:{_MALE_PARTICLE})\s*/\s*({_FEMALE_PARTICLE})")
_PAIR_FM_RE = re.compile(rf"({_FEMALE_PARTICLE})\s*/\s*(?:{_MALE_PARTICLE})")
_Q_WORDS = (
    r"ไหม|มั้ย|ไหน|ใด|เหรอ|หรอ|รึเปล่า|หรือเปล่า|รึยัง|หรือยัง"
    r"|เท่าไหร่|เท่าไร|อะไร|ทำไม|เมื่อไหร่|เมื่อไร|อย่างไร|ยังไง"
)
_Q_BEFORE_RE = re.compile(rf"({_Q_WORDS})\s*(?:นะครับ|ครับ)")
_Q_AFTER_RE = re.compile(r"(?:นะครับ|ครับ)(\s*\?)")


def normalize_polite_particles(text: str) -> str:
    """Rewrite male polite particles to the female persona's (idempotent)."""
    if not text or "ครับ" not in text:
        return text
    out = _PAIR_MF_RE.sub(r"\1", text)
    out = _PAIR_FM_RE.sub(r"\1", out)
    out = _Q_BEFORE_RE.sub(r"\1คะ", out)
    out = _Q_AFTER_RE.sub(r"คะ\1", out)
    out = out.replace("นะครับ", "นะคะ").replace("ครับผม", "ค่ะ").replace("ครับ", "ค่ะ")
    return out


def strip_citations(text: str) -> str:
    """Remove every [Source: ...] tag and tidy the whitespace it leaves behind."""
    if not text:
        return text
    cleaned = _CITATION_RE.sub("", text)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    cleaned = "\n".join(line.rstrip() for line in cleaned.splitlines())
    return cleaned.strip()


def wants_detail(user_text: str | None) -> bool:
    """True if the user asked to hear the full/step-by-step answer."""
    low = (user_text or "").lower()
    return any(k.lower() in low for k in _DETAIL_KEYWORDS)


def _get_client():
    """Build (once) a lightweight AzureOpenAI client from settings — same dual
    key/managed-identity auth as rag_service, but without touching its internals."""
    global _client
    if _client is not None:
        return _client

    from openai import AzureOpenAI

    from app.config import settings

    common = dict(
        azure_endpoint=settings.azure_openai_endpoint,
        api_version=settings.azure_openai_api_version,
        max_retries=1,      # tight: this is a non-critical, fallback-covered call
        timeout=20.0,
    )
    if settings.azure_openai_api_key:
        _client = AzureOpenAI(api_key=settings.azure_openai_api_key, **common)
    else:
        from azure.identity import DefaultAzureCredential, get_bearer_token_provider

        scope = "https://cognitiveservices.azure.com/.default"
        token_provider = get_bearer_token_provider(DefaultAzureCredential(), scope)
        _client = AzureOpenAI(azure_ad_token_provider=token_provider, **common)
    logger.info("localizer Azure OpenAI client ready (auth=%s)",
                "api_key" if settings.azure_openai_api_key else "managed_identity")
    return _client


def _llm_summarize(base: str) -> str:
    """Faithful compression via Azure OpenAI. Raises on failure (caller falls back)."""
    from app.config import settings

    client = _get_client()
    resp = client.chat.completions.create(
        model=settings.chat_model_deployment,
        messages=[
            {"role": "system", "content": _LOCALIZE_SYSTEM},
            {"role": "user", "content": base},
        ],
        max_completion_tokens=_LOCALIZE_MAX_TOKENS,
        reasoning_effort=_LOCALIZE_REASONING_EFFORT,
    )
    return (resp.choices[0].message.content or "").strip()


def _fallback_short(base: str, max_parts: int = 3) -> str:
    """Deterministic compression: first few lines (SOP answers are bulleted) or,
    if single-line, first few sentences. Never calls the network."""
    parts = [p.strip() for p in base.splitlines() if p.strip()]
    if len(parts) <= 1:
        parts = [p.strip() for p in re.split(r"(?<=[.!?。])\s+", base) if p.strip()]
    return " ".join(parts[:max_parts]).strip()


def to_spoken(
    response: RecoveryResponse,
    *,
    enabled: bool,
    offer_text: str,
    detail_requested: bool = False,
    summarize: Optional[Callable[[str], str]] = None,
) -> str:
    """Compute the text to SPEAK for this turn (never mutates response.message).

    Citations are ALWAYS stripped and male polite particles are ALWAYS normalized
    to the female persona's (ครับ/นะครับ/"ครับ/ค่ะ" → ค่ะ/คะ/นะคะ). The answer is
    only shortened when the localizer is enabled AND this is a genuine long
    grounded SOP answer (has sources, not refused, not escalating) AND the user
    didn't ask for the full version.
    """
    base = normalize_polite_particles(strip_citations(response.message or ""))

    # Speak short/critical/non-SOP turns as-is (greeting, prompts, handoff,
    # refusal), respect the A/B toggle, and honour an explicit detail request.
    if (
        not enabled
        or detail_requested
        or response.should_escalate
        or response.refused
        or not response.sources
    ):
        return base

    fn = summarize or _llm_summarize
    try:
        short = (fn(base) or "").strip()
        if not short:
            raise ValueError("empty summary")
    except Exception as exc:  # noqa: BLE001 - any failure → deterministic fallback
        logger.warning("localizer summarize failed (%s); using deterministic fallback", exc)
        short = _fallback_short(base)

    # Belt-and-suspenders: never let a citation tag or a male particle (the
    # compressor LLM can still slip one in) leak to TTS.
    short = normalize_polite_particles(strip_citations(short))
    if offer_text:
        short = f"{short} {offer_text}".strip()
    return short


# ─────────────────────────────────────────────────────────────────────────────
# Self-test (stubbed summarizer — no Azure, no network).
# ─────────────────────────────────────────────────────────────────────────────
def _run_self_test() -> int:
    import sys
    from datetime import datetime

    try:  # robust Thai output on a cp1252 Windows console
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    from app.schemas.chat import SourceCitation

    passed = failed = 0

    def check(name: str, condition: bool, detail: str = "") -> None:
        nonlocal passed, failed
        passed += condition
        failed += not condition
        print(f"[{'PASS' if condition else 'FAIL'}] {name}" + (f" :: {detail}" if detail else ""))

    OFFER = "อยากให้อ่านทีละขั้นไหมคะ"
    SOP_FULL = (
        "ขั้นตอนการลงทะเบียนอุปกรณ์ใหม่:\n"
        "1. เปิดแอปธนาคารบนเครื่องใหม่ [Source: recovery_device_change_sop.txt]\n"
        "2. เลือกยืนยันตัวตนด้วยบัตรประชาชน [Source: recovery_device_change_sop.txt]\n"
        "3. รอ SMS ยืนยันภายใน 24 ชั่วโมง [Source: recovery_device_change_sop.txt]"
    )

    def resp(message, *, sources=True, refused=False, escalate=False, state="recommend_sop"):
        return RecoveryResponse(
            request_id="r", case_id="c", session_id="s",
            message=message, current_state=state, intent="device_change",
            sources=([SourceCitation(source_file="recovery_device_change_sop.txt",
                                     chunk_id=0, category="recovery", score=0.9, rerank_score=2.7)]
                     if sources else []),
            refused=refused, should_escalate=escalate,
            escalation_status="escalated" if escalate else "none",
            processing_time_ms=1.0, timestamp=datetime.utcnow(),
        )

    # Stub summarizer that ONLY compresses (no invented facts) — records calls.
    calls = {"n": 0}

    def fake_summarize(base: str) -> str:
        calls["n"] += 1
        return "เปิดแอปบนเครื่องใหม่ ยืนยันตัวตนด้วยบัตรประชาชน แล้วรอ SMS ยืนยันภายใน 24 ชั่วโมงค่ะ"

    print("=" * 64)
    print("SPOKEN LOCALIZER — strip citations + faithful short (stubbed)")
    print("=" * 64)

    # strip_citations determinism
    s = strip_citations(SOP_FULL)
    check("strip removes ALL [Source:] tags", "[Source:" not in s and "[source:" not in s.lower(), s[:60])
    check("strip removes multiple tags", s.count("Source") == 0)
    check("strip keeps the actual steps", "ลงทะเบียนอุปกรณ์ใหม่" in s and "บัตรประชาชน" in s)

    # SOP answer, localizer ON → shortened, no citations, offer appended, full preserved
    r = resp(SOP_FULL)
    spoken = to_spoken(r, enabled=True, offer_text=OFFER, summarize=fake_summarize)
    check("ON: summarize was called", calls["n"] == 1)
    check("ON: spoken has NO citation", "[source:" not in spoken.lower())
    check("ON: spoken is short (< full)", len(spoken) < len(SOP_FULL))
    check("ON: spoken ends with the offer", spoken.endswith(OFFER), spoken[-40:])
    check("ON: FULL message preserved (still has citations)",
          r.message == SOP_FULL and "[Source:" in r.message)

    # Toggle OFF → speak full (stripped), NO summarize call, no offer
    calls["n"] = 0
    spoken_off = to_spoken(r, enabled=False, offer_text=OFFER, summarize=fake_summarize)
    check("OFF: summarize NOT called", calls["n"] == 0)
    check("OFF: spoken == stripped full", spoken_off == strip_citations(SOP_FULL))
    check("OFF: no offer appended", not spoken_off.endswith(OFFER))
    check("OFF: citations still stripped from spoken", "[source:" not in spoken_off.lower())

    # detail requested → full stripped, no summarize, no offer
    calls["n"] = 0
    spoken_detail = to_spoken(r, enabled=True, offer_text=OFFER, detail_requested=True,
                              summarize=fake_summarize)
    check("detail: summarize NOT called", calls["n"] == 0)
    check("detail: spoken == stripped full", spoken_detail == strip_citations(SOP_FULL))

    # wants_detail detector
    check("wants_detail Thai", wants_detail("ขออ่านทีละขั้นเลยครับ"))
    check("wants_detail English", wants_detail("read it all please"))
    check("wants_detail negative", not wants_detail("เปลี่ยนมือถือใหม่"))

    # escalate / refused / no-sources → no summarize, just stripped base
    calls["n"] = 0
    esc = resp("ขอโอนเรื่องให้เจ้าหน้าที่นะคะ", sources=False, escalate=True, state="escalate")
    check("escalate: stripped base only", to_spoken(esc, enabled=True, offer_text=OFFER,
          summarize=fake_summarize) == "ขอโอนเรื่องให้เจ้าหน้าที่นะคะ")
    ref = resp("เพื่อความปลอดภัย กรุณาอย่าบอกรหัสกับใครนะคะ", refused=True)
    check("refused: stripped base only", to_spoken(ref, enabled=True, offer_text=OFFER,
          summarize=fake_summarize) == "เพื่อความปลอดภัย กรุณาอย่าบอกรหัสกับใครนะคะ")
    prompt = resp("ปกติท่านเข้าใช้งานผ่านช่องทางไหนคะ", sources=False, state="gather_context")
    check("prompt(no sources): stripped base only", to_spoken(prompt, enabled=True,
          offer_text=OFFER, summarize=fake_summarize) == "ปกติท่านเข้าใช้งานผ่านช่องทางไหนคะ")
    check("escalate/refused/prompt: summarize NOT called", calls["n"] == 0)

    # ── Male→female polite-particle normalization (the TTS persona is female) ──
    npp = normalize_polite_particles
    # slash pairs, both orders, with/without spaces → female member kept
    check("pair ครับ/ค่ะ → ค่ะ", npp("ขอบคุณครับ/ค่ะ") == "ขอบคุณค่ะ", npp("ขอบคุณครับ/ค่ะ"))
    check("pair ค่ะ/ครับ → ค่ะ", npp("ได้เลยค่ะ/ครับ") == "ได้เลยค่ะ")
    check("pair spaced ครับ / ค่ะ → ค่ะ", npp("ขอบคุณครับ / ค่ะ") == "ขอบคุณค่ะ")
    check("pair นะครับ/นะคะ → นะคะ", npp("รอสักครู่นะครับ/นะคะ") == "รอสักครู่นะคะ")
    check("pair question ใช่ไหมครับ/คะ → ใช่ไหมคะ", npp("ใช่ไหมครับ/คะ") == "ใช่ไหมคะ")
    # standalone statements → ค่ะ; นะครับ → นะคะ
    check("ขออภัยครับ → ขออภัยค่ะ", npp("ขออภัยครับ ระบบไม่พบข้อมูล")
          == "ขออภัยค่ะ ระบบไม่พบข้อมูล")
    check("นะครับ → นะคะ", npp("ขอโอนเรื่องให้เจ้าหน้าที่ดูแลต่อนะครับ")
          == "ขอโอนเรื่องให้เจ้าหน้าที่ดูแลต่อนะคะ")
    check("ครับผม → ค่ะ", npp("รับทราบครับผม") == "รับทราบค่ะ")
    # questions → คะ (high tone), the real brain prompt strings
    check("ได้ไหมครับ → ได้ไหมคะ", npp("รบกวนเล่าปัญหาสั้นๆ ได้ไหมครับ")
          == "รบกวนเล่าปัญหาสั้นๆ ได้ไหมคะ")
    check("ช่องทางไหนครับ → ไหนคะ", npp("ท่านต้องการรีเซ็ต PIN ผ่านช่องทางไหนครับ")
          == "ท่านต้องการรีเซ็ต PIN ผ่านช่องทางไหนคะ")
    check("สาเหตุใดครับ → ใดคะ", npp("บัญชีถูกล็อกจากสาเหตุใดครับ")
          == "บัญชีถูกล็อกจากสาเหตุใดคะ")
    check("ไหม ครับ? → ไหมคะ?", npp("สะดวกไหม ครับ?") == "สะดวกไหมคะ?")
    check("ครับ? (no q-word) → คะ?", npp("สะดวกครับ?") == "สะดวกคะ?")
    # mixed: question + statement in one string (the real OTP prompt)
    check("mixed q+statement", npp("ท่านได้รับ SMS รหัส OTP บ้างไหมครับ — รบกวนอย่าพิมพ์ตัวรหัสนะครับ")
          == "ท่านได้รับ SMS รหัส OTP บ้างไหมคะ — รบกวนอย่าพิมพ์ตัวรหัสนะคะ")
    # female / particle-free text untouched; idempotent
    check("female text untouched", npp("สวัสดีค่ะ ยินดีให้บริการนะคะ")
          == "สวัสดีค่ะ ยินดีให้บริการนะคะ")
    check("no-particle text untouched", npp("กรุณาปรับปรุงข้อมูลในแอป")
          == "กรุณาปรับปรุงข้อมูลในแอป")
    check("idempotent", npp(npp("ขอบคุณครับ/ค่ะ ได้ไหมครับ"))
          == npp("ขอบคุณครับ/ค่ะ ได้ไหมครับ"))
    check("no ครับ survives", "ครับ" not in npp(
        "ขออภัยครับ ทำได้ไหมครับ ขอบคุณครับ/ค่ะ นะครับ"))
    # integration: to_spoken normalizes ALL branches (refusal + summarized)
    refm = resp("เพื่อความปลอดภัย ระบบจะไม่ขอรหัสผ่านของท่านครับ", refused=True)
    check("to_spoken(refusal): ครับ → ค่ะ",
          to_spoken(refm, enabled=True, offer_text=OFFER, summarize=fake_summarize)
          == "เพื่อความปลอดภัย ระบบจะไม่ขอรหัสผ่านของท่านค่ะ")

    def male_summarize(_base: str) -> str:
        return "เปิดแอปบนเครื่องใหม่ แล้วยืนยันตัวตนครับ/ค่ะ"

    spoken_m = to_spoken(resp(SOP_FULL), enabled=True, offer_text=OFFER,
                         summarize=male_summarize)
    check("to_spoken(summary): LLM's ครับ/ค่ะ normalized", "ครับ" not in spoken_m, spoken_m)
    check("to_spoken(summary): female form kept", "ยืนยันตัวตนค่ะ" in spoken_m, spoken_m)

    # LLM failure → deterministic fallback (no crash), still stripped + offer
    def boom(_base: str) -> str:
        raise RuntimeError("simulated Azure failure")

    spoken_fb = to_spoken(r, enabled=True, offer_text=OFFER, summarize=boom)
    check("fallback: no crash, returns text", bool(spoken_fb))
    check("fallback: no citations", "[source:" not in spoken_fb.lower())
    check("fallback: offer appended", spoken_fb.endswith(OFFER))
    check("fallback: shorter than full", len(spoken_fb) < len(SOP_FULL))

    print("\n" + "-" * 64)
    total = passed + failed
    print(f"SUMMARY: {passed}/{total} passed, {failed} failed")
    print("-" * 64)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    import sys

    sys.exit(_run_self_test())
