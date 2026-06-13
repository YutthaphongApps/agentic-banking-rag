"""
app/voice/ack_filler.py - Contextual acknowledge-only filler (Phase 3 naturalness).

Upgrades the STATIC latency-masking filler ("ขอสักครู่นะคะ") to a short, contextual
acknowledgement that MIRRORS the user's topic without answering it, e.g.
"ค่ะ เรื่องเข้าแอปไม่ได้ใช่ไหมคะ ขอสักครู่นะคะ". Acknowledge-ONLY, enforced twice:

  1. The system prompt forbids content (no facts, no numbers, no steps, no
     system/menu names) — but prompts are not guarantees, so
  2. a CODE validation gate (validate_ack, not the LLM) re-checks the output:
     any digit (Arabic or Thai), any content keyword, too long, or a missing
     polite ending → reject. The gate is deliberately fail-safe: a false reject
     just means the static filler is spoken instead.

generate_ack() NEVER raises and self-terminates within timeout_s: timeout, API
error, empty output, or validation reject all return None → the caller falls
back to the static filler (deterministic fallback, like the localizer). It runs
CONCURRENTLY with the brain turn (see brain_llm._run) so it can only make the
filler better, never slower.

⏱ Measured (2026-06-11, gpt-5-mini, reasoning_effort=minimal): warm ~1.2s,
cold ~3.4s — at the default VOICE_ACK_TIMEOUT=0.8 most acks fall back to
static; set VOICE_ACK_TIMEOUT=1.5 to A/B the llm path live (the brain takes
~18s on SOP turns, so a 1.2s ack still masks usefully).
"""
from __future__ import annotations

import asyncio
import logging
import re
from typing import Callable, Optional

logger = logging.getLogger("app.voice.ack_filler")

# Acknowledge-only system prompt. Mirror the TOPIC, never the content.
_ACK_SYSTEM = (
    "คุณคือพนักงาน call center หญิงของธนาคาร พูดประโยค 'ตอบรับ' สั้นๆ หนึ่งประโยค "
    "เพื่อให้ลูกค้ารู้ว่าได้ยินปัญหาแล้ว ระหว่างรอระบบประมวลผล\n"
    "กติกาเด็ดขาด:\n"
    "- แค่ตอบรับ/สะท้อนหัวข้อที่ลูกค้าพูดเท่านั้น ห้ามตอบเนื้อหา ห้ามให้ข้อมูล "
    "ห้ามแนะนำวิธีแก้ ห้ามบอกขั้นตอน\n"
    "- ห้ามมีตัวเลขใดๆ ห้ามใช้คำว่า OTP หรือ PIN (ใช้คำว่า 'รหัส' แทนได้) "
    "ห้ามชื่อระบบ/เมนู/ปุ่ม\n"
    "- สั้นที่สุด ไม่เกินประมาณ 25 ตัวอักษร และลงท้ายด้วย ค่ะ หรือ นะคะ\n"
    "ตัวอย่างที่ดี: \"ค่ะ เรื่องเข้าแอปไม่ได้ใช่ไหมคะ ขอสักครู่นะคะ\" / "
    "\"รับทราบค่ะ เดี๋ยวตรวจสอบให้นะคะ\""
)
# This is a one-sentence ack; minimal reasoning for speed (same lesson as the
# localizer: default effort on gpt-5-mini burns seconds AND can return empty).
_ACK_REASONING_EFFORT = "minimal"
_ACK_MAX_TOKENS = 60

# ── Validation gate (code, not LLM) ─────────────────────────────────────────
# Any digit — Arabic or Thai numerals. An ack must never carry a number.
_DIGIT_RE = re.compile(r"[0-9๐-๙]")
# Content keywords: if any appears, the model answered instead of acknowledging.
# Checked case-insensitively. False positives are fine (→ static fallback).
_CONTENT_KEYWORDS = (
    "otp", "pin", "password", "ดาวน์โหลด", "ติดตั้ง", "กด", "ขั้นตอน", "บาท",
    "ลิงก์", "เว็บไซต์", "http", "www", "สาขา", "เมนู", "ปุ่ม",
)
# Female persona (matches the TTS voice): must end politely.
_POLITE_ENDINGS = ("ค่ะ", "คะ")  # "นะคะ"/"ไหมคะ" end with "คะ"
# The prompt asks for ~25 chars; the gate allows headroom for the mirrored topic
# (the good example above is ~43 chars). Beyond this it's content, not an ack.
_MAX_ACK_CHARS = 60


def validate_ack(text: str | None) -> tuple[bool, str]:
    """Code-side gate: (ok, reject_reason). Fail-safe — reject on any doubt."""
    cleaned = (text or "").strip()
    if not cleaned:
        return False, "empty"
    if len(cleaned) > _MAX_ACK_CHARS:
        return False, f"too_long:{len(cleaned)}"
    if _DIGIT_RE.search(cleaned):
        return False, "digits"
    low = cleaned.lower()
    for kw in _CONTENT_KEYWORDS:
        if kw in low:
            return False, f"content_keyword:{kw}"
    if not cleaned.endswith(_POLITE_ENDINGS):
        return False, "impolite_ending"
    return True, ""


def _llm_ack(user_text: str) -> str:
    """One short Azure OpenAI completion (same deployment + dual-auth client as
    the localizer). Raises on failure — generate_ack() turns that into None."""
    from app.config import settings
    from app.voice.localizer import _get_client

    resp = _get_client().chat.completions.create(
        model=settings.chat_model_deployment,
        messages=[
            {"role": "system", "content": _ACK_SYSTEM},
            {"role": "user", "content": user_text},
        ],
        max_completion_tokens=_ACK_MAX_TOKENS,
        reasoning_effort=_ACK_REASONING_EFFORT,
    )
    return (resp.choices[0].message.content or "").strip()


async def generate_ack(
    user_text: str,
    timeout_s: float,
    *,
    complete: Optional[Callable[[str], str]] = None,
) -> str | None:
    """Generate a validated contextual ack, or None (→ caller speaks the static
    filler). Never raises; returns within ~timeout_s. `complete` is injectable
    for tests (sync fn user_text → raw text); None → the Azure call."""
    fn = complete or _llm_ack
    try:
        raw = await asyncio.wait_for(asyncio.to_thread(fn, user_text), timeout=timeout_s)
    except asyncio.TimeoutError:
        # The worker thread can't be killed; it finishes in the background and
        # its result is discarded (same accepted pattern as the brain on barge-in).
        logger.info("ack generation exceeded %.2fs — static fallback", timeout_s)
        return None
    except Exception as exc:  # noqa: BLE001 - any failure → static fallback
        logger.warning("ack generation failed (%s) — static fallback", exc)
        return None

    ok, reason = validate_ack(raw)
    if not ok:
        logger.info("ack rejected by validation gate (%s): %r — static fallback",
                    reason, (raw or "")[:80])
        return None
    return raw.strip()


# ─────────────────────────────────────────────────────────────────────────────
# Self-test: every validation-gate reject case + the generate_ack fallback paths.
# (No Azure, no network — `complete` is stubbed throughout.)
# ─────────────────────────────────────────────────────────────────────────────
def _run_self_test() -> int:
    import sys
    import time

    try:  # robust Thai output on a cp1252 Windows console
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    passed = failed = 0

    def check(name: str, condition: bool, detail: str = "") -> None:
        nonlocal passed, failed
        passed += condition
        failed += not condition
        print(f"[{'PASS' if condition else 'FAIL'}] {name}" + (f" :: {detail}" if detail else ""))

    print("=" * 64)
    print("ACK FILLER — validation gate + fallback paths (LLM stubbed)")
    print("=" * 64)

    # ── Gate: accepts ────────────────────────────────────────────────────────
    for good in (
        "ค่ะ เรื่องเข้าแอปไม่ได้ใช่ไหมคะ ขอสักครู่นะคะ",
        "รับทราบค่ะ เดี๋ยวตรวจสอบให้นะคะ",
        "เรื่องลืมรหัสใช่ไหมคะ ขอสักครู่นะคะ",
        "ค่ะ",  # minimal polite ack
    ):
        ok, reason = validate_ack(good)
        check(f"gate accepts: {good[:32]}", ok, reason)

    # ── Gate: every reject class ─────────────────────────────────────────────
    rejects = [
        (None, "empty"),
        ("", "empty"),
        ("   ", "empty"),
        ("รอ 5 นาทีนะคะ", "digits"),                       # Arabic digit
        ("รอ ๕ นาทีนะคะ", "digits"),                       # Thai digit
        ("ค่ะ เรื่องโอทีพีใช่ไหมคะ รบกวนรอสักครู่นะคะ ระหว่างนี้ดิฉันขอตรวจสอบข้อมูลในระบบให้ก่อนนะคะ",
         "too_long"),                                       # over 60 chars
        ("เรื่อง OTP ใช่ไหมคะ ขอสักครู่นะคะ", "content_keyword"),
        ("เรื่อง otp ใช่ไหมคะ ขอสักครู่นะคะ", "content_keyword"),  # case-insensitive
        ("เรื่อง PIN ใช่ไหมคะ ขอสักครู่นะคะ", "content_keyword"),
        ("ลองกดเมนูตั้งค่านะคะ", "content_keyword"),         # กด/เมนู = answered
        ("ดาวน์โหลดแอปใหม่ก่อนนะคะ", "content_keyword"),
        ("เดี๋ยวแจ้งขั้นตอนให้นะคะ", "content_keyword"),
        ("ค่าธรรมเนียมไม่กี่บาทค่ะ", "content_keyword"),
        ("รับทราบครับ", "impolite_ending"),                  # male ending
        ("รับทราบ", "impolite_ending"),                      # no polite ending
    ]
    for text, want in rejects:
        ok, reason = validate_ack(text)
        check(f"gate rejects ({want}): {str(text)[:36]}",
              (not ok) and reason.startswith(want), f"got ok={ok} reason={reason}")

    # ── generate_ack paths ──────────────────────────────────────────────────
    async def main():
        # valid stub → returned as-is
        got = await generate_ack("เข้าแอปไม่ได้",
                                 timeout_s=1.0,
                                 complete=lambda t: "ค่ะ เรื่องเข้าแอปไม่ได้ใช่ไหมคะ ขอสักครู่นะคะ")
        check("generate: valid ack returned",
              got == "ค่ะ เรื่องเข้าแอปไม่ได้ใช่ไหมคะ ขอสักครู่นะคะ", str(got))

        # invalid stub (digits) → None
        got = await generate_ack("เข้าแอปไม่ได้", timeout_s=1.0,
                                 complete=lambda t: "รอ 5 นาทีนะคะ")
        check("generate: gate-rejected → None", got is None, str(got))

        # raising stub → None (never raises out)
        def boom(t):
            raise RuntimeError("simulated Azure failure")
        got = await generate_ack("เข้าแอปไม่ได้", timeout_s=1.0, complete=boom)
        check("generate: API error → None", got is None, str(got))

        # slow stub → timeout → None, and returns promptly (not after the stub)
        def slow(t):
            time.sleep(0.5)
            return "ค่ะ"
        t0 = time.perf_counter()
        got = await generate_ack("เข้าแอปไม่ได้", timeout_s=0.05, complete=slow)
        took = time.perf_counter() - t0
        check("generate: timeout → None", got is None, str(got))
        check("generate: timeout honoured (returned < 0.3s)", took < 0.3, f"{took:.2f}s")

        # empty stub → None
        got = await generate_ack("เข้าแอปไม่ได้", timeout_s=1.0, complete=lambda t: "  ")
        check("generate: empty → None", got is None, str(got))

    asyncio.run(main())

    print("\n" + "-" * 64)
    total = passed + failed
    print(f"SUMMARY: {passed}/{total} passed, {failed} failed")
    print("-" * 64)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    import sys

    sys.exit(_run_self_test())
