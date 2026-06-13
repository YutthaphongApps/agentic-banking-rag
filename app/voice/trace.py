"""
app/voice/trace.py - Per-turn audit-timeline event for the demo trace viewer.

PURE + read-only on the brain: build_trace_event() maps fields that the recovery
turn result (RecoveryResponse) and the case observability ALREADY expose into a
compact event the web client renders as a timeline card. It adds nothing to the
brain — anything not already exposed (e.g. pii_masked) is simply omitted.

Published over the same LiveKit data-channel mechanism as the handoff panel
(see agent.py), on topic "trace" with type:"trace" so the web dispatches by type.
"""
from __future__ import annotations

from app.schemas.recovery import RecoveryResponse

# Data-channel topic the web client renders the trace timeline from.
TRACE_TOPIC = "trace"


def build_trace_event(
    turn_result: RecoveryResponse,
    turn_no: int,
    *,
    user_text: str | None = None,
    escalation_reason: str | None = None,
    tts_original: str | None = None,
    tts_spoken: str | None = None,
    ack: dict | None = None,
) -> dict:
    """Map an existing turn result → a trace event dict (no new brain fields).

    `user_text` (the STT text) and `escalation_reason` (on the case, not the
    result) are passed in by the voice layer — they come from existing
    observability, not from modifying the brain.

    `tts_original` / `tts_spoken` are the text handed to TTS BEFORE and AFTER the
    Thai number/currency/date verbalizer (app.voice.verbalizer). When both are
    given, a `tts` node is added auditing exactly what was voiced — `verbalized`
    is true iff the verbalizer changed the string. The display/panel keep the
    ORIGINAL (formatted) text; only the audio consumes the verbalized form.

    `ack` is the latency-masking filler audit from brain_llm
    ({"used": "llm"|"static"|"skipped", "text", "latency_ms"}): which filler (if
    any) was spoken while the brain was working. Added as an `ack_filler` node
    when provided.
    """
    sources = turn_result.sources or []
    sec = turn_result.security
    cred_blocked = bool(getattr(sec, "credential_request_blocked", False))
    refused = bool(turn_result.refused)
    escalate = bool(turn_result.should_escalate)

    event: dict = {
        "type": "trace",
        "turn": turn_no,
        "correlation_id": turn_result.request_id,
        "case_id": turn_result.case_id,
        "intent": turn_result.intent,
        "state": turn_result.current_state,
        "pii": {
            # Already on the result (security.pii_detected/pii_types) — same source
            # the guard node reads; no new brain field.
            "detected": bool(getattr(sec, "pii_detected", False)),
            "types": list(getattr(sec, "pii_types", []) or []),
        },
        "rag": {
            "retrieved": len(sources),
            "sop": sources[0].source_file if sources else None,
        },
        "guard": {
            # BUG B paths: credential output-guard fired and refused vs sanitized-kept.
            "credential_refused": cred_blocked and refused,
            "sanitized": cred_blocked and not refused,
        },
        "answer": {
            "grounded": turn_result.current_state == "recommend_sop" and not refused,
            "has_citation": len(sources) > 0,
        },
        "escalate": {
            "flag": escalate,
            "reason": escalation_reason if escalate else None,
        },
        "timings_ms": {"processing": round(turn_result.processing_time_ms, 1)},
    }
    # Include only when available (the brain result doesn't carry it).
    if user_text:
        event["user_text"] = user_text
    # The voiced-number audit: present once we know what TTS actually consumed.
    if tts_spoken is not None:
        event["tts"] = {
            "verbalized": tts_original != tts_spoken,
            "original": tts_original,
            "spoken": tts_spoken,
        }
    # The latency-masking filler audit (contextual ack vs static vs skipped).
    if ack is not None:
        event["ack_filler"] = {
            "used": ack.get("used"),
            "text": ack.get("text"),
            "latency_ms": ack.get("latency_ms"),
        }
    return event


def _run_self_test() -> int:
    import sys
    from datetime import datetime

    try:  # robust Thai output on a cp1252 Windows console
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    from app.schemas.chat import SecurityAudit, SourceCitation

    passed = failed = 0

    def check(name: str, condition: bool, detail: str = "") -> None:
        nonlocal passed, failed
        passed += condition
        failed += not condition
        print(f"[{'PASS' if condition else 'FAIL'}] {name}" + (f" :: {detail}" if detail else ""))

    def resp(**over) -> RecoveryResponse:
        base = dict(
            request_id="req_1", case_id="case_1", session_id="room_1",
            message="...", current_state="recommend_sop", intent="device_change",
            sources=[], refused=False, should_escalate=False, escalation_status="none",
            security=SecurityAudit(), processing_time_ms=12.34, timestamp=datetime.utcnow(),
        )
        base.update(over)
        return RecoveryResponse(**base)

    print("=" * 64)
    print("TRACE — build_trace_event")
    print("=" * 64)

    # ── Scenario A: clear device_change turn (SOP cited, no escalate) ──
    sop = SourceCitation(source_file="recovery_device_change_sop.txt", chunk_id=0,
                         category="recovery", score=0.9, rerank_score=2.7)
    a = build_trace_event(resp(sources=[sop]), 2, user_text="เปลี่ยนมือถือเครื่องใหม่แล้วเข้าแอปไม่ได้")
    check("A type/turn", a["type"] == "trace" and a["turn"] == 2)
    check("A correlation_id + case_id", a["correlation_id"] == "req_1" and a["case_id"] == "case_1")
    check("A intent + state", a["intent"] == "device_change" and a["state"] == "recommend_sop")
    check("A rag.sop cited", a["rag"]["sop"] == "recovery_device_change_sop.txt" and a["rag"]["retrieved"] == 1)
    check("A answer grounded + citation", a["answer"]["grounded"] and a["answer"]["has_citation"])
    check("A escalate flag false, reason None", a["escalate"]["flag"] is False and a["escalate"]["reason"] is None)
    check("A guard clean", not a["guard"]["credential_refused"] and not a["guard"]["sanitized"])
    check("A timings present", a["timings_ms"]["processing"] == 12.3)
    check("A user_text included", a.get("user_text", "").startswith("เปลี่ยนมือถือ"))
    check("A pii not detected by default", a["pii"]["detected"] is False and a["pii"]["types"] == [])

    # ── PII detected → reflected from response.security ──
    pii_sec = SecurityAudit(pii_detected=True, pii_types=["phone", "thai_national_id"])
    a_pii = build_trace_event(resp(security=pii_sec), 6)
    check("PII detected true + types", a_pii["pii"]["detected"] is True
          and a_pii["pii"]["types"] == ["phone", "thai_national_id"])

    # ── Scenario B: failed-after-sop → escalate sop_did_not_resolve ──
    b = build_trace_event(
        resp(current_state="escalate", should_escalate=True, sources=[], message="โอนเจ้าหน้าที่"),
        3, user_text="ทำตามแล้วยังเข้าไม่ได้", escalation_reason="sop_did_not_resolve")
    check("B escalate flag true + reason", b["escalate"]["flag"] is True and b["escalate"]["reason"] == "sop_did_not_resolve")
    check("B state escalate", b["state"] == "escalate")
    check("B answer not grounded", b["answer"]["grounded"] is False and b["answer"]["has_citation"] is False)
    check("B rag.sop None", b["rag"]["sop"] is None and b["rag"]["retrieved"] == 0)

    # ── Scenario C: credential sanitized vs refused (BUG B paths) ──
    san = build_trace_event(resp(security=SecurityAudit(credential_request_blocked=True), refused=False), 4)
    check("C sanitized kept (not refused)", san["guard"]["sanitized"] and not san["guard"]["credential_refused"])
    ref = build_trace_event(resp(security=SecurityAudit(credential_request_blocked=True),
                                 refused=True, refusal_reason="security_guard"), 5)
    check("C credential refused", ref["guard"]["credential_refused"] and not ref["guard"]["sanitized"])
    check("C user_text omitted when not provided", "user_text" not in san)

    # ── Scenario D: TTS verbalizer audit node ──
    no_tts = build_trace_event(resp(), 7)
    check("D no tts node when not provided", "tts" not in no_tts)

    voiced = build_trace_event(
        resp(message="ยอดคงเหลือ ฿12,500.75"), 8,
        tts_original="ยอดคงเหลือ ฿12,500.75",
        tts_spoken="ยอดคงเหลือ หนึ่งหมื่นสองพันห้าร้อยบาทเจ็ดสิบห้าสตางค์")
    check("D tts node present", "tts" in voiced)
    check("D tts verbalized=True when changed", voiced["tts"]["verbalized"] is True)
    check("D tts keeps ORIGINAL formatted text", voiced["tts"]["original"] == "ยอดคงเหลือ ฿12,500.75")
    check("D tts spoken has no currency symbol", "฿" not in voiced["tts"]["spoken"])

    same = build_trace_event(
        resp(), 9, tts_original="ขอบคุณค่ะ", tts_spoken="ขอบคุณค่ะ")
    check("D tts verbalized=False when no numbers", same["tts"]["verbalized"] is False)
    check("D tts node present even when unchanged", "tts" in same)

    # ── Scenario E: contextual-ack filler audit node ──
    no_ack = build_trace_event(resp(), 10)
    check("E no ack_filler node when not provided", "ack_filler" not in no_ack)

    llm_ack = build_trace_event(
        resp(), 11,
        ack={"used": "llm", "text": "ค่ะ เรื่องเข้าแอปไม่ได้ใช่ไหมคะ ขอสักครู่นะคะ",
             "latency_ms": 812.4})
    check("E ack_filler node present", "ack_filler" in llm_ack)
    check("E ack used=llm + text + latency",
          llm_ack["ack_filler"]["used"] == "llm"
          and llm_ack["ack_filler"]["text"].endswith("ขอสักครู่นะคะ")
          and llm_ack["ack_filler"]["latency_ms"] == 812.4)

    static_ack = build_trace_event(
        resp(), 12, ack={"used": "static", "text": "ขอสักครู่นะคะ", "latency_ms": 803.0})
    check("E ack used=static", static_ack["ack_filler"]["used"] == "static")

    skipped_ack = build_trace_event(
        resp(), 13, ack={"used": "skipped", "text": None, "latency_ms": 0.0})
    check("E ack used=skipped, text None",
          skipped_ack["ack_filler"]["used"] == "skipped"
          and skipped_ack["ack_filler"]["text"] is None)

    print("\n" + "-" * 64)
    total = passed + failed
    print(f"SUMMARY: {passed}/{total} passed, {failed} failed")
    print("-" * 64)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    import sys

    sys.exit(_run_self_test())
