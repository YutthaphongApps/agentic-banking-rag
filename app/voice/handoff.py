"""
app/voice/handoff.py - Build the human-handoff packet for an escalated voice call.

When the recovery brain sets RecoveryResponse.should_escalate, the voice agent
hands off to a human. The packet given to the human agent (and rendered in the
web demo's handoff panel) is assembled ONLY from data the brain already produced:

  • case.summary()  (app/services/case_store.py)  → case_id, intent, state,
    status, collected_context (already PII-redacted), recommended_sop,
    escalation_status, escalation_reason, turn_count, correlation_ids
  • RecoveryResponse.sources                       → the SOP citation(s)
  • RecoveryResponse.message                       → the spoken handoff line

No invented fields. The case summary is non-secret by construction (no raw PII,
no credentials ever stored — see case_store.py compliance notes), so this packet
is safe to publish to the room data channel.
"""
from __future__ import annotations

from app.schemas.recovery import RecoveryResponse
from app.services.case_store import get_case_store

# Data-channel topic the web client listens on for the handoff panel.
HANDOFF_TOPIC = "handoff"

# ── Deterministic panel enrichment (no LLM) ──────────────────────────────────
# Human-readable reason, keyed by (intent, reason) with reason-level + generic
# fallbacks so an unmapped combo still produces something sensible.
_REASON_TEXT: dict[tuple[str, str], str] = {
    ("device_change", "sop_did_not_resolve"):
        "Customer followed the device-change SOP but still cannot access the app",
}
_REASON_TEXT_BY_REASON: dict[str, str] = {
    "sop_did_not_resolve": "Customer followed the SOP but the issue is unresolved",
    "fraud_signal": "Possible fraud / unauthorized access reported",
    "user_requested_human": "Customer explicitly requested a human agent",
    "repeated_secret_or_injection": "Repeated unsafe input (secret disclosure / injection)",
    "context_unclear": "Could not gather the required details after repeated attempts",
    "low_confidence": "No matching SOP found with sufficient confidence",
    "max_turns_exceeded": "Conversation exceeded the turn limit",
    "screen_flagged": "Pre-SOP screening flagged this case for a human",
    "intent_unclear": "Could not determine the customer's intent",
}

# Risk level, keyed by (intent, reason); then a reason-level override; else default.
_RISK_LEVEL: dict[tuple[str, str], str] = {
    ("device_change", "sop_did_not_resolve"): "Medium-High",
}
_RISK_BY_REASON: dict[str, str] = {
    "fraud_signal": "High",
    "repeated_secret_or_injection": "High",
}
_RISK_DEFAULT = "Medium"

# Suggested next action for the human agent, keyed by (intent, reason).
_NEXT_ACTION: dict[tuple[str, str], str] = {
    ("device_change", "sop_did_not_resolve"):
        "ให้เจ้าหน้าที่ตรวจสอบ device binding / identity recovery ผ่าน secure verification channel",
}
_NEXT_ACTION_DEFAULT = "ให้เจ้าหน้าที่ตรวจสอบและยืนยันตัวตนผ่านช่องทางที่ปลอดภัยของธนาคาร"

# Constant safety reminder shown on every handoff.
_SAFETY_NOTE = "ห้ามขอ OTP, PIN, password หรือข้อมูลลับผ่านเสียงหรือแชท"


def _reason_text(intent: str | None, reason: str | None) -> str:
    if (intent or "", reason or "") in _REASON_TEXT:
        return _REASON_TEXT[(intent or "", reason or "")]
    if reason in _REASON_TEXT_BY_REASON:
        return _REASON_TEXT_BY_REASON[reason]
    return f"Escalated to a human agent ({reason or 'unspecified'})"


def _risk_level(intent: str | None, reason: str | None) -> str:
    if (intent or "", reason or "") in _RISK_LEVEL:
        return _RISK_LEVEL[(intent or "", reason or "")]
    if reason in _RISK_BY_REASON:
        return _RISK_BY_REASON[reason]
    return _RISK_DEFAULT


def _suggested_next_action(intent: str | None, reason: str | None) -> str:
    return _NEXT_ACTION.get((intent or "", reason or ""), _NEXT_ACTION_DEFAULT)


# ── Readable Thai narrative summary (deterministic, no LLM) ───────────────────
_INTENT_DESC: dict[str, str] = {
    "device_change": "ลูกค้าเปลี่ยนมือถือเครื่องใหม่แล้วเข้าแอปไม่ได้",
    "otp_issue": "ลูกค้าไม่ได้รับรหัส OTP",
    "forgot_pin": "ลูกค้าลืม PIN",
    "account_locked": "บัญชีของลูกค้าถูกล็อก",
}
_CHANNEL_PHRASE: dict[str, str] = {
    "app": "ใช้งานผ่านแอป",
    "web": "ใช้งานผ่านเว็บ",
    "atm": "ใช้งานผ่านตู้ ATM",
}
_REASON_OUTCOME: dict[str, str] = {
    "sop_did_not_resolve": "ทำตามขั้นตอน self-service แล้วแต่ยังเข้าไม่ได้",
    "fraud_signal": "มีสัญญาณว่าอาจถูกฉ้อโกงหรือมีการเข้าถึงโดยไม่ได้รับอนุญาต",
    "user_requested_human": "ลูกค้าขอติดต่อเจ้าหน้าที่",
    "repeated_secret_or_injection": "พบการพิมพ์ข้อมูลที่ไม่ปลอดภัยซ้ำหลายครั้ง",
    "context_unclear": "ระบบไม่สามารถระบุรายละเอียดที่จำเป็นได้หลังสอบถามหลายครั้ง",
    "low_confidence": "ไม่พบขั้นตอนที่ตรงกับปัญหาในคู่มือ",
    "max_turns_exceeded": "การสนทนายาวเกินจำนวนรอบที่กำหนด",
    "screen_flagged": "ระบบคัดกรองส่งต่อให้เจ้าหน้าที่ดูแล",
    "intent_unclear": "ระบบไม่สามารถระบุปัญหาของลูกค้าได้",
}


def _summary_text(
    intent: str | None,
    context: dict[str, str] | None,
    reason: str | None,
    sop_given: bool,
) -> str:
    """Assemble a readable Thai narrative from case fields (deterministic, no LLM).

    device_change + channel=app + sop_did_not_resolve →
    "ลูกค้าเปลี่ยนมือถือเครื่องใหม่แล้วเข้าแอปไม่ได้ ใช้งานผ่านแอป ทำตามขั้นตอน self-service แล้วแต่ยังเข้าไม่ได้".
    Generic template for other intents/reasons (skips parts that aren't known).
    """
    parts: list[str] = [
        _INTENT_DESC.get(intent or "", "ลูกค้าต้องการความช่วยเหลือเรื่องการกู้คืนการเข้าใช้งานบัญชี")
    ]
    channel = (context or {}).get("channel")
    if channel in _CHANNEL_PHRASE:
        parts.append(_CHANNEL_PHRASE[channel])
    if reason in _REASON_OUTCOME:
        parts.append(_REASON_OUTCOME[reason])
    elif sop_given:
        parts.append("ได้รับคำแนะนำขั้นตอนแล้ว แต่ต้องการให้เจ้าหน้าที่ช่วยตรวจสอบเพิ่มเติม")
    return " ".join(parts)


def build_handoff_packet(session_id: str, response: RecoveryResponse) -> dict:
    """Assemble the non-secret handoff packet from the case + the turn response.

    Pulls the authoritative reason + recommended SOP + case summary from the case
    store (the reason is NOT on RecoveryResponse), and the SOP citation(s) from
    the response. Falls back gracefully if the case can't be found.
    """
    case = get_case_store().get_by_session(session_id)
    summary = case.summary() if case is not None else {}

    citations = [
        {
            "source_file": s.source_file,
            "category": s.category,
            "rerank_score": s.rerank_score,
        }
        for s in response.sources
    ]
    primary_sop = summary.get("recommended_sop") or (
        response.sources[0].source_file if response.sources else None
    )

    intent = response.intent or summary.get("intent")
    reason = summary.get("escalation_reason")                  # authoritative reason
    context = summary.get("collected_context", {})

    return {
        "type": HANDOFF_TOPIC,
        "case_id": response.case_id,
        "session_id": session_id,
        "request_id": response.request_id,
        "intent": intent,
        "reason": reason,                                     # authoritative reason code
        "escalation_status": response.escalation_status,
        "recommended_sop": primary_sop,                       # SOP filename
        "sop_citations": citations,                           # from response.sources
        "collected_context": context,                         # PII-redacted
        "turn_count": summary.get("turn_count"),
        "correlation_ids": summary.get("correlation_ids", []),
        "handoff_message": response.message,                  # spoken handoff line
        # ── Deterministic enrichment (no LLM) for the human agent ──
        "reason_text": _reason_text(intent, reason),
        "summary_text": _summary_text(intent, context, reason, bool(primary_sop)),
        "risk_level": _risk_level(intent, reason),
        "suggested_next_action": _suggested_next_action(intent, reason),
        "safety_note": _SAFETY_NOTE,
    }


if __name__ == "__main__":
    # Self-test: build a packet from a seeded escalated case + a response, and
    # assert the human-facing fields are present and carry no obvious secret.
    import json
    import re
    import sys

    try:  # robust Thai/→ output on a cp1252 Windows console
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    from app.schemas.chat import SourceCitation
    from app.services import case_store as cs
    from app.services.state_machine import RecoveryState

    passed = failed = 0

    def check(name: str, condition: bool, detail: str = "") -> None:
        global passed, failed
        passed += condition
        failed += not condition
        print(f"[{'PASS' if condition else 'FAIL'}] {name}" + (f" :: {detail}" if detail else ""))

    print("=" * 64)
    print("HANDOFF — packet from case.summary() + response.sources")
    print("=" * 64)

    # Fresh isolated store with one escalated case.
    cs._store = cs.InMemoryCaseStore()
    store = cs.get_case_store()
    case = store.get_or_create("sess_h", channel="voice")
    case.intent = "device_change"
    case.record_context("channel", "app")
    case.recommended_sop = "recovery_device_change_sop.txt"
    case.current_state = RecoveryState.ESCALATE
    case.escalation_status = "escalated"
    case.escalation_reason = "sop_did_not_resolve"
    case.turn_count = 4
    store.save(case)

    resp = RecoveryResponse(
        request_id="req_test_1",
        case_id=case.case_id,
        session_id="sess_h",
        message="ขอโอนเรื่องให้เจ้าหน้าที่ดูแลต่อนะครับ",
        current_state="escalate",
        intent="device_change",
        sources=[SourceCitation(
            source_file="recovery_device_change_sop.txt", chunk_id=0,
            category="recovery", score=0.9, rerank_score=2.7,
        )],
        should_escalate=True,
        escalation_status="escalated",
        processing_time_ms=12.3,
    )

    pkt = build_handoff_packet("sess_h", resp)
    check("reason from case", pkt["reason"] == "sop_did_not_resolve", str(pkt["reason"]))
    check("recommended_sop present", pkt["recommended_sop"] == "recovery_device_change_sop.txt")
    check("sop citation surfaced", pkt["sop_citations"][0]["source_file"] == "recovery_device_change_sop.txt")
    check("case_id matches", pkt["case_id"] == case.case_id)
    check("correlation ids present", isinstance(pkt["correlation_ids"], list))
    check("intent present", pkt["intent"] == "device_change")
    check("context is redacted dict", pkt["collected_context"].get("channel") == "app")

    # Deterministic enrichment (device_change + sop_did_not_resolve)
    check("reason_text human-readable",
          pkt["reason_text"] == "Customer followed the device-change SOP but still cannot access the app",
          str(pkt["reason_text"]))
    check("summary_text Thai narrative",
          pkt["summary_text"] == "ลูกค้าเปลี่ยนมือถือเครื่องใหม่แล้วเข้าแอปไม่ได้ ใช้งานผ่านแอป "
                                 "ทำตามขั้นตอน self-service แล้วแต่ยังเข้าไม่ได้",
          str(pkt["summary_text"]))
    check("risk_level = Medium-High", pkt["risk_level"] == "Medium-High", str(pkt["risk_level"]))
    check("suggested_next_action device-binding",
          "device binding" in pkt["suggested_next_action"] and "secure verification" in pkt["suggested_next_action"],
          str(pkt["suggested_next_action"]))
    check("safety_note constant",
          pkt["safety_note"] == "ห้ามขอ OTP, PIN, password หรือข้อมูลลับผ่านเสียงหรือแชท",
          str(pkt["safety_note"]))
    # Unmapped combo → sensible defaults (no crash)
    check("risk default is Medium for unmapped",
          _risk_level("otp_issue", "max_turns_exceeded") == "Medium")
    check("next-action default for unmapped",
          _suggested_next_action("otp_issue", "max_turns_exceeded") == _NEXT_ACTION_DEFAULT)

    blob = json.dumps(pkt, ensure_ascii=False, default=str)
    check("no 10-digit phone in packet", not re.search(r"\d{10}", blob))
    check("no 16-digit card in packet", not re.search(r"\d{16}", blob))

    # Missing case → graceful fallback to response-only fields.
    pkt2 = build_handoff_packet("sess_unknown", resp)
    check("missing case → SOP falls back to response citation",
          pkt2["recommended_sop"] == "recovery_device_change_sop.txt")
    check("missing case → reason None (not crash)", pkt2["reason"] is None)

    print("\n" + "-" * 64)
    total = passed + failed
    print(f"SUMMARY: {passed}/{total} passed, {failed} failed")
    print("-" * 64)
    raise SystemExit(0 if failed == 0 else 1)
