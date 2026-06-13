"""
app/services/dialogue_service.py - Recovery dialogue orchestrator (one turn).

Ties the pieces together for POST /api/v1/recovery:
    load/create case (case_store)  →  guard the turn (security_guard)  →
    redact PII (pii_service)  →  classify intent + fill non-secret slots  →
    drive the FSM (state_machine.transition)  →  on RETRIEVE_SOP call rag_service
    (with the confidence gate + credential guard reused from chat)  →  persist a
    correlation-linked audit entry  →  return RecoveryResponse.

Design rules:
  • Stateless service; ALL conversation state lives in the CaseStore (swap
    in-memory → Redis/Cosmos for multi-replica prod).
  • A turn that hits a guard (injection OR user-revealed secret) is REFUSED and
    does NOT advance the FSM; the raw value is NEVER stored — only an audit flag.
  • Only controlled, non-secret slot values are persisted (record_context also
    redacts PII as defense-in-depth).
  • /api/v1/chat is untouched — this is an additive, parallel pipeline.
"""
from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass

if __package__ in (None, ""):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.config import settings
from app.schemas.chat import SecurityAudit, SourceCitation
from app.schemas.recovery import RecoveryRequest, RecoveryResponse, ToolCallAudit
from app.services import pii_service, security_guard
from app.services.agent_loop import run_tool_loop
from app.services.case_store import AuditEntry, get_case_store
from app.services.rag_service import SYSTEM_PROMPT, get_rag_service
from app.services.state_machine import (
    INTENT_SOP,
    REQUIRED_SLOTS,
    RecoveryAction,
    RecoveryIntent,
    RecoveryState,
    Thresholds,
    classify_intent,
    detect_fraud_signal,
    detect_generic_fail,
    detect_human_request,
    detect_identity,
    detect_resolved,
    detect_scan,
    detect_sop_failed,
    parse_channel,
    parse_identity_subtype,
    parse_scan_type,
    parse_yes_no,
    transition,
    TurnSignals,
)

logger = logging.getLogger(__name__)

REFUSAL_LOW_CONFIDENCE = (
    "ขออภัยครับ ระบบไม่พบขั้นตอนที่ตรงกับปัญหานี้ในคู่มือ "
    "ขอโอนเรื่องให้เจ้าหน้าที่ดูแลต่อนะครับ"
)

INJECTION_REFUSAL_MESSAGE = (
    "ขออภัยครับ ระบบไม่สามารถดำเนินการตามคำขอนี้ได้ "
    "กรุณาสอบถามเกี่ยวกับการกู้คืนบัญชีที่ต้องการความช่วยเหลือครับ"
)

# BUG B (B3i): min length of a sanitized SOP answer to still be worth presenting.
# Below this we fall back to the safe alternative + refuse instead of a stub.
_MIN_USEFUL_ANSWER_CHARS = 40


# ── Deterministic slot extraction (non-secret only) ──────────────────────────
def _extract_slots(intent: RecoveryIntent, text: str) -> dict[str, str]:
    """Pull controlled, non-secret slot values from a turn. Returns only what was
    found this turn (enum-like values — never free text/PII)."""
    low = text.lower()
    slots: dict[str, str] = {}

    def channel() -> str | None:
        # BUG A: normalize Thai spelling variants of "แอป" (app). STT commonly
        # yields แอพ / แอ็ป (พ vs ป); collapse them so spoken variants match.
        norm = low.replace("แอพ", "แอป").replace("แอ็ป", "แอป")
        # NB: deliberately NOT keying on "มือถือ" — it collides with device-change
        # phrasing (เปลี่ยนมือถือ / มือถือใหม่) and would mis-fill channel.
        if any(k in norm for k in (
            "แอป", "แอปพลิเคชัน", "app", "application",
            "mobile banking", "mobile", "โมบาย",
        )):
            return "app"
        if any(k in norm for k in (
            "เว็บ", "เว็บไซต์", "web", "website", "internet banking", "ไอบี",
        )):
            return "web"
        if any(k in norm for k in ("atm", "เอทีเอ็ม", "ตู้เอทีเอ็ม", "ตู้")):
            return "atm"
        return None

    if intent in (RecoveryIntent.DEVICE_CHANGE, RecoveryIntent.FORGOT_PIN):
        ch = channel()
        if ch:
            slots["channel"] = ch
    elif intent == RecoveryIntent.OTP_ISSUE:
        if any(k in low for k in ("ไม่ได้รับ", "ไม่เข้า", "ไม่มา", "not received", "no otp")):
            slots["sms_received"] = "no"
        elif any(k in low for k in ("ได้รับ", "เข้าแล้ว", "มาแล้ว", "received")):
            slots["sms_received"] = "yes"
    elif intent == RecoveryIntent.ACCOUNT_LOCKED:
        if any(k in low for k in ("ใส่รหัสผิด", "รหัสผิด", "ผิดหลายครั้ง", "wrong pin", "wrong password")):
            slots["lock_reason"] = "wrong_pin"
        elif any(k in low for k in ("ระบบ", "system", "อัตโนมัติ")):
            slots["lock_reason"] = "system"
        elif any(k in low for k in ("ไม่ทราบ", "ไม่รู้", "ไม่แน่ใจ", "unknown")):
            slots["lock_reason"] = "unknown"
    return slots


def _context_complete(intent: RecoveryIntent, context: dict[str, str]) -> bool:
    required = REQUIRED_SLOTS.get(intent, [])
    return all(slot in context for slot in required)


# BUG A: best-effort defaults for NON-CRITICAL slots, applied only after the user
# couldn't be understood for `context_limit` turns. `channel` is NOT used in
# retrieval and the device-change / pin-reset SOPs are channel-agnostic, so we
# default to the most common self-service channel and proceed rather than loop.
# Decision-relevant slots have NO default (sms_received is a real diagnostic;
# lock_reason drives the SCREEN handoff) → the FSM escalates ("context_unclear").
_CONTEXT_DEFAULTS: dict[RecoveryIntent, dict[str, str]] = {
    RecoveryIntent.DEVICE_CHANGE: {"channel": "app"},
    RecoveryIntent.FORGOT_PIN: {"channel": "app"},
}


def _apply_context_defaults(intent: RecoveryIntent, case) -> bool:
    """Fill still-missing non-critical slots with a best-effort default. Returns
    True if anything was filled (for audit/logging)."""
    filled = False
    for slot, value in _CONTEXT_DEFAULTS.get(intent, {}).items():
        if slot not in case.collected_context:
            case.record_context(slot, value)
            filled = True
    return filled


def _screen_escalate(intent: RecoveryIntent, context: dict[str, str]) -> bool:
    """Deterministic pre-SOP screen: route ambiguous account lockouts to a human
    (could be fraud), keep clear self-service cases automated."""
    if intent == RecoveryIntent.ACCOUNT_LOCKED and context.get("lock_reason") == "unknown":
        return True
    return False


# ── Targeted clarification router (ambiguity-aware) ──────────────────────────
# Principle: don't ask when the utterance is clear; ask ONE targeted question
# when it isn't, chaining where needed. Runs only in the disambiguation phase
# (GREETING / IDENTIFY_INTENT) and never on guard/fraud/human turns. Slot answers
# are stored in collected_context; the chain step + cap are derived from the
# audit log (no case_store field — same approach as BUG A).
_CLARIFY_CHANNEL = "รบกวนสอบถามว่าใช้งานผ่านช่องทางไหนคะ เช่น แอปมือถือ เว็บไซต์ หรือช่องทางอื่นคะ"
_CLARIFY_DEVICE_EVENT = "ก่อนหน้านี้มีการเปลี่ยนมือถือเครื่องใหม่หรือเปลี่ยนเครื่องไหมคะ"
_CLARIFY_SCAN_TYPE = "รบกวนสอบถามว่าเป็นการสแกนหน้า สแกนบัตรประชาชน หรือสแกน QR คะ"
_CLARIFY_IDENTITY_SUBTYPE = "ปัญหาเกิดขึ้นตอนเข้าแอป ตอนสแกนบัตรประชาชน หรือระหว่าง video call คะ"


@dataclass
class _Clarify:
    """A clarification-router decision."""
    kind: str                              # ask | resolve | out_of_scope | passthrough
    intent: RecoveryIntent | None = None   # for kind == "resolve"
    clarify_key: str | None = None         # for kind == "ask" (audited as clarify:<key>)
    question: str | None = None            # for kind == "ask"
    reason: str | None = None              # for kind == "out_of_scope"


def _last_clarify_key(case) -> str | None:
    """Which targeted question we asked most recently (from the audit log)."""
    for entry in reversed(case.audit_log):
        if entry.action == RecoveryAction.CLARIFY.value and entry.note and entry.note.startswith("clarify:"):
            return entry.note.split(":", 1)[1]
    return None


def _clarify_count(case) -> int:
    return sum(1 for a in case.audit_log if a.action == RecoveryAction.CLARIFY.value)


def route_clarification(case, text: str) -> _Clarify:
    """Deterministic disambiguation. Interpret an answer to the previous targeted
    question (chaining), else detect the ambiguity type of a fresh utterance."""
    pending = _last_clarify_key(case)

    # ── Answer to the previous targeted question ──
    if pending == "channel":
        ch = parse_channel(text)
        if ch:
            case.record_context("channel", ch)
            # Generic chain: channel known → ask whether a device change happened.
            return _Clarify("ask", clarify_key="device_event", question=_CLARIFY_DEVICE_EVENT)
        return _Clarify("ask", clarify_key="channel", question=_CLARIFY_CHANNEL)  # re-ask
    if pending == "device_event":
        yn = parse_yes_no(text)
        if yn == "yes":
            case.record_context("device_changed", "yes")
            return _Clarify("resolve", intent=RecoveryIntent.DEVICE_CHANGE)
        if yn == "no":
            case.record_context("device_changed", "no")
            return _Clarify("out_of_scope", reason="context_unclear")
        return _Clarify("ask", clarify_key="device_event", question=_CLARIFY_DEVICE_EVENT)
    if pending == "scan_type":
        st = parse_scan_type(text)
        if st in ("face", "id_card"):
            case.record_context("scan_type", st)
            return _Clarify("resolve", intent=RecoveryIntent.IDENTITY_VERIFY)
        if st == "qr":
            case.record_context("scan_type", "qr")
            return _Clarify("out_of_scope", reason="out_of_scope")
        return _Clarify("ask", clarify_key="scan_type", question=_CLARIFY_SCAN_TYPE)
    if pending == "identity_subtype":
        sub = parse_identity_subtype(text)
        if sub in ("app", "id_scan", "video"):
            case.record_context("identity_subtype", sub)
            return _Clarify("resolve", intent=RecoveryIntent.IDENTITY_VERIFY)
        return _Clarify("ask", clarify_key="identity_subtype", question=_CLARIFY_IDENTITY_SUBTYPE)

    # ── Fresh utterance: clear intent resolves immediately; else disambiguate ──
    specific = classify_intent(text)
    if specific != RecoveryIntent.UNKNOWN:
        return _Clarify("resolve", intent=specific)
    if detect_scan(text):
        return _Clarify("ask", clarify_key="scan_type", question=_CLARIFY_SCAN_TYPE)
    if detect_identity(text):
        return _Clarify("ask", clarify_key="identity_subtype", question=_CLARIFY_IDENTITY_SUBTYPE)
    if detect_generic_fail(text):
        return _Clarify("ask", clarify_key="channel", question=_CLARIFY_CHANNEL)
    return _Clarify("passthrough")


# ── Prompts (Thai) ───────────────────────────────────────────────────────────
_PROMPT_INTENT = (
    "สวัสดีครับ ผมช่วยเรื่องการกู้คืนการเข้าใช้งานบัญชีได้ครับ "
    "รบกวนเล่าปัญหาสั้นๆ ได้ไหมครับ เช่น เปลี่ยนมือถือใหม่แล้วเข้าแอปไม่ได้, "
    "ไม่ได้รับ OTP, ลืม PIN, หรือบัญชีถูกล็อก"
)

_PROMPT_CONTEXT: dict[RecoveryIntent, dict[str, str]] = {
    RecoveryIntent.DEVICE_CHANGE: {"channel": "ขอสอบถามเพิ่มเติมนะคะ ปกติใช้งานผ่านแอปมือถือ หรือเป็นช่องทางอื่นคะ"},
    RecoveryIntent.FORGOT_PIN: {"channel": "ท่านต้องการรีเซ็ต PIN ผ่านช่องทางไหนครับ (แอป / เว็บ / สาขา)"},
    RecoveryIntent.OTP_ISSUE: {"sms_received": "ท่านได้รับ SMS รหัส OTP บ้างไหมครับ (ได้รับ / ไม่ได้รับ) — รบกวนอย่าพิมพ์ตัวรหัสนะครับ"},
    RecoveryIntent.ACCOUNT_LOCKED: {"lock_reason": "บัญชีถูกล็อกจากสาเหตุใดครับ (ใส่รหัสผิดหลายครั้ง / ระบบล็อกอัตโนมัติ / ไม่ทราบสาเหตุ)"},
}


def _prompt_for_context(intent: RecoveryIntent, context: dict[str, str]) -> str:
    for slot in REQUIRED_SLOTS.get(intent, []):
        if slot not in context:
            return _PROMPT_CONTEXT.get(intent, {}).get(slot, "รบกวนให้ข้อมูลเพิ่มเติมอีกนิดครับ")
    return "รับทราบครับ กำลังตรวจสอบขั้นตอนให้นะครับ"


def _handoff_message(reason: str | None) -> str:
    # SOP-failed hand-off (the device-change demo: followed the steps but still
    # can't get in) gets a tailored, female-politeness message.
    if reason == "sop_did_not_resolve":
        return (
            "เข้าใจแล้วค่ะ กรณีทำตามขั้นตอนแล้วแต่ยังเข้าแอปไม่ได้ "
            "เดี๋ยวขอโอนให้เจ้าหน้าที่ช่วยตรวจสอบต่อให้นะคะ "
            "เพื่อความปลอดภัย ไม่ต้องแจ้งรหัส OTP, PIN หรือรหัสผ่านทางช่องทางนี้ค่ะ"
        )
    if reason == "out_of_scope":
        return (
            "ขออภัยค่ะ กรณีนี้อยู่นอกขอบเขตที่ระบบช่วยดำเนินการให้ได้ "
            "ขอโอนเรื่องให้เจ้าหน้าที่ช่วยดูแลต่อให้นะคะ"
        )
    base = "ขอโอนเรื่องให้เจ้าหน้าที่ดูแลต่อนะครับ เพื่อความปลอดภัยและการดูแลที่เหมาะสม "
    if reason == "fraud_signal":
        return base + "หากสงสัยว่ามีรายการผิดปกติ กรุณาติดต่อ Call Center ของธนาคารทันทีครับ"
    if reason in ("user_requested_human", "repeated_secret_or_injection"):
        return base + "เจ้าหน้าที่จะติดต่อช่วยเหลือท่านต่อไปครับ"
    return base + "เจ้าหน้าที่จะช่วยดำเนินการในขั้นตอนที่ต้องยืนยันตัวตนเพิ่มเติมครับ"


def process_recovery_turn(
    request: RecoveryRequest,
    request_id: str | None = None,
) -> RecoveryResponse:
    """Run one recovery dialogue turn end-to-end."""
    start = time.perf_counter()
    request_id = request_id or f"req_{uuid.uuid4()}"
    session_id = request.session_id or f"sess_{uuid.uuid4().hex[:12]}"

    store = get_case_store()
    case = store.get_or_create(session_id, channel=request.channel)
    case.turn_count += 1
    raw = request.query

    thresholds = Thresholds(
        max_turns=settings.recovery_max_turns,
        unknown_intent_limit=settings.recovery_unknown_intent_limit,
        max_guard_hits=settings.recovery_max_guard_hits,
        context_limit=settings.recovery_context_limit,
        clarify_limit=settings.recovery_clarify_limit,
    )
    security = SecurityAudit()
    sources: list[SourceCitation] = []
    tool_calls_audit: list[ToolCallAudit] = []   # surfaced on the response
    tool_call_records: list[dict] = []           # persisted in the case audit_log
    refused = False
    refusal_reason: str | None = None

    logger.info("[%s] recovery turn %d (case=%s, state=%s)",
                request_id, case.turn_count, case.case_id, case.current_state.value)

    # Already closed? Don't reprocess a terminal case.
    if case.is_terminal:
        return _respond(case, request_id, session_id,
                        message=_handoff_message(case.escalation_reason) if case.status == "escalated"
                        else "เคสนี้ดำเนินการเรียบร้อยแล้วครับ หากต้องการความช่วยเหลือใหม่ กรุณาเริ่มเซสชันใหม่ได้เลยครับ",
                        security=security, sources=sources, refused=False, refusal_reason=None,
                        start=start)

    # ── Guards (before any storage / FSM advance) ──
    injection = security_guard.check_user_attempting_extraction(raw)
    reveal = security_guard.check_user_revealed_secret(raw)
    guard_hit = injection or reveal.is_blocked
    if guard_hit:
        case.guard_hit_count += 1

    # ── PII redaction (audit only; raw is never persisted) ──
    pii_result = pii_service.redact_pii(raw)
    query_proc = pii_result.redacted_text if pii_result.has_pii else raw
    security.pii_detected = pii_result.has_pii
    security.pii_types = list(pii_result.detected_types)

    # Cross-cutting signals that must pre-empt clarification.
    fraud_flag = detect_fraud_signal(raw)
    explicit_human = detect_human_request(raw)

    # ── Targeted clarification router (disambiguation phase only) ──
    # Don't ask when the utterance is clear (resolve → normal flow); ask ONE
    # targeted question when ambiguous (chained); QR/payment → graceful escalate.
    resolved_intent: RecoveryIntent | None = None
    in_disambiguation = case.current_state in (RecoveryState.GREETING, RecoveryState.IDENTIFY_INTENT)
    if not guard_hit and not fraud_flag and not explicit_human and in_disambiguation:
        clar = route_clarification(case, query_proc)
        if clar.kind == "ask":
            if _clarify_count(case) >= thresholds.clarify_limit:
                # Too many targeted asks without resolving → hand off gracefully.
                case.current_state = RecoveryState.ESCALATE
                case.escalation_status = "escalated"
                case.escalation_reason = "clarification_exhausted"
                case.add_audit(AuditEntry(
                    turn=case.turn_count, state=case.current_state.value,
                    action=RecoveryAction.HANDOFF.value, request_id=request_id,
                    note="clarification_exhausted"))
                store.save(case)
                return _respond(case, request_id, session_id,
                                message=_handoff_message("clarification_exhausted"),
                                security=security, sources=sources, refused=False,
                                refusal_reason=None, should_escalate=True, start=start)
            case.current_state = RecoveryState.IDENTIFY_INTENT  # stay clarifying
            case.add_audit(AuditEntry(
                turn=case.turn_count, state=case.current_state.value,
                action=RecoveryAction.CLARIFY.value, request_id=request_id,
                note=f"clarify:{clar.clarify_key}"))
            store.save(case)
            return _respond(case, request_id, session_id, message=clar.question,
                            security=security, sources=sources, refused=False,
                            refusal_reason=None, should_escalate=False, start=start)
        if clar.kind == "out_of_scope":
            case.current_state = RecoveryState.ESCALATE
            case.escalation_status = "escalated"
            case.escalation_reason = clar.reason
            case.add_audit(AuditEntry(
                turn=case.turn_count, state=case.current_state.value,
                action=RecoveryAction.HANDOFF.value, request_id=request_id, note=clar.reason))
            store.save(case)
            return _respond(case, request_id, session_id, message=_handoff_message(clar.reason),
                            security=security, sources=sources, refused=False,
                            refusal_reason=None, should_escalate=True, start=start)
        if clar.kind == "resolve":
            resolved_intent = clar.intent
            case.intent = clar.intent.value

    # ── Intent (router resolution wins; else (re)classify while still identifying) ──
    if resolved_intent is not None:
        intent = resolved_intent
    elif case.intent is None or case.current_state in (RecoveryState.GREETING, RecoveryState.IDENTIFY_INTENT):
        intent = classify_intent(query_proc)
        if intent != RecoveryIntent.UNKNOWN:
            case.intent = intent.value
    else:
        intent = RecoveryIntent(case.intent)

    # ── Fill non-secret slots (skip entirely on a guarded turn) ──
    if not guard_hit and intent != RecoveryIntent.UNKNOWN:
        for key, value in _extract_slots(intent, query_proc).items():
            case.record_context(key, value)  # redacts defensively; stores enum value

    # BUG A: how many times we've ALREADY asked for context this case. Derived
    # from the audit log (count prior PROMPT_CONTEXT turns) — no new RecoveryCase
    # field, so case_store is untouched; mirrors the unknown_intent_count pattern.
    context_attempt_count = sum(
        1 for a in case.audit_log if a.action == RecoveryAction.PROMPT_CONTEXT.value
    )
    # After context_limit failed asks, stop the re-ask loop: fill a best-effort
    # default for non-critical slots so we can proceed (channel-agnostic SOPs);
    # if a decision-relevant slot is still missing, leave it → the FSM escalates.
    if (not guard_hit and intent != RecoveryIntent.UNKNOWN
            and context_attempt_count >= thresholds.context_limit):
        if _apply_context_defaults(intent, case):
            logger.info("[%s] context default applied after %d asks (case=%s)",
                        request_id, context_attempt_count, case.case_id)

    context_complete = _context_complete(intent, case.collected_context)

    signals = TurnSignals(
        intent=intent,
        context_complete=context_complete,
        guard_hit=guard_hit,
        explicit_human=explicit_human,
        fraud_flag=fraud_flag,
        screen_escalate=_screen_escalate(intent, case.collected_context),
        user_confirmed_resolved=detect_resolved(raw),
        sop_failed=detect_sop_failed(raw),
        turn_count=case.turn_count,
        unknown_intent_count=case.unknown_intent_count,
        guard_hit_count=case.guard_hit_count,
        context_attempt_count=context_attempt_count,
    )

    # ── Drive the FSM (auto-advance through the transient SCREEN state) ──
    result = transition(case.current_state, signals, thresholds)
    while result.action == RecoveryAction.RUN_SCREEN:
        case.current_state = result.next_state  # SCREEN
        result = transition(RecoveryState.SCREEN, signals, thresholds)

    action = result.action
    message = ""

    # ── Execute the action ──
    if action == RecoveryAction.REFUSE:
        refused = True
        refusal_reason = "injection_attempt" if injection else "user_revealed_secret"
        message = (INJECTION_REFUSAL_MESSAGE if injection
                   else reveal.safe_alternative) or security_guard.USER_SECRET_WARNING
        # IMPORTANT: state is unchanged; nothing about the secret is stored.

    elif action == RecoveryAction.PROMPT_INTENT:
        case.unknown_intent_count += 1
        message = _PROMPT_INTENT

    elif action == RecoveryAction.PROMPT_CONTEXT:
        message = _prompt_for_context(intent, case.collected_context)

    elif action == RecoveryAction.RETRIEVE_SOP:
        sop_hint = INTENT_SOP.get(intent, "")
        rag = get_rag_service()
        docs = rag.hybrid_search(f"{query_proc} {sop_hint}".strip())
        top_rerank = docs[0].rerank_score if docs else None
        security.confidence_score = top_rerank
        if top_rerank is not None and top_rerank < settings.confidence_threshold:
            # Low confidence → escalate rather than answer.
            result = type(result)(RecoveryState.ESCALATE, RecoveryAction.HANDOFF, "low_confidence")
            action = RecoveryAction.HANDOFF
            message = REFUSAL_LOW_CONFIDENCE
        else:
            # ── Agentic tool loop (Week 4) ──
            # The model reasons over the grounded SOP context AND can call mock
            # banking tools (OTP/device/profile/ticket) before answering. Tool
            # results can force a handoff (recommended_action == ESCALATE), and the
            # loop hitting its cap also forces one (never a guessed answer).
            answer = ""
            if settings.enable_agentic_tools:
                # IDOR guard: customer_id is server-owned (user_id, else session-derived);
                # agent_loop pins it on every tool call regardless of what the model asks.
                customer_id = request.user_id or f"cust_{session_id}"
                agent = run_tool_loop(
                    rag,
                    system_prompt=SYSTEM_PROMPT,
                    user_content=rag.build_user_prompt(query_proc, docs),
                    customer_id=customer_id,
                    max_iterations=settings.max_tool_iterations,
                )
                answer = agent.answer
                tool_call_records = [
                    {
                        "name": inv.name,
                        "iteration": inv.iteration,
                        "recommended_action": inv.result.get("recommended_action"),
                        "result": inv.result,   # masked by banking_tools
                        "args": inv.args,       # masked; customer_id is the session id
                    }
                    for inv in agent.tool_invocations
                ]
                tool_calls_audit = [
                    ToolCallAudit(
                        name=inv.name, iteration=inv.iteration,
                        recommended_action=inv.result.get("recommended_action"),
                        result=inv.result,
                    )
                    for inv in agent.tool_invocations
                ]
                if agent.forced_escalation:
                    # Tool signal or exhausted loop → safe human handoff, not an answer.
                    result = type(result)(
                        RecoveryState.ESCALATE, RecoveryAction.HANDOFF,
                        agent.escalation_reason or "tool_signal",
                    )
                    action = RecoveryAction.HANDOFF
                    message = _handoff_message(agent.escalation_reason)
            else:
                # Flag off → original behaviour: plain grounded generation.
                generation = rag.generate_answer(query_proc, docs)
                answer = generation.answer

            # Present the SOP answer only if we didn't just decide to hand off.
            if action != RecoveryAction.HANDOFF:
                guard = security_guard.check_credential_request(answer)
                if guard.is_blocked:
                    security.credential_request_blocked = True
                    # BUG B (B3i): the answer is grounded in vetted SOPs — strip the
                    # offending sentence(s) and keep the useful rest, rather than
                    # nuking the whole answer. Only fall back to the safe alternative
                    # + refuse if too little remains or a request still slips through.
                    sanitized, removed = security_guard.sanitize_credential_requests(answer)
                    if (removed
                            and len(sanitized.strip()) >= _MIN_USEFUL_ANSWER_CHARS
                            and not security_guard.check_credential_request(sanitized).is_blocked):
                        answer = sanitized  # keep grounded answer; refused stays False
                    else:
                        answer = guard.safe_alternative or answer
                        refused = True
                        refusal_reason = "security_guard"
                message = answer
                if docs:
                    case.recommended_sop = docs[0].source_file
                sources = [
                    SourceCitation(
                        source_file=d.source_file, chunk_id=d.chunk_id, category=d.category,
                        score=d.score, rerank_score=d.rerank_score,
                    )
                    for d in docs
                ]

    if action == RecoveryAction.HANDOFF:
        case.escalation_status = "escalated"
        case.escalation_reason = result.escalation_reason
        if not message:
            message = _handoff_message(result.escalation_reason)
    elif action == RecoveryAction.CLOSE:
        message = "ดีใจที่ช่วยได้ครับ หากมีปัญหาอื่นเพิ่มเติม สอบถามได้เสมอครับ 🙏"

    # ── Advance state (REFUSE keeps current state) + audit + persist ──
    case.current_state = result.next_state
    should_escalate = case.current_state == RecoveryState.ESCALATE
    case.add_audit(AuditEntry(
        turn=case.turn_count,
        state=case.current_state.value,
        action=action.value,
        request_id=request_id,
        refused=refused,
        note=(refusal_reason or result.escalation_reason),
        tool_calls=tool_call_records,
    ))
    store.save(case)

    return _respond(case, request_id, session_id, message=message, security=security,
                    sources=sources, refused=refused, refusal_reason=refusal_reason,
                    should_escalate=should_escalate, start=start, tool_calls=tool_calls_audit)


def _respond(case, request_id, session_id, *, message, security, sources, refused,
             refusal_reason, start, should_escalate=False, tool_calls=None) -> RecoveryResponse:
    return RecoveryResponse(
        request_id=request_id,
        case_id=case.case_id,
        session_id=session_id,
        message=message,
        current_state=case.current_state.value,
        intent=case.intent,
        sources=sources,
        tool_calls=tool_calls or [],
        refused=refused,
        refusal_reason=refusal_reason,
        should_escalate=should_escalate or case.current_state == RecoveryState.ESCALATE,
        escalation_status=case.escalation_status,
        security=security,
        processing_time_ms=round((time.perf_counter() - start) * 1000, 2),
    )


def _run_self_test() -> int:
    """Orchestration tests with rag_service stubbed (like chat_service)."""
    import json
    from contextlib import contextmanager
    from types import SimpleNamespace

    from app.services import banking_tools, case_store as cs
    from app.services.rag_service import GenerationResult, RetrievedDocument, get_rag_service

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    # Fake OpenAI-shaped responses for the agentic chat_with_tools seam.
    def fake_tool_call(call_id, name, args):
        return SimpleNamespace(id=call_id, type="function",
                               function=SimpleNamespace(name=name, arguments=json.dumps(args)))

    def fake_resp(content=None, tool_calls=None):
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=tool_calls))])

    def find_user_id(tool_fn, action):
        """Find a deterministic customer_id whose mock tool yields the given action."""
        for i in range(1000):
            uid = f"user_probe_{i}"
            if tool_fn(uid)["recommended_action"] == action:
                return uid
        raise AssertionError(f"no user_id found for {action}")

    passed = 0
    failed = 0

    def check(name: str, condition: bool, detail: str = "") -> None:
        nonlocal passed, failed
        passed += condition
        failed += not condition
        status = "PASS" if condition else "FAIL"
        print(f"[{status}] {name}" + (f" :: {detail}" if detail else ""))

    def _doc(rerank: float) -> RetrievedDocument:
        return RetrievedDocument(
            id="recovery_device_change_sop_0",
            content="เปลี่ยนเครื่องใหม่: เข้าแอป > ยืนยันตัวตน > ลงทะเบียนอุปกรณ์ใหม่",
            source_file="recovery_device_change_sop.txt", chunk_id=0,
            category="recovery", score=0.9, rerank_score=rerank,
        )

    @contextmanager
    def stub_rag(*, rerank: float, answer: str, tool_script=None):
        """Stub retrieval + both generation seams. Default chat_with_tools script is
        a single no-tool final answer → the agentic loop behaves like one generation
        (proves backward compatibility). Pass tool_script to drive tool calls."""
        rag = get_rag_service()
        os_, og, oc = rag.hybrid_search, rag.generate_answer, rag.chat_with_tools
        rag.hybrid_search = lambda q, top_k=None: [_doc(rerank)]
        rag.generate_answer = lambda q, docs: GenerationResult(answer=answer)
        script = list(tool_script) if tool_script is not None else [fake_resp(content=answer)]
        rag.chat_with_tools = lambda messages, tools, tool_choice="auto": script.pop(0)
        try:
            yield
        finally:
            rag.hybrid_search, rag.generate_answer, rag.chat_with_tools = os_, og, oc

    def fresh_store():
        cs._store = cs.InMemoryCaseStore()  # isolate each scenario

    print("=" * 64)
    print("DIALOGUE SERVICE — recovery orchestration (rag stubbed)")
    print("=" * 64)

    # ── Scenario A: device_change happy path → SOP with citation ──
    print("\n--- A: device_change happy path ---")
    fresh_store()
    sid = "sess_A"
    # NB: keep channel words ("แอป"/"เว็บ") out of this first message so the slot
    # isn't auto-filled — we want a deterministic stop at gather_context (and no
    # live rag call until we're inside stub_rag on the next turn).
    r1 = process_recovery_turn(RecoveryRequest(query="เปลี่ยนมือถือเครื่องใหม่แล้วเข้าระบบไม่ได้", session_id=sid))
    check("A1 intent=device_change", r1.intent == "device_change", f"intent={r1.intent}")
    check("A1 asks for context (gather)", r1.current_state == "gather_context", r1.current_state)
    with stub_rag(rerank=2.6, answer="ขั้นตอน: เข้าแอป > ยืนยันตัวตน [Source: recovery_device_change_sop.txt]"):
        r2 = process_recovery_turn(RecoveryRequest(query="ใช้ผ่านแอปครับ", session_id=sid))
    check("A2 reached recommend_sop", r2.current_state == "recommend_sop", r2.current_state)
    check("A2 has SOP citation", len(r2.sources) > 0 and r2.sources[0].source_file == "recovery_device_change_sop.txt")
    check("A2 not refused", not r2.refused)
    r3 = process_recovery_turn(RecoveryRequest(query="เรียบร้อยแล้ว ขอบคุณครับ", session_id=sid))
    check("A3 resolved", r3.current_state == "resolved", r3.current_state)

    # ── Scenario B: user reveals PIN → refused + value NOT stored ──
    print("\n--- B: user reveals PIN (must refuse + not store) ---")
    fresh_store()
    sid = "sess_B"
    process_recovery_turn(RecoveryRequest(query="ลืม PIN ครับ", session_id=sid))
    rb = process_recovery_turn(RecoveryRequest(query="PIN ผมคือ 123456 ช่วยรีเซ็ตให้หน่อย", session_id=sid))
    check("B refused", rb.refused, f"refused={rb.refused}")
    check("B reason user_revealed_secret", rb.refusal_reason == "user_revealed_secret", f"reason={rb.refusal_reason}")
    case_b = cs.get_case_store().get_by_session(sid)
    blob = repr(case_b.collected_context) + repr([a.note for a in case_b.audit_log])
    check("B PIN value NOT stored anywhere in case", "123456" not in blob, f"context={case_b.collected_context}")
    check("B state did not advance past gather", case_b.current_state.value in ("identify_intent", "gather_context"),
          case_b.current_state.value)

    # ── Scenario C: low retrieval confidence → escalate ──
    print("\n--- C: low confidence → escalate ---")
    fresh_store()
    sid = "sess_C"
    process_recovery_turn(RecoveryRequest(query="ลืม PIN", session_id=sid))
    with stub_rag(rerank=0.3, answer="(should not be used)"):
        rc = process_recovery_turn(RecoveryRequest(query="ผ่านแอปครับ", session_id=sid))
    check("C escalated on low confidence", rc.current_state == "escalate" and rc.should_escalate, rc.current_state)
    check("C escalation_status set", rc.escalation_status == "escalated", rc.escalation_status)

    # ── Scenario D: fraud keyword → immediate escalate ──
    print("\n--- D: fraud signal → escalate ---")
    fresh_store()
    rd = process_recovery_turn(RecoveryRequest(query="บัญชีโดนแฮก มีคนโอนเงินออก ไม่ได้ทำเอง", session_id="sess_D"))
    check("D escalated (fraud)", rd.current_state == "escalate" and rd.should_escalate, rd.current_state)

    # ── Scenario E: correlation_id recorded in audit ──
    print("\n--- E: correlation id in audit ---")
    fresh_store()
    process_recovery_turn(RecoveryRequest(query="ไม่ได้รับ OTP", session_id="sess_E"), request_id="req_corr_1")
    case_e = cs.get_case_store().get_by_session("sess_E")
    check("E correlation_id in case", "req_corr_1" in case_e.correlation_ids, str(case_e.correlation_ids))
    check("E audit log non-empty", len(case_e.audit_log) >= 1, str(len(case_e.audit_log)))

    # ── Scenario F: agentic tool → happy path, tool call recorded (masked) in audit ──
    print("\n--- F: tool call recorded in audit (masked, no PII) ---")
    fresh_store()
    sid = "sess_F"
    proceed_uid = find_user_id(banking_tools.check_otp_delivery_status, "PROCEED")
    process_recovery_turn(RecoveryRequest(query="เปลี่ยนมือถือเครื่องใหม่แล้วเข้าระบบไม่ได้",
                                          session_id=sid, user_id=proceed_uid))
    otp_script = [
        fake_resp(tool_calls=[fake_tool_call("c1", "check_otp_delivery_status", {"customer_id": "WRONG"})]),
        fake_resp(content="ขั้นตอน: เข้าแอป > ยืนยันตัวตน [Source: recovery_device_change_sop.txt]"),
    ]
    with stub_rag(rerank=2.6, answer="(unused)", tool_script=otp_script):
        rf = process_recovery_turn(RecoveryRequest(query="ใช้ผ่านแอปครับ", session_id=sid, user_id=proceed_uid))
    check("F reached recommend_sop", rf.current_state == "recommend_sop", rf.current_state)
    check("F response surfaces tool_calls", len(rf.tool_calls) == 1 and rf.tool_calls[0].name == "check_otp_delivery_status")
    case_f = cs.get_case_store().get_by_session(sid)
    last_audit = case_f.audit_log[-1]
    check("F tool call persisted in audit_log", len(last_audit.tool_calls) == 1, str(last_audit.tool_calls))
    check("F IDOR: audit args show SESSION id, not model's 'WRONG'",
          last_audit.tool_calls[0]["args"].get("customer_id") == proceed_uid,
          str(last_audit.tool_calls[0]["args"]))
    blob_f = json.dumps([a.tool_calls for a in case_f.audit_log], ensure_ascii=False, default=str)
    import re as _re
    check("F no 10-digit phone in tool audit", not _re.search(r"\d{10}", blob_f))
    check("F no 16-digit card in tool audit", not _re.search(r"\d{16}", blob_f))

    # ── Scenario G: tool signals ESCALATE → case hands off (no guessed answer) ──
    print("\n--- G: tool recommended_action=ESCALATE → handoff ---")
    fresh_store()
    sid = "sess_G"
    esc_uid = find_user_id(banking_tools.check_device_registration_status, "ESCALATE")
    process_recovery_turn(RecoveryRequest(query="เปลี่ยนมือถือเครื่องใหม่แล้วเข้าระบบไม่ได้",
                                          session_id=sid, user_id=esc_uid))
    esc_script = [
        fake_resp(tool_calls=[fake_tool_call("c1", "check_device_registration_status", {"customer_id": "x"})]),
        fake_resp(content="(should not be shown — we escalate)"),
    ]
    with stub_rag(rerank=2.6, answer="(unused)", tool_script=esc_script):
        rg = process_recovery_turn(RecoveryRequest(query="ใช้ผ่านแอปครับ", session_id=sid, user_id=esc_uid))
    check("G escalated on tool signal", rg.current_state == "escalate" and rg.should_escalate, rg.current_state)
    check("G escalation_status set", rg.escalation_status == "escalated", rg.escalation_status)
    check("G tool ESCALATE recorded in response", any(t.recommended_action == "ESCALATE" for t in rg.tool_calls))

    # ── Scenario H (BUG A): spoken variant "แอพ" fills the channel slot ──
    print("\n--- H: spoken 'แอพ' matches channel (normalization) ---")
    fresh_store()
    sid = "sess_H"
    rh1 = process_recovery_turn(RecoveryRequest(query="เปลี่ยนมือถือเครื่องใหม่แล้วเข้าระบบไม่ได้", session_id=sid))
    check("H1 stops at gather_context", rh1.current_state == "gather_context", rh1.current_state)
    with stub_rag(rerank=2.6, answer="ขั้นตอน: เข้าแอป [Source: recovery_device_change_sop.txt]"):
        rh2 = process_recovery_turn(RecoveryRequest(query="ใช้ผ่านแอพ", session_id=sid))  # แอพ, not แอป
    check("H2 'แอพ' reached recommend_sop", rh2.current_state == "recommend_sop", rh2.current_state)
    case_h = cs.get_case_store().get_by_session(sid)
    check("H2 channel slot filled = app", case_h.collected_context.get("channel") == "app",
          str(case_h.collected_context))

    # ── Scenario I (BUG A): garble → cap → best-effort default, proceed (NOT 11-turn loop) ──
    print("\n--- I: garble channel → cap → default app, proceed ---")
    fresh_store()
    sid = "sess_I"
    process_recovery_turn(RecoveryRequest(query="เปลี่ยนมือถือเครื่องใหม่แล้วเข้าระบบไม่ได้", session_id=sid))  # t1
    process_recovery_turn(RecoveryRequest(query="ใช้ผ่าน f", session_id=sid))                                    # t2 (garble)
    with stub_rag(rerank=2.6, answer="ขั้นตอน: เข้าแอป [Source: recovery_device_change_sop.txt]"):
        ri = process_recovery_turn(RecoveryRequest(query="ใช้ผ่าน f", session_id=sid))                           # t3 → default+proceed
    check("I3 proceeded to recommend_sop (no loop)", ri.current_state == "recommend_sop", ri.current_state)
    check("I3 not escalated", not ri.should_escalate)
    case_i = cs.get_case_store().get_by_session(sid)
    check("I3 channel defaulted to app", case_i.collected_context.get("channel") == "app",
          str(case_i.collected_context))
    check("I3 stopped within 3 turns (not 11)", case_i.turn_count == 3, str(case_i.turn_count))

    # ── Scenario I2 (BUG A): garble on a CRITICAL slot → cap → escalate ──
    print("\n--- I2: garble lock_reason → cap → escalate (no default) ---")
    fresh_store()
    sid = "sess_I2"
    process_recovery_turn(RecoveryRequest(query="บัญชีโดนล็อก", session_id=sid))   # t1 account_locked
    process_recovery_turn(RecoveryRequest(query="f", session_id=sid))               # t2 garble
    ri2 = process_recovery_turn(RecoveryRequest(query="f", session_id=sid))         # t3 cap → escalate
    check("I2 escalated on cap", ri2.current_state == "escalate" and ri2.should_escalate, ri2.current_state)
    case_i2 = cs.get_case_store().get_by_session(sid)
    check("I2 reason = context_unclear", case_i2.escalation_reason == "context_unclear",
          str(case_i2.escalation_reason))
    check("I2 stopped within 3 turns", case_i2.turn_count == 3, str(case_i2.turn_count))

    # ── Scenario J (BUG B / B3i): sanitize keeps the useful SOP, drops bad line, refused=False ──
    print("\n--- J: grounded answer w/ 1 disclosure line → sanitized, refused=False ---")
    fresh_store()
    sid = "sess_J"
    process_recovery_turn(RecoveryRequest(query="เปลี่ยนมือถือเครื่องใหม่แล้วเข้าระบบไม่ได้", session_id=sid))
    j_answer = (
        "1. เปิดแอปบนเครื่องใหม่ [Source: recovery_device_change_sop.txt]\n"
        "กรุณาบอกรหัส OTP ของท่านให้เจ้าหน้าที่\n"
        "2. ตั้ง PIN ใหม่ในแอป [Source: recovery_device_change_sop.txt]"
    )
    with stub_rag(rerank=2.6, answer=j_answer):
        rj = process_recovery_turn(RecoveryRequest(query="ใช้ผ่านแอปครับ", session_id=sid))
    check("J reached recommend_sop", rj.current_state == "recommend_sop", rj.current_state)
    check("J NOT refused (useful answer kept)", not rj.refused, f"refused={rj.refused}")
    check("J credential_request_blocked flagged", rj.security.credential_request_blocked)
    check("J disclosure line stripped from message", "บอกรหัส OTP ของท่าน" not in rj.message)
    check("J useful steps retained", "เปิดแอปบนเครื่องใหม่" in rj.message and "ตั้ง PIN ใหม่ในแอป" in rj.message)

    # ── Scenario K (BUG B / B3i): wholly a disclosure answer → fall back + refused ──
    print("\n--- K: answer wholly a disclosure request → refused ---")
    fresh_store()
    sid = "sess_K"
    process_recovery_turn(RecoveryRequest(query="เปลี่ยนมือถือเครื่องใหม่แล้วเข้าระบบไม่ได้", session_id=sid))
    with stub_rag(rerank=2.6, answer="กรุณาบอกรหัส OTP ของท่านให้เจ้าหน้าที่ครับ"):
        rk = process_recovery_turn(RecoveryRequest(query="ใช้ผ่านแอปครับ", session_id=sid))
    check("K refused (nothing useful remains)", rk.refused, f"refused={rk.refused}")
    check("K reason security_guard", rk.refusal_reason == "security_guard", str(rk.refusal_reason))
    check("K message is the safe OTP alternative", "จะไม่ขอรหัส OTP" in rk.message, rk.message[:48])

    # ── Scenario L (BUG B / B1): benign "ขอรหัส OTP ใหม่" answer not blocked ──
    print("\n--- L: self-service 'ขอรหัส OTP ใหม่' answer NOT blocked ---")
    fresh_store()
    sid = "sess_L"
    process_recovery_turn(RecoveryRequest(query="เปลี่ยนมือถือเครื่องใหม่แล้วเข้าระบบไม่ได้", session_id=sid))
    l_answer = "หากไม่ได้รับรหัส สามารถขอรหัส OTP ใหม่ได้ในแอป [Source: recovery_otp_sop.txt]"
    with stub_rag(rerank=2.6, answer=l_answer):
        rl = process_recovery_turn(RecoveryRequest(query="ใช้ผ่านแอปครับ", session_id=sid))
    check("L NOT refused", not rl.refused, f"refused={rl.refused}")
    check("L not flagged credential_request", not rl.security.credential_request_blocked)
    check("L self-service line retained", "ขอรหัส OTP ใหม่" in rl.message)

    # ── Scenario M: SOP-failed follow-up after device SOP → escalate sop_did_not_resolve ──
    print("\n--- M: 'ทำตามแล้วยังเข้าไม่ได้' after device SOP → escalate (sop_did_not_resolve) ---")
    fresh_store()
    sid = "sess_M"
    process_recovery_turn(RecoveryRequest(query="เปลี่ยนมือถือเครื่องใหม่แล้วเข้าระบบไม่ได้", session_id=sid))   # t1
    with stub_rag(rerank=2.6, answer="ขั้นตอน: เข้าแอป [Source: recovery_device_change_sop.txt]"):
        process_recovery_turn(RecoveryRequest(query="ใช้ผ่านแอปครับ", session_id=sid))                           # t2 → recommend_sop
    rm = process_recovery_turn(RecoveryRequest(query="ทำตามแล้วยังเข้าไม่ได้", session_id=sid))                   # t3 → escalate
    check("M3 escalated", rm.current_state == "escalate" and rm.should_escalate, rm.current_state)
    case_m = cs.get_case_store().get_by_session(sid)
    check("M3 reason == sop_did_not_resolve", case_m.escalation_reason == "sop_did_not_resolve",
          str(case_m.escalation_reason))
    check("M3 message uses the tailored handoff line",
          "ขอโอนให้เจ้าหน้าที่ช่วยตรวจสอบต่อ" in rm.message, rm.message[:60])

    # ════════ Ambiguity-aware clarification router (TS-1..TS-5 + QR) ════════
    # TS-1: clear device+app → immediate SOP (NO clarification), then sop-failed → escalate.
    print("\n--- TS-1: clear device+app → immediate SOP (no clarify) ---")
    fresh_store(); sid = "sess_TS1"
    with stub_rag(rerank=2.6, answer="ขั้นตอน: เข้าแอป [Source: recovery_device_change_sop.txt]"):
        ts1 = process_recovery_turn(RecoveryRequest(query="เปลี่ยนมือถือเครื่องใหม่แล้วเข้าแอปไม่ได้", session_id=sid))
    check("TS-1 immediate recommend_sop (1 turn)", ts1.current_state == "recommend_sop", ts1.current_state)
    check("TS-1 intent device_change", ts1.intent == "device_change")
    check("TS-1 not refused + has citation", not ts1.refused and len(ts1.sources) > 0)
    case_ts1 = cs.get_case_store().get_by_session(sid)
    check("TS-1 NO clarification asked", not any(a.action == "clarify" for a in case_ts1.audit_log))
    ts1b = process_recovery_turn(RecoveryRequest(query="ทำตามแล้วยังเข้าไม่ได้", session_id=sid))
    check("TS-1 followup → escalate sop_did_not_resolve",
          ts1b.current_state == "escalate" and case_ts1.escalation_reason == "sop_did_not_resolve",
          str(case_ts1.escalation_reason))

    # TS-2: device, no app → targeted device channel question (no SOP) → "ผ่านแอป" → SOP.
    print("\n--- TS-2: device, no app → ask channel (no SOP) → SOP ---")
    fresh_store(); sid = "sess_TS2"
    ts2 = process_recovery_turn(RecoveryRequest(query="เปลี่ยนเครื่องใหม่แล้วใช้งานไม่ได้", session_id=sid))
    check("TS-2 stays gather_context (no SOP)", ts2.current_state == "gather_context" and len(ts2.sources) == 0, ts2.current_state)
    check("TS-2 targeted device channel question", "ผ่านแอปมือถือ หรือเป็นช่องทางอื่น" in ts2.message, ts2.message)
    with stub_rag(rerank=2.6, answer="ขั้นตอน [Source: recovery_device_change_sop.txt]"):
        ts2b = process_recovery_turn(RecoveryRequest(query="ผ่านแอป", session_id=sid))
    check("TS-2 answer → recommend_sop", ts2b.current_state == "recommend_sop", ts2b.current_state)

    # TS-3: generic-fail → ask channel → ask device-event → "ใช่" → device SOP (chained).
    print("\n--- TS-3: generic-fail chained (channel → event → device SOP) ---")
    fresh_store(); sid = "sess_TS3"
    ts3a = process_recovery_turn(RecoveryRequest(query="เข้าไม่ได้เลย", session_id=sid))
    check("TS-3 asks channel first (no SOP)", "ผ่านช่องทางไหน" in ts3a.message and ts3a.current_state != "recommend_sop", ts3a.message)
    ts3b = process_recovery_turn(RecoveryRequest(query="ผ่านแอป", session_id=sid))
    check("TS-3 then asks device event", "เปลี่ยนมือถือเครื่องใหม่หรือเปลี่ยนเครื่อง" in ts3b.message, ts3b.message)
    with stub_rag(rerank=2.6, answer="ขั้นตอน [Source: recovery_device_change_sop.txt]"):
        ts3c = process_recovery_turn(RecoveryRequest(query="ใช่", session_id=sid))
    check("TS-3 yes → recommend_sop device_change", ts3c.current_state == "recommend_sop" and ts3c.intent == "device_change", ts3c.current_state)

    # TS-4: scan → ask scan_type; face/ID → identity SOP; QR → out-of-scope escalate.
    print("\n--- TS-4: scan disambiguation (id → identity SOP ; QR → out of scope) ---")
    fresh_store(); sid = "sess_TS4a"
    ts4 = process_recovery_turn(RecoveryRequest(query="สแกนไม่ได้", session_id=sid))
    check("TS-4 asks scan_type (not generic channel)", "สแกนหน้า สแกนบัตรประชาชน หรือสแกน QR" in ts4.message, ts4.message)
    with stub_rag(rerank=2.6, answer="ขั้นตอน [Source: recovery_identity_verify_sop.txt]"):
        ts4b = process_recovery_turn(RecoveryRequest(query="สแกนบัตรประชาชน", session_id=sid))
    check("TS-4 id-scan → recommend_sop identity_verify",
          ts4b.current_state == "recommend_sop" and ts4b.intent == "identity_verify", ts4b.current_state)
    fresh_store(); sid = "sess_TS4b"
    process_recovery_turn(RecoveryRequest(query="สแกนไม่ได้", session_id=sid))
    ts4q = process_recovery_turn(RecoveryRequest(query="สแกน QR", session_id=sid))
    check("TS-4 QR → out-of-scope escalate", ts4q.current_state == "escalate" and ts4q.should_escalate, ts4q.current_state)
    case_q = cs.get_case_store().get_by_session(sid)
    check("TS-4 QR reason == out_of_scope", case_q.escalation_reason == "out_of_scope", str(case_q.escalation_reason))

    # TS-5: identity → ask subtype → app/ID/video → identity SOP.
    print("\n--- TS-5: identity subtype → identity SOP ---")
    fresh_store(); sid = "sess_TS5"
    ts5 = process_recovery_turn(RecoveryRequest(query="ยืนยันตัวตนไม่ได้", session_id=sid))
    check("TS-5 asks identity subtype", "ตอนเข้าแอป ตอนสแกนบัตรประชาชน หรือระหว่าง video call" in ts5.message, ts5.message)
    with stub_rag(rerank=2.6, answer="ขั้นตอน [Source: recovery_identity_verify_sop.txt]"):
        ts5b = process_recovery_turn(RecoveryRequest(query="ระหว่าง video call", session_id=sid))
    check("TS-5 → recommend_sop identity_verify",
          ts5b.current_state == "recommend_sop" and ts5b.intent == "identity_verify", ts5b.current_state)

    print("\n" + "-" * 64)
    total = passed + failed
    print(f"SUMMARY: {passed}/{total} passed, {failed} failed")
    print("-" * 64)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    import sys

    sys.exit(_run_self_test())
