"""
app/services/case_store.py - Recovery case object, lifecycle & persistence.

A `RecoveryCase` is the per-session record of a recovery conversation: which
intent, what (non-secret) context we've gathered, which SOP we recommended,
escalation status, and a correlation-ID-linked audit trail. It is the unit of
compliance evidence (PDPA / BoT): an auditor can replay a case by its
correlation IDs without any secret ever being stored.

⚠️ COMPLIANCE — no PII / no credentials at rest:
  • `record_context()` runs every value through pii_service.redact_pii BEFORE
    storing, so a raw national-id/phone/email/account/card can never land in the
    case (defense-in-depth — dialogue_service also redacts upstream).
  • Secrets (PIN/OTP/password) are blocked a turn earlier by security_guard, so
    they never reach record_context at all (verified in dialogue_service tests).
    Only a boolean "secret_reveal_blocked" audit flag is kept — never the value.

Persistence is behind a `CaseStore` Protocol. The POC ships an in-memory store
(process-local). Production swaps in Redis/Cosmos with the SAME interface — the
service is otherwise stateless, so conversation state lives in the external
store (and on multi-replica AKS that shared store is REQUIRED — see note below).
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Protocol

# Allow running this file directly (python app/services/case_store.py).
if __package__ in (None, ""):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.services import pii_service
from app.services.state_machine import RecoveryState, TERMINAL_STATES


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _new_case_id() -> str:
    return f"case_{uuid.uuid4().hex[:12]}"


@dataclass
class AuditEntry:
    """One turn's audit footprint — correlation-linked, never any secret/PII."""

    turn: int
    state: str          # FSM state AFTER the turn
    action: str         # RecoveryAction taken
    request_id: str     # == X-Request-ID for that HTTP turn
    timestamp: datetime = field(default_factory=_now)
    refused: bool = False
    note: str | None = None
    # Agentic tool calls executed this turn (Week 4). Each is a masked dict
    # {name, iteration, recommended_action, result, args} — banking_tools results
    # are masked by construction, so this stays PII/secret-free and replayable.
    tool_calls: list[dict] = field(default_factory=list)


@dataclass
class RecoveryCase:
    """The per-session recovery record. Holds NO secret and NO raw PII."""

    case_id: str
    session_id: str
    channel: str = "chat"
    intent: str | None = None
    current_state: RecoveryState = RecoveryState.GREETING
    collected_context: dict[str, str] = field(default_factory=dict)
    recommended_sop: str | None = None
    escalation_status: str = "none"        # none | pending | escalated
    escalation_reason: str | None = None
    turn_count: int = 0
    unknown_intent_count: int = 0
    guard_hit_count: int = 0
    correlation_ids: list[str] = field(default_factory=list)
    audit_log: list[AuditEntry] = field(default_factory=list)
    created_at: datetime = field(default_factory=_now)
    updated_at: datetime = field(default_factory=_now)

    @property
    def status(self) -> str:
        """Derived lifecycle status from the FSM state."""
        if self.current_state == RecoveryState.RESOLVED:
            return "resolved"
        if self.current_state == RecoveryState.ESCALATE:
            return "escalated"
        return "open"

    @property
    def is_terminal(self) -> bool:
        return self.current_state in TERMINAL_STATES

    def record_context(self, key: str, value: str) -> bool:
        """Store a NON-secret context slot, redacting any PII first (defense-in-depth).

        Returns True if a clean value was stored as-is; False if the value
        contained PII (the redacted form is stored and an audit note added) —
        callers should only ever pass controlled, non-secret slot values.
        """
        result = pii_service.redact_pii(value)
        self.collected_context[key] = result.redacted_text
        if result.has_pii:
            self.add_audit_note(f"pii_redacted_in_context:{key}:{','.join(result.detected_types)}")
            return False
        return True

    def add_audit(self, entry: AuditEntry) -> None:
        # Drain any note stashed before the first audit entry existed.
        pending = getattr(self, "_pending_note", None)
        if pending:
            entry.note = f"{pending}; {entry.note}" if entry.note else pending
            self._pending_note = None
        self.audit_log.append(entry)
        if entry.request_id and entry.request_id not in self.correlation_ids:
            self.correlation_ids.append(entry.request_id)
        self.updated_at = _now()

    def add_audit_note(self, note: str) -> None:
        """Attach a free-form (non-secret) note to the most recent audit entry,
        or stash it for the next one if none exists yet."""
        if self.audit_log:
            existing = self.audit_log[-1].note
            self.audit_log[-1].note = f"{existing}; {note}" if existing else note
        else:
            self._pending_note = note  # picked up by the next add_audit caller

    def summary(self) -> dict:
        """Non-secret case summary — safe to hand to a human agent on escalation."""
        return {
            "case_id": self.case_id,
            "session_id": self.session_id,
            "intent": self.intent,
            "state": self.current_state.value,
            "status": self.status,
            "collected_context": dict(self.collected_context),
            "recommended_sop": self.recommended_sop,
            "escalation_status": self.escalation_status,
            "escalation_reason": self.escalation_reason,
            "turn_count": self.turn_count,
            "correlation_ids": list(self.correlation_ids),
        }


class CaseStore(Protocol):
    """Persistence interface. Swap InMemory → Redis/Cosmos without touching callers."""

    def get(self, case_id: str) -> RecoveryCase | None: ...
    def get_by_session(self, session_id: str) -> RecoveryCase | None: ...
    def save(self, case: RecoveryCase) -> None: ...
    def get_or_create(self, session_id: str, channel: str = "chat") -> RecoveryCase: ...


class InMemoryCaseStore:
    """Process-local POC store.

    ⚠️ NOT production-safe across replicas: on AKS with >1 pod, turns for one
    session may hit different pods, each with its own dict — so conversation
    state would be lost. Production uses a shared external store (Redis/Cosmos)
    with a TTL on idle sessions. This class deliberately mirrors that interface.
    """

    def __init__(self) -> None:
        self._by_id: dict[str, RecoveryCase] = {}
        self._session_index: dict[str, str] = {}  # session_id -> case_id

    def get(self, case_id: str) -> RecoveryCase | None:
        return self._by_id.get(case_id)

    def get_by_session(self, session_id: str) -> RecoveryCase | None:
        case_id = self._session_index.get(session_id)
        return self._by_id.get(case_id) if case_id else None

    def save(self, case: RecoveryCase) -> None:
        case.updated_at = _now()
        self._by_id[case.case_id] = case
        self._session_index[case.session_id] = case.case_id

    def get_or_create(self, session_id: str, channel: str = "chat") -> RecoveryCase:
        existing = self.get_by_session(session_id)
        if existing is not None:
            return existing
        case = RecoveryCase(case_id=_new_case_id(), session_id=session_id, channel=channel)
        self.save(case)
        return case


# Process-wide singleton (like get_rag_service). Swap the constructor here to
# move to Redis/Cosmos in production.
_store: CaseStore | None = None


def get_case_store() -> CaseStore:
    global _store
    if _store is None:
        _store = InMemoryCaseStore()
    return _store


def _run_self_test() -> int:
    passed = 0
    failed = 0

    def check(name: str, condition: bool, detail: str = "") -> None:
        nonlocal passed, failed
        passed += condition
        failed += not condition
        status = "PASS" if condition else "FAIL"
        print(f"[{status}] {name}" + (f" :: {detail}" if detail else ""))

    print("=" * 64)
    print("CASE STORE — lifecycle, session index, no-PII invariant")
    print("=" * 64)

    store = InMemoryCaseStore()

    # create + session index round-trip
    c = store.get_or_create("sess_1", channel="chat")
    check("get_or_create makes a case", c.case_id.startswith("case_"), c.case_id)
    check("get_or_create is idempotent per session", store.get_or_create("sess_1") is c)
    check("get_by_session returns it", store.get_by_session("sess_1") is c)
    check("get by id returns it", store.get(c.case_id) is c)
    check("new session is independent", store.get_by_session("sess_other") is None)

    # lifecycle status derives from FSM state
    check("fresh case status == open", c.status == "open", c.status)
    c.current_state = RecoveryState.ESCALATE
    check("ESCALATE → status escalated", c.status == "escalated" and c.is_terminal)
    c.current_state = RecoveryState.RESOLVED
    check("RESOLVED → status resolved", c.status == "resolved" and c.is_terminal)
    c.current_state = RecoveryState.GATHER_CONTEXT  # reset for next checks

    # clean slot stored as-is
    ok = c.record_context("channel", "app")
    check("clean slot stored as-is", ok and c.collected_context["channel"] == "app")

    # PII in a context value is redacted (never stored raw) — defense in depth
    raw_phone = "081-234-5678"
    stored_clean = c.record_context("note", f"โทรกลับเบอร์ {raw_phone}")
    check("record_context flags PII value", stored_clean is False)
    check(
        "raw phone NOT in stored context (redacted)",
        raw_phone not in c.collected_context["note"],
        f"stored={c.collected_context['note']}",
    )
    check(
        "no raw phone anywhere in collected_context",
        all(raw_phone not in v for v in c.collected_context.values()),
    )

    # audit + correlation
    c.add_audit(AuditEntry(turn=1, state="gather_context", action="prompt_context", request_id="req_aaa"))
    c.add_audit(AuditEntry(turn=2, state="screen", action="run_screen", request_id="req_bbb"))
    c.add_audit(AuditEntry(turn=3, state="screen", action="run_screen", request_id="req_aaa"))  # dup id
    check("audit_log has 3 entries", len(c.audit_log) == 3, str(len(c.audit_log)))
    check("correlation_ids deduped == 2", c.correlation_ids == ["req_aaa", "req_bbb"], str(c.correlation_ids))

    # summary carries no secret keys beyond the (already-redacted) context
    summ = c.summary()
    check("summary has case_id + correlation_ids", "case_id" in summ and "correlation_ids" in summ)
    check("summary context already redacted", all(raw_phone not in str(v) for v in summ["collected_context"].values()))

    # singleton
    check("get_case_store is singleton", get_case_store() is get_case_store())

    print("\n" + "-" * 64)
    total = passed + failed
    print(f"SUMMARY: {passed}/{total} passed, {failed} failed")
    print("-" * 64)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    import sys

    sys.exit(_run_self_test())
