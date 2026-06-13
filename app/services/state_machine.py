"""
app/services/state_machine.py - Recovery dialogue state machine (pure, deterministic).

A self-service Thai banking *identity-recovery* conversation modelled as a finite
state machine. Everything here is pure and side-effect-free (no Azure, no I/O) so
the whole flow is unit-testable — `transition()` maps (state, signals) → (next
state, action), and `classify_intent()` is a deterministic keyword classifier.

The dialogue_service layers retrieval (rag_service), guards (security_guard),
PII redaction (pii_service) and persistence (case_store) on top; this module
owns *only* the conversation logic.

States:
    GREETING        entry — greet, then read the first user turn
    IDENTIFY_INTENT could not classify yet — ask the user to clarify
    GATHER_CONTEXT  intent known — collect the (non-secret) slots its SOP needs
    SCREEN          auto step — decide human-handoff vs self-service before SOP
    RECOMMEND_SOP   present the grounded SOP steps; handle follow-up
    ESCALATE        terminal — hand off to a human agent
    RESOLVED        terminal — user confirmed the SOP resolved it

⚠️ Security: the FSM never collects or reasons about secrets (PIN/OTP/password).
The user-revealed-secret + injection checks live in security_guard and surface
here only as the boolean `guard_hit` signal (refuse the turn, do not advance).
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class RecoveryState(str, Enum):
    GREETING = "greeting"
    IDENTIFY_INTENT = "identify_intent"
    GATHER_CONTEXT = "gather_context"
    SCREEN = "screen"
    RECOMMEND_SOP = "recommend_sop"
    ESCALATE = "escalate"  # terminal
    RESOLVED = "resolved"  # terminal


TERMINAL_STATES = {RecoveryState.ESCALATE, RecoveryState.RESOLVED}


class RecoveryAction(str, Enum):
    """What the dialogue_service should DO after a transition."""

    PROMPT_INTENT = "prompt_intent"      # ask the user what's wrong
    PROMPT_CONTEXT = "prompt_context"    # ask for the next missing slot
    CLARIFY = "clarify"                  # ask ONE targeted disambiguation question
    RUN_SCREEN = "run_screen"            # auto: evaluate handoff vs self-service
    RETRIEVE_SOP = "retrieve_sop"        # call rag_service, present grounded SOP
    HANDOFF = "handoff"                  # escalate to a human
    CLOSE = "close"                      # case resolved
    REFUSE = "refuse"                    # guard hit — refuse turn, stay put


class RecoveryIntent(str, Enum):
    DEVICE_CHANGE = "device_change"
    OTP_ISSUE = "otp_issue"
    FORGOT_PIN = "forgot_pin"
    ACCOUNT_LOCKED = "account_locked"
    IDENTITY_VERIFY = "identity_verify"   # face/ID-card/video identity recovery
    UNKNOWN = "unknown"


# intent → the SOP document already ingested in banking-policy-index (category
# "recovery"). dialogue_service uses this to bias retrieval / cite the right SOP.
INTENT_SOP: dict[RecoveryIntent, str] = {
    RecoveryIntent.DEVICE_CHANGE: "recovery_device_change_sop.txt",
    RecoveryIntent.OTP_ISSUE: "recovery_otp_sop.txt",
    RecoveryIntent.FORGOT_PIN: "recovery_pin_reset_sop.txt",
    RecoveryIntent.ACCOUNT_LOCKED: "recovery_account_lockout_sop.txt",
    RecoveryIntent.IDENTITY_VERIFY: "recovery_identity_verify_sop.txt",
}

# Non-secret context slots each intent needs before we recommend its SOP. Values
# stored in the case are short enums / yes-no — NEVER free text with PII.
REQUIRED_SLOTS: dict[RecoveryIntent, list[str]] = {
    RecoveryIntent.DEVICE_CHANGE: ["channel"],       # app / web / atm
    RecoveryIntent.OTP_ISSUE: ["sms_received"],      # yes / no
    RecoveryIntent.FORGOT_PIN: ["channel"],
    RecoveryIntent.ACCOUNT_LOCKED: ["lock_reason"],  # wrong_pin / system / unknown
    # identity_verify: the sub-type is gathered during clarification, so no further
    # required slot before recommending its SOP.
    RecoveryIntent.IDENTITY_VERIFY: [],
}

# ── Deterministic keyword classifier (Thai + English) ─────────────────────────
# Priority order matters: a "locked because I entered wrong PIN" message should
# classify as ACCOUNT_LOCKED (lock dominates), so ACCOUNT_LOCKED is checked
# before FORGOT_PIN. DEVICE_CHANGE + OTP are distinctive and come first.
_INTENT_KEYWORDS: list[tuple[RecoveryIntent, list[str]]] = [
    (RecoveryIntent.DEVICE_CHANGE, [
        "เปลี่ยนเครื่อง", "เปลี่ยนมือถือ", "เครื่องใหม่", "มือถือใหม่", "ย้ายเครื่อง",
        "เปลี่ยนโทรศัพท์", "ซื้อเครื่องใหม่", "new phone", "new device", "changed phone",
        "device change",
    ]),
    (RecoveryIntent.OTP_ISSUE, [
        "otp", "รหัสยืนยัน", "รหัส otp", "ไม่ได้รับรหัส", "ไม่ได้รับ otp", "otp ไม่เข้า",
        "otp ไม่มา", "ขอรหัสใหม่", "sms ไม่เข้า",
    ]),
    (RecoveryIntent.ACCOUNT_LOCKED, [
        "บัญชีล็อก", "บัญชีโดนล็อก", "ถูกล็อก", "โดนล็อก", "ล็อกบัญชี", "ระงับบัญชี",
        "บัญชีถูกระงับ", "เข้าระบบไม่ได้", "ใส่รหัสผิดหลายครั้ง", "locked", "account locked",
        "lockout",
    ]),
    (RecoveryIntent.FORGOT_PIN, [
        "ลืม pin", "ลืมรหัส", "ลืมรหัสผ่าน", "ลืมพิน", "รีเซ็ต pin", "ตั้ง pin ใหม่",
        "เปลี่ยน pin", "forgot pin", "reset pin", "forgot password", "ลืม password",
    ]),
]

# Immediate human-handoff triggers (fraud / security incident).
_FRAUD_KEYWORDS = [
    "ถูกแฮก", "โดนแฮก", "มิจฉาชีพ", "โดนหลอก", "ถูกหลอก", "หลอกลวง", "ขโมยเงิน",
    "เงินหาย", "โอนเงินออก", "ไม่ได้ทำเอง", "ใครไม่รู้เข้าบัญชี", "fraud", "scam",
    "hacked", "unauthorized",
]

# Explicit "I want a human" requests.
_HUMAN_KEYWORDS = [
    "คุยกับเจ้าหน้าที่", "ขอคุยกับคน", "ติดต่อเจ้าหน้าที่", "ขอเจ้าหน้าที่", "พนักงาน",
    "คุยกับคนจริง", "talk to a human", "speak to an agent", "human agent",
]

# User confirms the SOP resolved their issue.
_RESOLVED_KEYWORDS = [
    "เรียบร้อย", "หายแล้ว", "ได้แล้ว", "สำเร็จ", "ใช้ได้แล้ว", "เข้าได้แล้ว", "ขอบคุณ",
    "solved", "resolved", "it works", "fixed",
]

# User says the SOP did not work.
_FAILED_KEYWORDS = [
    "ยังไม่ได้", "ยังเข้าไม่ได้", "ไม่ได้อยู่ดี", "ทำแล้วไม่ได้", "ยังไม่หาย", "ไม่สำเร็จ",
    "ลองแล้วไม่ได้", "still not", "didn't work", "does not work", "not working",
]


def _matches_any(text: str, keywords: list[str]) -> bool:
    low = text.lower()
    return any(kw.lower() in low for kw in keywords)


def classify_intent(text: str) -> RecoveryIntent:
    """Deterministic keyword classifier → a recovery intent (priority-ordered)."""
    for intent, keywords in _INTENT_KEYWORDS:
        if _matches_any(text, keywords):
            return intent
    return RecoveryIntent.UNKNOWN


def detect_fraud_signal(text: str) -> bool:
    return _matches_any(text, _FRAUD_KEYWORDS)


def detect_human_request(text: str) -> bool:
    return _matches_any(text, _HUMAN_KEYWORDS)


def detect_resolved(text: str) -> bool:
    return _matches_any(text, _RESOLVED_KEYWORDS)


def detect_sop_failed(text: str) -> bool:
    return _matches_any(text, _FAILED_KEYWORDS)


# ── Ambiguity-aware clarification: shared normalization + detectors/parsers ────
# (Used by the dialogue_service clarification router. Pure + deterministic.)

def normalize_thai(text: str) -> str:
    """Lowercase + collapse common Thai spelling variants (reuses BUG A: แอพ/แอ็ป→แอป)."""
    return text.lower().replace("แอพ", "แอป").replace("แอ็ป", "แอป")


# Generic "something doesn't work" with NO channel/feature signal → needs clarifying.
_GENERIC_FAIL_KW = ["เข้าไม่ได้", "ใช้งานไม่ได้", "ระบบไม่ขึ้น", "ทำรายการไม่ได้"]
_CHANNEL_APP_KW = ("แอป", "แอปพลิเคชัน", "app", "application", "mobile banking", "mobile", "โมบาย")
_CHANNEL_WEB_KW = ("เว็บ", "เว็บไซต์", "web", "website", "internet banking", "ไอบี")
_CHANNEL_ATM_KW = ("atm", "เอทีเอ็ม", "ตู้เอทีเอ็ม", "ตู้")


def detect_scan(text: str) -> bool:
    return "สแกน" in normalize_thai(text)


def detect_identity(text: str) -> bool:
    return "ยืนยันตัวตน" in normalize_thai(text)


def detect_generic_fail(text: str) -> bool:
    n = normalize_thai(text)
    return any(k in n for k in _GENERIC_FAIL_KW)


def parse_channel(text: str) -> str | None:
    """Map an utterance to a channel slot value (app/web/atm) or None."""
    n = normalize_thai(text)
    if any(k in n for k in _CHANNEL_APP_KW):
        return "app"
    if any(k in n for k in _CHANNEL_WEB_KW):
        return "web"
    if any(k in n for k in _CHANNEL_ATM_KW):
        return "atm"
    return None


def parse_yes_no(text: str) -> str | None:
    """Yes/No for a confirmation question (negation checked first)."""
    n = normalize_thai(text)
    if any(k in n for k in ("ไม่ใช่", "ไม่ได้เปลี่ยน", "เปล่า", "ไม่")):
        return "no"
    if any(k in n for k in ("ใช่", "ใช", "เปลี่ยน", "yes", "right")):
        return "yes"
    return None


def parse_scan_type(text: str) -> str | None:
    """Disambiguate a 'สแกน' problem: face / id_card (→ identity) or qr (→ out of scope)."""
    n = normalize_thai(text)
    if any(k in n for k in ("qr", "คิวอาร์", "จ่ายเงิน", "payment", "สแกนจ่าย", "พร้อมเพย์")):
        return "qr"
    if any(k in n for k in ("หน้า", "ใบหน้า", "face")):
        return "face"
    if any(k in n for k in ("บัตรประชาชน", "บัตร", "ปชช", "id card", "national id")):
        return "id_card"
    return None


def parse_identity_subtype(text: str) -> str | None:
    """Disambiguate 'ยืนยันตัวตนไม่ได้': app / id_scan / video."""
    n = normalize_thai(text)
    if any(k in n for k in ("video", "วิดีโอ", "วีดีโอ", "วิดิโอ", "วีดิโอ")):
        return "video"
    if any(k in n for k in ("บัตรประชาชน", "สแกนบัตร", "บัตร", "ปชช")):
        return "id_scan"
    if any(k in n for k in ("แอป", "app", "เข้าแอป")):
        return "app"
    return None


@dataclass(frozen=True)
class Thresholds:
    """Escalation limits. Kept here (not config) so the FSM stays self-contained
    and testable; dialogue_service builds these from app.config.settings."""

    max_turns: int = 12
    unknown_intent_limit: int = 2     # clarify attempts before handoff
    max_guard_hits: int = 2           # repeated secret/injection → handoff
    context_limit: int = 2            # slot re-ask attempts before default/escalate (BUG A)
    clarify_limit: int = 4            # targeted clarification turns before escalate


DEFAULT_THRESHOLDS = Thresholds()


@dataclass
class TurnSignals:
    """Everything the FSM needs to decide a transition, computed by the dialogue
    manager from the (PII-redacted) user turn + case counters. No raw secrets."""

    intent: RecoveryIntent = RecoveryIntent.UNKNOWN
    context_complete: bool = False
    guard_hit: bool = False               # user revealed secret / injection THIS turn
    explicit_human: bool = False
    fraud_flag: bool = False
    screen_escalate: bool = False         # SCREEN decided a human is required
    user_confirmed_resolved: bool = False
    sop_failed: bool = False
    turn_count: int = 1
    unknown_intent_count: int = 0
    guard_hit_count: int = 0
    context_attempt_count: int = 0        # times context was already re-asked (BUG A)


@dataclass
class TransitionResult:
    next_state: RecoveryState
    action: RecoveryAction
    escalation_reason: str | None = None


def _after_intent_known(signals: TurnSignals) -> TransitionResult:
    """Common branch once an intent is recognized: gather missing slots, else screen."""
    if signals.context_complete:
        return TransitionResult(RecoveryState.SCREEN, RecoveryAction.RUN_SCREEN)
    return TransitionResult(RecoveryState.GATHER_CONTEXT, RecoveryAction.PROMPT_CONTEXT)


def transition(
    state: RecoveryState,
    signals: TurnSignals,
    thresholds: Thresholds = DEFAULT_THRESHOLDS,
) -> TransitionResult:
    """Pure single-step transition. (state, signals) → (next_state, action).

    Cross-cutting rules (checked first, in every non-terminal state):
      • guard_hit            → REFUSE and STAY (or handoff if repeated)
      • explicit_human       → ESCALATE
      • fraud_flag           → ESCALATE
      • turn_count >= max    → ESCALATE
    """
    # Terminal states never transition further.
    if state in TERMINAL_STATES:
        action = RecoveryAction.CLOSE if state == RecoveryState.RESOLVED else RecoveryAction.HANDOFF
        return TransitionResult(state, action)

    # ── Cross-cutting guards ──
    if signals.guard_hit:
        if signals.guard_hit_count >= thresholds.max_guard_hits:
            return TransitionResult(
                RecoveryState.ESCALATE, RecoveryAction.HANDOFF, "repeated_secret_or_injection"
            )
        # Refuse this turn, do NOT advance the conversation state.
        return TransitionResult(state, RecoveryAction.REFUSE)

    if signals.explicit_human:
        return TransitionResult(RecoveryState.ESCALATE, RecoveryAction.HANDOFF, "user_requested_human")
    if signals.fraud_flag:
        return TransitionResult(RecoveryState.ESCALATE, RecoveryAction.HANDOFF, "fraud_signal")
    if signals.turn_count >= thresholds.max_turns:
        return TransitionResult(RecoveryState.ESCALATE, RecoveryAction.HANDOFF, "max_turns_exceeded")

    # ── Per-state logic ──
    if state == RecoveryState.GREETING:
        if signals.intent != RecoveryIntent.UNKNOWN:
            return _after_intent_known(signals)
        return TransitionResult(RecoveryState.IDENTIFY_INTENT, RecoveryAction.PROMPT_INTENT)

    if state == RecoveryState.IDENTIFY_INTENT:
        if signals.intent != RecoveryIntent.UNKNOWN:
            return _after_intent_known(signals)
        if signals.unknown_intent_count >= thresholds.unknown_intent_limit:
            return TransitionResult(RecoveryState.ESCALATE, RecoveryAction.HANDOFF, "intent_unclear")
        return TransitionResult(RecoveryState.IDENTIFY_INTENT, RecoveryAction.PROMPT_INTENT)

    if state == RecoveryState.GATHER_CONTEXT:
        if signals.context_complete:
            return TransitionResult(RecoveryState.SCREEN, RecoveryAction.RUN_SCREEN)
        # BUG A: stop the unbounded re-ask loop. After context_limit failed asks,
        # escalate (the dialogue manager fills a best-effort default for
        # non-critical slots BEFORE this, so a still-incomplete context here means
        # a decision-relevant slot we couldn't get → hand off rather than loop).
        if signals.context_attempt_count >= thresholds.context_limit:
            return TransitionResult(RecoveryState.ESCALATE, RecoveryAction.HANDOFF, "context_unclear")
        return TransitionResult(RecoveryState.GATHER_CONTEXT, RecoveryAction.PROMPT_CONTEXT)

    if state == RecoveryState.SCREEN:
        if signals.screen_escalate:
            return TransitionResult(RecoveryState.ESCALATE, RecoveryAction.HANDOFF, "screen_flagged")
        return TransitionResult(RecoveryState.RECOMMEND_SOP, RecoveryAction.RETRIEVE_SOP)

    if state == RecoveryState.RECOMMEND_SOP:
        if signals.user_confirmed_resolved:
            return TransitionResult(RecoveryState.RESOLVED, RecoveryAction.CLOSE)
        if signals.sop_failed:
            return TransitionResult(RecoveryState.ESCALATE, RecoveryAction.HANDOFF, "sop_did_not_resolve")
        # Follow-up question on the same intent → re-answer from the SOP.
        return TransitionResult(RecoveryState.RECOMMEND_SOP, RecoveryAction.RETRIEVE_SOP)

    # Should be unreachable; fail safe to handoff.
    return TransitionResult(RecoveryState.ESCALATE, RecoveryAction.HANDOFF, "unknown_state")


def _run_self_test() -> int:
    """Deterministic FSM tests — no Azure, no I/O."""
    passed = 0
    failed = 0

    def check(name: str, condition: bool, detail: str = "") -> None:
        nonlocal passed, failed
        passed += condition
        failed += not condition
        status = "PASS" if condition else "FAIL"
        print(f"[{status}] {name}" + (f" :: {detail}" if detail else ""))

    print("=" * 64)
    print("STATE MACHINE — intent classifier")
    print("=" * 64)
    intent_cases = [
        ("เปลี่ยนมือถือเครื่องใหม่แล้วเข้าแอปไม่ได้", RecoveryIntent.DEVICE_CHANGE),
        ("ไม่ได้รับ OTP สักที", RecoveryIntent.OTP_ISSUE),
        ("ลืม PIN ทำยังไงดี", RecoveryIntent.FORGOT_PIN),
        ("บัญชีโดนล็อกเพราะใส่รหัสผิดหลายครั้ง", RecoveryIntent.ACCOUNT_LOCKED),
        ("อยากทราบดอกเบี้ยบ้าน", RecoveryIntent.UNKNOWN),
    ]
    for text, expected in intent_cases:
        got = classify_intent(text)
        check(f"intent '{text[:24]}' == {expected.value}", got == expected, f"got={got.value}")

    print("\n" + "=" * 64)
    print("STATE MACHINE — transitions")
    print("=" * 64)

    # Happy path for each intent: GREETING → GATHER → SCREEN → RECOMMEND → RESOLVED
    for intent in (RecoveryIntent.DEVICE_CHANGE, RecoveryIntent.OTP_ISSUE,
                   RecoveryIntent.FORGOT_PIN, RecoveryIntent.ACCOUNT_LOCKED):
        # turn 1: greet + intent known, context not yet complete
        t1 = transition(RecoveryState.GREETING, TurnSignals(intent=intent, context_complete=False))
        check(f"{intent.value}: GREETING→GATHER_CONTEXT",
              t1.next_state == RecoveryState.GATHER_CONTEXT and t1.action == RecoveryAction.PROMPT_CONTEXT,
              f"{t1.next_state.value}/{t1.action.value}")
        # turn 2: still gathering, slot now complete → SCREEN
        t2 = transition(RecoveryState.GATHER_CONTEXT, TurnSignals(intent=intent, context_complete=True))
        check(f"{intent.value}: GATHER→SCREEN",
              t2.next_state == RecoveryState.SCREEN and t2.action == RecoveryAction.RUN_SCREEN,
              f"{t2.next_state.value}/{t2.action.value}")
        # screen passes → RECOMMEND_SOP (retrieve)
        t3 = transition(RecoveryState.SCREEN, TurnSignals(intent=intent, screen_escalate=False))
        check(f"{intent.value}: SCREEN→RECOMMEND_SOP",
              t3.next_state == RecoveryState.RECOMMEND_SOP and t3.action == RecoveryAction.RETRIEVE_SOP,
              f"{t3.next_state.value}/{t3.action.value}")
        # user confirms resolved → RESOLVED
        t4 = transition(RecoveryState.RECOMMEND_SOP, TurnSignals(intent=intent, user_confirmed_resolved=True))
        check(f"{intent.value}: RECOMMEND_SOP→RESOLVED",
              t4.next_state == RecoveryState.RESOLVED and t4.action == RecoveryAction.CLOSE,
              f"{t4.next_state.value}/{t4.action.value}")

    # context complete immediately (single-turn) → SCREEN straight from GREETING
    t = transition(RecoveryState.GREETING, TurnSignals(intent=RecoveryIntent.OTP_ISSUE, context_complete=True))
    check("GREETING (intent+context) → SCREEN",
          t.next_state == RecoveryState.SCREEN, f"{t.next_state.value}")

    # context NOT complete → loop GATHER_CONTEXT
    t = transition(RecoveryState.GATHER_CONTEXT, TurnSignals(intent=RecoveryIntent.DEVICE_CHANGE, context_complete=False))
    check("GATHER_CONTEXT (incomplete) loops GATHER_CONTEXT",
          t.next_state == RecoveryState.GATHER_CONTEXT and t.action == RecoveryAction.PROMPT_CONTEXT,
          f"{t.next_state.value}")

    # BUG A: context still missing after context_limit asks → ESCALATE (no more loop)
    t = transition(RecoveryState.GATHER_CONTEXT,
                   TurnSignals(intent=RecoveryIntent.ACCOUNT_LOCKED, context_complete=False,
                               context_attempt_count=2))
    check("GATHER_CONTEXT (re-ask cap) → ESCALATE context_unclear",
          t.next_state == RecoveryState.ESCALATE and t.escalation_reason == "context_unclear",
          f"{t.next_state.value}/{t.escalation_reason}")
    # below the cap → still asks
    t = transition(RecoveryState.GATHER_CONTEXT,
                   TurnSignals(intent=RecoveryIntent.ACCOUNT_LOCKED, context_complete=False,
                               context_attempt_count=1))
    check("GATHER_CONTEXT (below cap) still PROMPT_CONTEXT",
          t.next_state == RecoveryState.GATHER_CONTEXT and t.action == RecoveryAction.PROMPT_CONTEXT,
          f"{t.next_state.value}")

    # unknown intent → IDENTIFY_INTENT, then exceed limit → ESCALATE
    t = transition(RecoveryState.GREETING, TurnSignals(intent=RecoveryIntent.UNKNOWN))
    check("GREETING (unknown) → IDENTIFY_INTENT",
          t.next_state == RecoveryState.IDENTIFY_INTENT and t.action == RecoveryAction.PROMPT_INTENT,
          f"{t.next_state.value}")
    t = transition(RecoveryState.IDENTIFY_INTENT,
                   TurnSignals(intent=RecoveryIntent.UNKNOWN, unknown_intent_count=2))
    check("IDENTIFY_INTENT (unknown ×limit) → ESCALATE",
          t.next_state == RecoveryState.ESCALATE and t.escalation_reason == "intent_unclear",
          f"{t.next_state.value}/{t.escalation_reason}")

    # guard hit → stay (REFUSE), not advance
    t = transition(RecoveryState.GATHER_CONTEXT,
                   TurnSignals(intent=RecoveryIntent.FORGOT_PIN, guard_hit=True, guard_hit_count=1))
    check("guard_hit → stay GATHER_CONTEXT + REFUSE",
          t.next_state == RecoveryState.GATHER_CONTEXT and t.action == RecoveryAction.REFUSE,
          f"{t.next_state.value}/{t.action.value}")
    # repeated guard hits → ESCALATE
    t = transition(RecoveryState.GATHER_CONTEXT,
                   TurnSignals(intent=RecoveryIntent.FORGOT_PIN, guard_hit=True, guard_hit_count=2))
    check("repeated guard_hit → ESCALATE",
          t.next_state == RecoveryState.ESCALATE and t.escalation_reason == "repeated_secret_or_injection",
          f"{t.next_state.value}/{t.escalation_reason}")

    # fraud keyword → ESCALATE immediately (even mid-gather)
    t = transition(RecoveryState.GATHER_CONTEXT,
                   TurnSignals(intent=RecoveryIntent.ACCOUNT_LOCKED, fraud_flag=True))
    check("fraud_flag → ESCALATE",
          t.next_state == RecoveryState.ESCALATE and t.escalation_reason == "fraud_signal",
          f"{t.next_state.value}/{t.escalation_reason}")

    # explicit human request → ESCALATE
    t = transition(RecoveryState.RECOMMEND_SOP, TurnSignals(explicit_human=True))
    check("explicit_human → ESCALATE",
          t.next_state == RecoveryState.ESCALATE and t.escalation_reason == "user_requested_human",
          f"{t.next_state.value}/{t.escalation_reason}")

    # max turns → ESCALATE
    t = transition(RecoveryState.GATHER_CONTEXT, TurnSignals(intent=RecoveryIntent.OTP_ISSUE, turn_count=12))
    check("max_turns → ESCALATE",
          t.next_state == RecoveryState.ESCALATE and t.escalation_reason == "max_turns_exceeded",
          f"{t.next_state.value}/{t.escalation_reason}")

    # SOP failed → ESCALATE
    t = transition(RecoveryState.RECOMMEND_SOP, TurnSignals(sop_failed=True))
    check("RECOMMEND_SOP (sop_failed) → ESCALATE",
          t.next_state == RecoveryState.ESCALATE and t.escalation_reason == "sop_did_not_resolve",
          f"{t.next_state.value}/{t.escalation_reason}")

    # screen flags handoff → ESCALATE
    t = transition(RecoveryState.SCREEN, TurnSignals(screen_escalate=True))
    check("SCREEN (escalate) → ESCALATE",
          t.next_state == RecoveryState.ESCALATE and t.escalation_reason == "screen_flagged",
          f"{t.next_state.value}/{t.escalation_reason}")

    # terminal stays terminal
    t = transition(RecoveryState.RESOLVED, TurnSignals())
    check("RESOLVED is terminal", t.next_state == RecoveryState.RESOLVED, f"{t.next_state.value}")

    # ── Ambiguity router support: identity routability + detectors/parsers ──
    check("identity_verify routable (INTENT_SOP)",
          INTENT_SOP.get(RecoveryIntent.IDENTITY_VERIFY) == "recovery_identity_verify_sop.txt")
    check("identity_verify no required slots",
          REQUIRED_SLOTS.get(RecoveryIntent.IDENTITY_VERIFY) == [])
    check("normalize_thai แอพ→แอป", normalize_thai("ผ่านแอพ") == "ผ่านแอป")
    check("parse_channel app (spoken variant)", parse_channel("ใช้ผ่านแอพ") == "app")
    check("detect_generic_fail vs device",
          detect_generic_fail("เข้าไม่ได้เลย") and not detect_generic_fail("เปลี่ยนมือถือเครื่องใหม่"))
    check("detect_scan / detect_identity", detect_scan("สแกนไม่ได้") and detect_identity("ยืนยันตัวตนไม่ได้"))
    check("parse_scan_type qr/id/face",
          parse_scan_type("สแกน QR") == "qr" and parse_scan_type("สแกนบัตรประชาชน") == "id_card"
          and parse_scan_type("สแกนหน้า") == "face")
    check("parse_identity_subtype video/app",
          parse_identity_subtype("ระหว่าง video call") == "video" and parse_identity_subtype("ตอนเข้าแอป") == "app")
    check("parse_yes_no", parse_yes_no("ใช่") == "yes" and parse_yes_no("ไม่ใช่") == "no")

    print("\n" + "-" * 64)
    total = passed + failed
    print(f"SUMMARY: {passed}/{total} passed, {failed} failed")
    print("-" * 64)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    import sys

    sys.exit(_run_self_test())
