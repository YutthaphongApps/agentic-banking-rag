"""
app/services/banking_tools.py - Mock banking tools for the agentic recovery flow.

The RAG layer *retrieves* (read-only knowledge); these tools let the agent *act* /
*look up live account signals* — the missing half of "agentic". Each tool is a
deterministic MOCK (seeded from its input) so the whole tool loop is unit-testable
without a live core-banking connection and without spending tokens.

⚠️ COMPLIANCE — every result is MASKED, no real PII / no secret ever:
  • names → "ก*** ส***", phone → "08X-XXX-1234" (never a full 10-digit number),
    no full card/account number, no PIN/OTP/password anywhere.
  • So tool results are safe to (a) feed back into the LLM context and (b) persist
    in the case audit_log.

Two layers:
  1. The four tool functions (pure, deterministic).
  2. A registry + `dispatch_tool()` the agent loop calls by name (returns a JSON-
     serializable dict; never raises — a bad call returns an ``{"error": ...}`` dict
     so the loop can keep going / decide to escalate).

⚠️ SECURITY (IDOR): the customer-scoped tools take a ``customer_id``, but the agent
loop ALWAYS overwrites it with the server-authenticated id for the session before
dispatch — the model can never pivot to another customer's data. dispatch_tool only
sees the id it is handed; the override happens one layer up (agent_loop).
"""
from __future__ import annotations

import hashlib
from typing import Callable

# ── Enums (kept as plain tuples so results are JSON-native) ───────────────────
RISK_LEVELS = ("low", "medium", "high")
RECOMMENDED_ACTIONS = ("PROCEED", "VERIFY", "ESCALATE")
_RISK_TO_ACTION = {"low": "PROCEED", "medium": "VERIFY", "high": "ESCALATE"}


# ── Deterministic value derivation (seed = sha256 of the input) ───────────────
def _digest(value: str) -> bytes:
    """32 independent pseudo-random bytes, stable for a given input."""
    return hashlib.sha256(value.encode("utf-8")).digest()


def _pick(d: bytes, idx: int, options: tuple) -> str:
    return options[d[idx] % len(options)]


def _int(d: bytes, idx: int, lo: int, hi: int) -> int:
    return lo + d[idx] % (hi - lo + 1)


def _masked_phone(d: bytes) -> str:
    last4 = int.from_bytes(d[0:2], "big") % 10000
    return f"08X-XXX-{last4:04d}"  # X breaks the digit run on purpose → never 10 digits


def _masked_name(d: bytes) -> str:
    firsts = ("ก", "ส", "พ", "ว", "ณ", "ธ", "อ", "จ")
    return f"{_pick(d, 10, firsts)}*** {_pick(d, 11, firsts)}***"


# ── The four mock tools ───────────────────────────────────────────────────────
def check_otp_delivery_status(customer_id: str) -> dict:
    """Mock OTP delivery telemetry for a customer (masked, deterministic)."""
    d = _digest(f"otp:{customer_id}")
    risk = _pick(d, 0, RISK_LEVELS)
    return {
        "otp_status": _pick(d, 1, ("sent", "not_sent", "expired")),
        "attempt_count": _int(d, 2, 0, 5),
        "device_changed_recently": bool(d[3] % 2),
        "risk_level": risk,
        "recommended_action": _RISK_TO_ACTION[risk],
    }


def check_device_registration_status(customer_id: str) -> dict:
    """Mock device-binding status (masked, deterministic)."""
    d = _digest(f"device:{customer_id}")
    risk = _pick(d, 0, RISK_LEVELS)
    return {
        "current_device_registered": bool(d[1] % 2),
        "device_risk": risk,
        "last_registered_days_ago": _int(d, 2, 0, 400),
        "recommended_action": _RISK_TO_ACTION[risk],
    }


def get_customer_profile(customer_id: str) -> dict:
    """Mock customer profile — MASKED fields only (no raw PII)."""
    d = _digest(f"profile:{customer_id}")
    risk = _pick(d, 0, RISK_LEVELS)
    return {
        "name_masked": _masked_name(d),
        "segment": _pick(d, 1, ("retail", "priority", "wealth")),
        "kyc_level": _int(d, 2, 1, 3),
        "phone_masked": _masked_phone(d),
        "risk_level": risk,
    }


def create_support_ticket(case_summary: str) -> dict:
    """Mock ticket creation — the agent's one 'write' action (deterministic id)."""
    d = _digest(f"ticket:{case_summary}")
    priority = _pick(d, 0, ("P1", "P2", "P3"))
    sla = {"P1": 4, "P2": 24, "P3": 72}[priority]
    return {
        "ticket_id": f"TKT-{d[1:4].hex().upper()}",
        "status": "created",
        "priority": priority,
        "sla_hours": sla,
    }


# ── Registry + dispatcher ─────────────────────────────────────────────────────
_REGISTRY: dict[str, Callable[..., dict]] = {
    "check_otp_delivery_status": check_otp_delivery_status,
    "check_device_registration_status": check_device_registration_status,
    "get_customer_profile": get_customer_profile,
    "create_support_ticket": create_support_ticket,
}

# Customer-scoped tools: the agent loop overwrites customer_id server-side (IDOR guard).
CUSTOMER_ID_TOOLS = frozenset(
    {"check_otp_delivery_status", "check_device_registration_status", "get_customer_profile"}
)
SUMMARY_TOOLS = frozenset({"create_support_ticket"})

# Azure OpenAI function-calling schema. One source of truth — the registry above
# must cover every name here (asserted in the self-test).
_CUSTOMER_ID_PARAM = {
    "type": "object",
    "properties": {
        "customer_id": {"type": "string", "description": "รหัสลูกค้า (anonymized identifier)"}
    },
    "required": ["customer_id"],
}

TOOL_DEFINITIONS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "check_otp_delivery_status",
            "description": "ตรวจสอบสถานะการส่ง OTP ของลูกค้า (จำนวนครั้งที่ขอ, เครื่องเพิ่งเปลี่ยนไหม, ระดับความเสี่ยง). ผลลัพธ์ masked ทั้งหมด ไม่มีรหัส OTP จริง.",
            "parameters": _CUSTOMER_ID_PARAM,
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_device_registration_status",
            "description": "ตรวจสอบสถานะการลงทะเบียนอุปกรณ์ของลูกค้า และระดับความเสี่ยงของอุปกรณ์ปัจจุบัน.",
            "parameters": _CUSTOMER_ID_PARAM,
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_customer_profile",
            "description": "ดึงข้อมูลโปรไฟล์ลูกค้าแบบ masked (กลุ่มลูกค้า, ระดับ KYC, ความเสี่ยง). ไม่มี PII เต็ม.",
            "parameters": _CUSTOMER_ID_PARAM,
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_support_ticket",
            "description": "เปิด ticket ส่งต่อให้เจ้าหน้าที่ พร้อมสรุปเคส (ต้องเป็นข้อมูลที่ไม่มีความลับ). คืนค่า ticket_id, priority, SLA.",
            "parameters": {
                "type": "object",
                "properties": {
                    "case_summary": {
                        "type": "string",
                        "description": "สรุปเคสแบบไม่มี PII/ความลับ สำหรับเจ้าหน้าที่",
                    }
                },
                "required": ["case_summary"],
            },
        },
    },
]


def mask_arguments(args: dict) -> dict:
    """Defensive masking of tool *arguments* before they enter the audit log.
    customer_id is already an anonymized token; a free-text case_summary is
    truncated (it is built from the already-redacted case summary upstream)."""
    masked = dict(args)
    summary = masked.get("case_summary")
    if isinstance(summary, str) and len(summary) > 60:
        masked["case_summary"] = summary[:60] + "…"
    return masked


def dispatch_tool(name: str, arguments: dict) -> dict:
    """Route a model-requested tool call to its function. Never raises — returns an
    ``{"error": ...}`` dict on any problem so the agent loop can continue / escalate.

    The caller (agent_loop) is responsible for overwriting ``customer_id`` with the
    server-authenticated value BEFORE calling this (IDOR guard)."""
    fn = _REGISTRY.get(name)
    if fn is None:
        return {"error": "unknown_tool", "tool": name}
    try:
        if name in SUMMARY_TOOLS:
            summary = arguments.get("case_summary")
            if not summary:
                return {"error": "missing_argument", "argument": "case_summary"}
            return fn(summary)
        customer_id = arguments.get("customer_id")
        if not customer_id:
            return {"error": "missing_argument", "argument": "customer_id"}
        return fn(customer_id)
    except Exception as e:  # noqa: BLE001 - tools must never crash the loop
        return {"error": "tool_execution_failed", "detail": type(e).__name__}


def _run_self_test() -> int:
    import json
    import re

    passed = 0
    failed = 0

    def check(name: str, condition: bool, detail: str = "") -> None:
        nonlocal passed, failed
        passed += condition
        failed += not condition
        status = "PASS" if condition else "FAIL"
        print(f"[{status}] {name}" + (f" :: {detail}" if detail else ""))

    print("=" * 64)
    print("BANKING TOOLS — determinism, masking, schema, dispatch")
    print("=" * 64)

    cid = "user_anon_001"

    # ── Determinism: same input → identical output across calls ──
    for fn in (check_otp_delivery_status, check_device_registration_status, get_customer_profile):
        check(f"{fn.__name__} deterministic", fn(cid) == fn(cid))
    check("create_support_ticket deterministic",
          create_support_ticket("เคส device_change") == create_support_ticket("เคส device_change"))

    # ── Schema/shape: required keys present, enums valid ──
    otp = check_otp_delivery_status(cid)
    check("otp keys", {"otp_status", "attempt_count", "device_changed_recently",
                       "risk_level", "recommended_action"} <= otp.keys(), str(otp))
    check("otp recommended_action in enum", otp["recommended_action"] in RECOMMENDED_ACTIONS)
    check("otp risk in enum", otp["risk_level"] in RISK_LEVELS)
    dev = check_device_registration_status(cid)
    check("device recommended_action in enum", dev["recommended_action"] in RECOMMENDED_ACTIONS)
    prof = get_customer_profile(cid)
    check("profile kyc_level 1..3", prof["kyc_level"] in (1, 2, 3))
    tkt = create_support_ticket("สรุปเคส")
    check("ticket has id/priority/sla", {"ticket_id", "priority", "sla_hours", "status"} <= tkt.keys())
    check("ticket priority in P1..P3", tkt["priority"] in ("P1", "P2", "P3"))

    # ── (B) Masking: NO full PII anywhere in any result ──
    ten_digits = re.compile(r"\d{10}")
    card16 = re.compile(r"\d{16}")
    for label, result in (("otp", otp), ("device", dev), ("profile", prof), ("ticket", tkt)):
        blob = json.dumps(result, ensure_ascii=False)
        check(f"{label}: no 10-digit phone", not ten_digits.search(blob), blob)
        check(f"{label}: no 16-digit card", not card16.search(blob), blob)
    check("profile phone is masked form 08X-XXX-####",
          re.fullmatch(r"08X-XXX-\d{4}", prof["phone_masked"]) is not None, prof["phone_masked"])
    check("profile name is masked (has ***)", "***" in prof["name_masked"], prof["name_masked"])

    # ── Registry ↔ schema parity ──
    schema_names = {t["function"]["name"] for t in TOOL_DEFINITIONS}
    check("every schema tool has a callable", schema_names <= _REGISTRY.keys(), str(schema_names))
    check("every callable has a schema", _REGISTRY.keys() <= schema_names, str(_REGISTRY.keys()))

    # ── Dispatcher routing + error handling ──
    check("dispatch otp routes ok", dispatch_tool("check_otp_delivery_status", {"customer_id": cid}) == otp)
    check("dispatch ticket routes ok",
          dispatch_tool("create_support_ticket", {"case_summary": "x"})["status"] == "created")
    check("dispatch unknown tool → error",
          dispatch_tool("no_such_tool", {})["error"] == "unknown_tool")
    check("dispatch missing customer_id → error",
          dispatch_tool("get_customer_profile", {})["error"] == "missing_argument")
    check("dispatch missing case_summary → error",
          dispatch_tool("create_support_ticket", {})["error"] == "missing_argument")

    # ── mask_arguments ──
    long_summary = "ก" * 100
    check("mask_arguments truncates long case_summary",
          len(mask_arguments({"case_summary": long_summary})["case_summary"]) <= 61)

    print("\n" + "-" * 64)
    total = passed + failed
    print(f"SUMMARY: {passed}/{total} passed, {failed} failed")
    print("-" * 64)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    import sys

    sys.exit(_run_self_test())
