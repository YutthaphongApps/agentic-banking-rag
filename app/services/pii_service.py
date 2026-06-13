"""
app/services/pii_service.py - Thai banking PII detection & redaction.

Pure functions (no I/O, no terminal styling) so they are unit-testable and
reusable by the chat service and any audit/logging layer.

Covers: Thai national ID, mobile phone, email, bank account, credit card.
Redaction replaces each hit with a ``[TYPE_N]`` token and keeps a mapping so
the original value can be restored for the rare cases that need it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class PIIDetectionResult:
    """Outcome of a PII redaction pass."""

    has_pii: bool
    detected_types: list[str] = field(default_factory=list)
    redacted_text: str = ""
    mapping: dict[str, str] = field(default_factory=dict)


# Thai banking PII patterns (kept in sync with src/04_chatbot.py).
PII_PATTERNS: dict[str, str] = {
    "thai_national_id": r"\b\d-\d{4}-\d{5}-\d{2}-\d\b",
    "phone": r"\b0\d{1,2}-?\d{3,4}-?\d{4}\b",
    "email": r"\b[\w.-]+@[\w.-]+\.\w+\b",
    "bank_account": r"\b\d{3}-\d-\d{5}-\d\b",
    "credit_card": r"\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b",
}


def detect_pii(text: str) -> dict[str, list[str]]:
    """
    Detect PII in text.

    Args:
        text: The text to scan.

    Returns:
        Mapping of ``{pii_type: [matched_values]}`` for every type that matched.
        Empty dict when no PII is present.
    """
    detected: dict[str, list[str]] = {}
    for pii_type, pattern in PII_PATTERNS.items():
        matches = re.findall(pattern, text)
        if matches:
            detected[pii_type] = matches
    return detected


def redact_pii(text: str) -> PIIDetectionResult:
    """
    Redact PII in text, replacing each value with a ``[TYPE_N]`` token.

    Args:
        text: The text to redact.

    Returns:
        PIIDetectionResult with the redacted text and a ``{token: original}``
        mapping for reverse lookup via :func:`restore_pii`.
    """
    detected = detect_pii(text)
    redacted = text
    mapping: dict[str, str] = {}

    for pii_type, matches in detected.items():
        for i, match in enumerate(matches):
            token = f"[{pii_type.upper()}_{i + 1}]"
            redacted = redacted.replace(match, token)
            mapping[token] = match

    return PIIDetectionResult(
        has_pii=bool(detected),
        detected_types=list(detected.keys()),
        redacted_text=redacted,
        mapping=mapping,
    )


def restore_pii(text: str, mapping: dict[str, str]) -> str:
    """
    Reverse :func:`redact_pii` by substituting tokens back to original values.

    Args:
        text: Text containing ``[TYPE_N]`` tokens.
        mapping: The ``{token: original}`` mapping returned by ``redact_pii``.

    Returns:
        Text with tokens replaced by their original PII values.
    """
    restored = text
    for token, original in mapping.items():
        restored = restored.replace(token, original)
    return restored


def _run_self_test() -> int:
    """Run built-in test cases; return process exit code (0 = all pass)."""
    cases: list[tuple[str, str, list[str]]] = [
        (
            "no-PII",
            "สินเชื่อบ้านต้องมีรายได้เท่าไหร่ครับ",
            [],
        ),
        (
            "phone+email",
            "ติดต่อผมที่ 081-234-5678 หรืออีเมล user@example.com",
            ["phone", "email"],
        ),
        (
            "national-id",
            "เลขบัตรประชาชน 1-2345-67890-12-3",
            ["thai_national_id"],
        ),
        (
            "bank-account",
            "โอนเข้าบัญชี 123-4-56789-0 ได้เลยครับ",
            ["bank_account"],
        ),
        (
            "credit-card",
            "บัตรเลข 1234-5678-9012-3456 หมดอายุเมื่อไหร่",
            ["credit_card"],
        ),
    ]

    passed = 0
    failed = 0
    print("=" * 64)
    print("PII SERVICE — detection / redaction / restore")
    print("=" * 64)
    for name, text, expected_types in cases:
        result = redact_pii(text)
        types_ok = sorted(result.detected_types) == sorted(expected_types)
        # Round-trip: restoring the redacted text must reproduce the original.
        restored = restore_pii(result.redacted_text, result.mapping)
        roundtrip_ok = restored == text
        ok = types_ok and roundtrip_ok
        passed += ok
        failed += not ok
        status = "PASS" if ok else "FAIL"
        print(
            f"[{status}] {name:14} has_pii={result.has_pii!s:5} "
            f"types={sorted(result.detected_types)} "
            f"roundtrip={'ok' if roundtrip_ok else 'BROKEN'}"
        )

    print("\n" + "-" * 64)
    total = len(cases)
    print(f"SUMMARY: {passed}/{total} passed, {failed} failed")
    print("-" * 64)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    import sys

    sys.exit(_run_self_test())
