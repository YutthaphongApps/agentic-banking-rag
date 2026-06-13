"""
app/voice/verbalizer.py - Deterministic Thai TTS text verbalizer (additive, pure).

Why this exists
---------------
TTS engines normalize numbers inconsistently: Botnoi crashes on "$", Azure and
Google read "12,500" / "2569" differently, and none of them read a bank-account
number digit-by-digit. So we control number reading in OUR pipeline, BEFORE the
audio engine ever sees the text. The web chat panel keeps the ORIGINAL text
("฿12,500.75" looks right on screen); only the string handed to TTS is verbalized.

Integration (the one rule)
--------------------------
Apply ONLY on the TTS/speak path, NOT the chat/display path. In agent.py, right
before TTS, wrap:  text = verbalize_th(text)  — and log {original, verbalized}
into the per-turn trace so the spoken number is auditable.

Public API
----------
- verbalize_th(text)            scanner/fallback: find recognized numeric tokens
                                in free text and replace them with spoken Thai,
                                leaving everything else untouched. Idempotent.
- say_amount(value, currency)   typed: money → words + currency (THB via bahttext)
- say_digits(s)                 typed: digit-by-digit (account/card/OTP/phone)
- say_number(n)                 typed: quantity → Thai number word
- say_date(d)                   typed: Buddhist-era spoken date
- say_time(hh, mm)              typed: 24h spoken time

DESIGN NOTE — the heuristic is the main risk. verbalize_th() must GUESS whether a
run of digits is an amount/quantity (→ number words) or an identifier (→ digit-by-
digit). The robust long-term path is for the brain to emit TYPED values and call
the typed helpers directly (no guessing). The scanner is the fallback for free
text the brain didn't tag.

Distinguishing amount/quantity vs digit-string (the core heuristic):
- digit-string (digit-by-digit) if: hyphenated, OR labeled (เลขที่บัญชี/บัตร/OTP/
  เบอร์/รหัส/โทร), OR a long contiguous run (>= 10 digits).
- amount if: a currency symbol/บาท/฿/$ is attached.
- otherwise (incl. thousands-commas / decimal): a quantity → Thai number word.
- a short standalone int → Thai number word.

Out of scope (v1): ordinals, fractions, scientific notation, phone-grouping
conventions, and wiring the audit mapping into the trace (this module only
returns the string; the caller logs it).
"""
from __future__ import annotations

import re
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Union

from pythainlp.util import bahttext, num_to_thaiword

# ─────────────────────────────────────────────────────────────────────────────
# Static maps (no I/O, no state)
# ─────────────────────────────────────────────────────────────────────────────
_THAI_DIGIT = {
    "0": "ศูนย์", "1": "หนึ่ง", "2": "สอง", "3": "สาม", "4": "สี่",
    "5": "ห้า", "6": "หก", "7": "เจ็ด", "8": "แปด", "9": "เก้า",
}

# Thai numeral (๐-๙) → ASCII, so we can parse mixed input uniformly.
_THAI_TO_ARABIC = {ord(t): a for a, t in zip("0123456789", "๐๑๒๓๔๕๖๗๘๙")}

# Non-THB currency: symbol → ISO, ISO → (major spoken name, minor spoken name).
_SYMBOL_TO_CCY = {"$": "USD", "€": "EUR", "£": "GBP", "¥": "JPY", "฿": "THB"}
_CCY_WORDS = {
    "USD": ("ดอลลาร์สหรัฐ", "เซนต์"),
    "EUR": ("ยูโร", "เซนต์"),
    "GBP": ("ปอนด์", "เพนนี"),
    "JPY": ("เยน", ""),          # JPY has no common minor unit in speech
    "THB": ("บาท", "สตางค์"),    # THB normally routes through bahttext()
}

_MONTH_FULL = {
    1: "มกราคม", 2: "กุมภาพันธ์", 3: "มีนาคม", 4: "เมษายน", 5: "พฤษภาคม",
    6: "มิถุนายน", 7: "กรกฎาคม", 8: "สิงหาคม", 9: "กันยายน", 10: "ตุลาคม",
    11: "พฤศจิกายน", 12: "ธันวาคม",
}
# Abbreviations + full names → month number (for parsing free-text dates).
_MONTH_NAME_TO_NUM = {
    "ม.ค.": 1, "มกราคม": 1, "ก.พ.": 2, "กุมภาพันธ์": 2, "มี.ค.": 3, "มีนาคม": 3,
    "เม.ย.": 4, "เมษายน": 4, "พ.ค.": 5, "พฤษภาคม": 5, "มิ.ย.": 6, "มิถุนายน": 6,
    "ก.ค.": 7, "กรกฎาคม": 7, "ส.ค.": 8, "สิงหาคม": 8, "ก.ย.": 9, "กันยายน": 9,
    "ต.ค.": 10, "ตุลาคม": 10, "พ.ย.": 11, "พฤศจิกายน": 11, "ธ.ค.": 12, "ธันวาคม": 12,
}
# Longest-first so "มกราคม" wins over "ม.ค." when both could prefix-match.
_MONTH_ALT = "|".join(
    re.escape(name) for name in sorted(_MONTH_NAME_TO_NUM, key=len, reverse=True)
)

# Labels that mark a following digit run as an IDENTIFIER (read digit-by-digit),
# longest-first so "เลขที่บัญชี" wins over "บัญชี".
_DIGIT_LABELS = [
    "เลขที่บัญชี", "เลขบัญชี", "บัญชี", "เลขที่บัตร", "เลขบัตร", "บัตร",
    "รหัสผ่าน", "รหัส", "OTP", "เบอร์โทร", "เบอร์", "โทร",
]
_LABEL_ALT = "|".join(sorted(map(re.escape, _DIGIT_LABELS), key=len, reverse=True))

_DIGIT = r"[0-9๐-๙]"  # ASCII + Thai numerals


def _norm_digits(s: str) -> str:
    """Map Thai numerals to ASCII so int()/Decimal() can parse them."""
    return s.translate(_THAI_TO_ARABIC)


# ─────────────────────────────────────────────────────────────────────────────
# Typed helpers — the ROBUST path (no guessing; the brain calls these when it
# KNOWS the type). These never depend on the scanner.
# ─────────────────────────────────────────────────────────────────────────────
def say_digits(s: str) -> str:
    """Read a string digit-by-digit. Non-digits (hyphens, spaces) are dropped.

    "012-3-45678-9" → "ศูนย์ หนึ่ง สอง สาม สี่ ห้า หก เจ็ด แปด เก้า"
    """
    words = [_THAI_DIGIT[c] for c in _norm_digits(str(s)) if c in _THAI_DIGIT]
    return " ".join(words)


def say_number(n: Union[int, float, str]) -> str:
    """Read a value as a Thai quantity word. A non-zero fractional part is read
    as "จุด" + digit-by-digit (e.g. 5.5 → "ห้าจุดห้า")."""
    if isinstance(n, str):
        n = _norm_digits(n).replace(",", "")
        n = float(n) if "." in n else int(n)
    if isinstance(n, float) and not n.is_integer():
        whole = int(n)
        frac = str(n).split(".", 1)[1]
        return f"{num_to_thaiword(whole)}จุด{say_digits(frac)}"
    return num_to_thaiword(int(n))


def say_amount(value: Union[Decimal, float, str], currency: str = "THB") -> str:
    """Read a monetary value. THB uses pythainlp.bahttext (baht + สตางค์); other
    currencies use a number word + currency name (+ minor unit if fractional).

    "12,500.75", "THB"  → "หนึ่งหมื่นสองพันห้าร้อยบาทเจ็ดสิบห้าสตางค์"
    1900,        "USD"  → "หนึ่งพันเก้าร้อยดอลลาร์สหรัฐ"
    """
    if isinstance(value, str):
        value = Decimal(_norm_digits(value).replace(",", ""))
    else:
        value = Decimal(str(value))

    currency = currency.upper()
    if currency == "THB":
        return bahttext(float(value))

    major_name, minor_name = _CCY_WORDS.get(currency, (currency, ""))
    major = int(value)
    minor = int((value - major) * 100)
    out = f"{num_to_thaiword(major)}{major_name}"
    if minor and minor_name:
        out += f"{num_to_thaiword(minor)}{minor_name}"
    return out


def say_time(hh: int, mm: int) -> str:
    """24-hour spoken time. "14:30" → "สิบสี่นาฬิกาสามสิบนาที"; mm==0 → "...นาฬิกา"."""
    out = f"{num_to_thaiword(int(hh))}นาฬิกา"
    if int(mm):
        out += f"{num_to_thaiword(int(mm))}นาที"
    return out


def say_date(d: Union[date, str]) -> str:
    """Spoken Buddhist-era date. A `date` is CE (year+543 → BE). A string is parsed
    from "DD/MM/YYYY" or "DD <thai-month> YYYY"; a 4-digit year >= 2400 is taken as
    already-BE, otherwise CE (year+543).

    "23/06/2569" → "ยี่สิบสามมิถุนายนสองพันห้าร้อยหกสิบเก้า"
    """
    if isinstance(d, date):
        day, month, year_be = d.day, d.month, d.year + 543
    else:
        day, month, year_be = _parse_date_str(d)
    return f"{num_to_thaiword(day)}{_MONTH_FULL[month]}{num_to_thaiword(year_be)}"


def _parse_date_str(s: str) -> tuple[int, int, int]:
    """→ (day, month, year_be). Accepts slash or Thai-month form."""
    s = _norm_digits(s.strip())
    m = re.fullmatch(r"\s*(\d{1,2})\s*/\s*(\d{1,2})\s*/\s*(\d{4})\s*", s)
    if m:
        day, month, year = int(m.group(1)), int(m.group(2)), int(m.group(3))
    else:
        m = re.fullmatch(rf"\s*(\d{{1,2}})\s*({_MONTH_ALT})\s*(\d{{4}})\s*", s)
        if not m:
            raise ValueError(f"unrecognized date: {s!r}")
        day, month, year = int(m.group(1)), _MONTH_NAME_TO_NUM[m.group(2)], int(m.group(3))
    year_be = year if year >= 2400 else year + 543
    return day, month, year_be


# ─────────────────────────────────────────────────────────────────────────────
# Scanner — the FALLBACK path. Ordered regex passes over free text. Each pass
# replaces only the digits it recognizes; passes run most-specific first so an
# identifier/date/currency is claimed before the generic number pass.
# All outputs are Thai words with NO ASCII/Thai digits → re-running is a no-op
# (idempotent).
# ─────────────────────────────────────────────────────────────────────────────
_NUM = rf"{_DIGIT}[\d,๐-๙]*(?:\.{_DIGIT}+)?"  # 12,500.75 etc

_RE_TIME = re.compile(rf"(?<![\d๐-๙])([01]?\d|2[0-3]):([0-5]\d)(?![\d๐-๙])")
_RE_DATE_SLASH = re.compile(rf"(?<![\d๐-๙])(\d{{1,2}})/(\d{{1,2}})/(\d{{4}})(?![\d๐-๙])")
_RE_DATE_THAI = re.compile(rf"(?<![\d๐-๙])({_DIGIT}{{1,2}})\s*({_MONTH_ALT})\s*({_DIGIT}{{4}})")
# A label may be separated from its digits by short connector text ("คือ",
# "เลขที่", ":") — allow up to 12 non-digit chars, non-greedy, but NOT across a
# currency/percent symbol (so a nearby amount still reads as money, not digits).
_RE_LABELED = re.compile(
    rf"({_LABEL_ALT})([^\d๐-๙฿$€£¥%]{{0,12}}?)({_DIGIT}+(?:[\s-]{_DIGIT}+)*)"
)
_RE_PERCENT = re.compile(rf"({_NUM})\s*%")
_RE_CCY_PREFIX = re.compile(rf"([฿$€£¥])\s*({_NUM})")
_RE_BAHT_SUFFIX = re.compile(rf"({_NUM})\s*บาท")
_RE_HYPHENATED = re.compile(rf"(?<![\d๐-๙])({_DIGIT}+(?:-{_DIGIT}+)+)(?![\d๐-๙])")
_RE_LONG_RUN = re.compile(rf"(?<![\d๐-๙])({_DIGIT}{{10,}})(?![\d๐-๙])")
_RE_NUMBER = re.compile(rf"(?<![\d๐-๙])({_NUM})(?![\d๐-๙])")


def verbalize_th(text: str) -> str:
    """Replace recognized numeric/currency/date/time tokens in free Thai text with
    spoken Thai words, leaving all other text untouched. Deterministic & idempotent.

    For values the brain already knows the type of, prefer the typed helpers
    (say_amount/say_digits/say_date/...) — they don't guess. This scanner is the
    fallback for untyped free text.
    """
    if not text:
        return text

    out = text
    out = _RE_TIME.sub(lambda m: say_time(int(m.group(1)), int(m.group(2))), out)
    out = _RE_DATE_SLASH.sub(
        lambda m: say_date(f"{m.group(1)}/{m.group(2)}/{m.group(3)}"), out
    )
    out = _RE_DATE_THAI.sub(
        lambda m: say_date(f"{_norm_digits(m.group(1))} {m.group(2)} {_norm_digits(m.group(3))}"),
        out,
    )
    # Labeled identifiers (account/card/OTP/phone) → digit-by-digit, label kept.
    out = _RE_LABELED.sub(lambda m: f"{m.group(1)}{m.group(2)}{say_digits(m.group(3))}", out)
    out = _RE_PERCENT.sub(lambda m: f"{say_number(m.group(1))}เปอร์เซ็นต์", out)
    out = _RE_CCY_PREFIX.sub(
        lambda m: say_amount(m.group(2), _SYMBOL_TO_CCY.get(m.group(1), "THB")), out
    )
    out = _RE_BAHT_SUFFIX.sub(lambda m: say_amount(m.group(1), "THB"), out)
    # Unlabeled identifiers: hyphenated, then long contiguous runs.
    out = _RE_HYPHENATED.sub(lambda m: say_digits(m.group(1)), out)
    out = _RE_LONG_RUN.sub(lambda m: say_digits(m.group(1)), out)
    # Anything left is a plain quantity.
    out = _RE_NUMBER.sub(lambda m: say_number(m.group(1)), out)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Self-test (no I/O, deterministic expected strings). Run:
#   python -m app.voice.verbalizer
# ─────────────────────────────────────────────────────────────────────────────
def _run_self_test() -> int:
    import sys

    try:  # robust Thai output on a cp1252 Windows console
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    passed = failed = 0

    def check(name: str, got, want=None) -> None:
        nonlocal passed, failed
        ok = (got == want) if want is not None else bool(got)
        passed += ok
        failed += not ok
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] {name}")
        if not ok:
            print(f"        got : {got!r}")
            if want is not None:
                print(f"        want: {want!r}")

    print("=" * 70)
    print("THAI TTS VERBALIZER — 7 cases + S1–S12 + invariants")
    print("=" * 70)

    # --- The 7 spec cases, exact expected output ----------------------------
    check("1. THB ฿ amount",
          verbalize_th("฿12,500.75"),
          "หนึ่งหมื่นสองพันห้าร้อยบาทเจ็ดสิบห้าสตางค์")
    check("1b. THB บาท-suffix amount",
          verbalize_th("12,500.75 บาท"),
          "หนึ่งหมื่นสองพันห้าร้อยบาทเจ็ดสิบห้าสตางค์")
    check("2. USD $ amount (Botnoi-crash regression)",
          verbalize_th("$1,900"),
          "หนึ่งพันเก้าร้อยดอลลาร์สหรัฐ")
    check("3. plain quantity",
          verbalize_th("5 นาที"),
          "ห้า นาที")
    check("4. percentage",
          verbalize_th("5%"),
          "ห้าเปอร์เซ็นต์")
    check("5. date slash (Buddhist era)",
          verbalize_th("23/06/2569"),
          "ยี่สิบสามมิถุนายนสองพันห้าร้อยหกสิบเก้า")
    check("5b. date Thai-abbr month",
          verbalize_th("23 มิ.ย. 2569"),
          "ยี่สิบสามมิถุนายนสองพันห้าร้อยหกสิบเก้า")
    check("6. time 24h",
          verbalize_th("14:30"),
          "สิบสี่นาฬิกาสามสิบนาที")
    check("7. digit-by-digit (hyphenated account)",
          verbalize_th("012-3-45678-9"),
          "ศูนย์ หนึ่ง สอง สาม สี่ ห้า หก เจ็ด แปด เก้า")

    # --- Typed helpers (the robust, no-guess path) --------------------------
    check("say_amount THB str", say_amount("12,500.75"),
          "หนึ่งหมื่นสองพันห้าร้อยบาทเจ็ดสิบห้าสตางค์")
    check("say_amount USD int", say_amount(1900, "USD"),
          "หนึ่งพันเก้าร้อยดอลลาร์สหรัฐ")
    check("say_digits", say_digits("012-3-45678-9"),
          "ศูนย์ หนึ่ง สอง สาม สี่ ห้า หก เจ็ด แปด เก้า")
    check("say_number int", say_number(5), "ห้า")
    check("say_date(date) CE→BE", say_date(date(2026, 6, 23)),
          "ยี่สิบสามมิถุนายนสองพันห้าร้อยหกสิบเก้า")
    check("say_time", say_time(14, 30), "สิบสี่นาฬิกาสามสิบนาที")

    # --- S1–S12: representative A/B banking sentences (must not crash, and
    #     each must end with NO ASCII/Thai digit left in the spoken output) ---
    S = [
        ("S1  account#",   "เลขที่บัญชีของท่านคือ 012-3-45678-9 ครับ"),
        ("S2  balance",    "ยอดเงินคงเหลือ ฿12,500.75 ค่ะ"),
        ("S3  min-pay",    "ยอดชำระขั้นต่ำ 1,900.50 บาท"),
        ("S4  USD fee",    "ค่าธรรมเนียมระหว่างประเทศ $1,900"),
        ("S5  minutes",    "กรุณารอสักครู่ประมาณ 5 นาที"),
        ("S6  interest",   "อัตราดอกเบี้ย 5% ต่อปี"),
        ("S7  due slash",  "ครบกำหนดชำระวันที่ 23/06/2569"),
        ("S8  due month",  "ครบกำหนดวันที่ 23 มิ.ย. 2569"),
        ("S9  time",       "สาขาเปิดทำการเวลา 14:30 น."),
        ("S10 OTP",        "รหัส OTP คือ 482910 นะคะ"),
        ("S11 phone",      "ติดต่อ โทร 026851234 ได้เลยค่ะ"),
        ("S12 no-number",  "กรุณาติดต่อเจ้าหน้าที่เพื่อยืนยันตัวตนค่ะ"),
    ]
    has_digit = re.compile(_DIGIT)
    for name, sent in S:
        spoken = verbalize_th(sent)
        no_digits_left = not has_digit.search(spoken)
        check(f"{name}: round-trips, no digits left", spoken if no_digits_left else False,
              spoken)

    # Spot-check a couple of the harder S cases' classification:
    check("S1 account → digit-by-digit (สตางค์ absent, spaced digits present)",
          "ศูนย์ หนึ่ง สอง สาม สี่ ห้า หก เจ็ด แปด เก้า" in verbalize_th(S[0][1]), True)
    check("S2 balance → amount with สตางค์",
          "สตางค์" in verbalize_th(S[1][1]), True)
    check("S3 balance → amount with สตางค์",
          "สตางค์" in verbalize_th(S[2][1]), True)
    check("S10 OTP labeled → digit-by-digit (สี่ แปด สอง...)",
          "สี่ แปด สอง เก้า หนึ่ง ศูนย์" in verbalize_th(S[9][1]), True)

    # --- Invariants ---------------------------------------------------------
    plain = "กรุณาติดต่อเจ้าหน้าที่เพื่อยืนยันตัวตนค่ะ"
    check("passthrough: no-number text unchanged", verbalize_th(plain), plain)

    for name, sent in S + [("c1", "฿12,500.75"), ("c7", "012-3-45678-9")]:
        once = verbalize_th(sent)
        check(f"idempotent: {name}", verbalize_th(once), once)

    print("\n" + "-" * 70)
    total = passed + failed
    print(f"SUMMARY: {passed}/{total} passed, {failed} failed")
    print("-" * 70)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    import sys

    sys.exit(_run_self_test())
