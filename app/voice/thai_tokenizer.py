"""
app/voice/thai_tokenizer.py - Thai-aware sentence tokenizer for the TTS path.

WHY THIS EXISTS
---------------
A non-streaming TTS (our Google/Gemini default, use_streaming=False) is wrapped by
LiveKit's `tts.StreamAdapter`, which tokenizes the answer into "sentences" and
synthesizes one chunk at a time. The framework default tokenizer is
`blingfire.SentenceTokenizer`, which splits on `.!?`-style punctuation. **Thai has
no terminal punctuation** — sentences/clauses are separated by spaces (วรรค) — so
blingfire returns the WHOLE answer as a single token. A long SOP answer then goes
to the engine as ONE synthesize() request and blows past the 10s plugin timeout
(`APITimeoutError`). Short turns fit under 10s, so only long answers fail.

This tokenizer splits Thai text on its REAL boundaries — spaces (วรรค), newlines,
and any Western/CJK sentence punctuation that happens to be present — and packs the
result into chunks no longer than `max_chunk_chars`. Result: each synthesize() call
is short (fast, never times out) AND time-to-first-audio drops (the first chunk is
synthesized while the rest queue).

PURE / I-O-FREE: no Azure, no network, deterministic — unit-testable in isolation.
It only SPLITS text; it never rewrites or verbalizes. Number verbalization already
happened upstream (brain_llm verbalizes the COMPLETE string once before TTS), so
chunking here cannot double-verbalize or split a "$1,900" mid-token.
"""
from __future__ import annotations

import functools

from livekit.agents import tokenize
from livekit.agents.tokenize import token_stream

# Soft cap per synthesized chunk. Thai at a normal speaking rate is well under the
# (default 10s, our 30s) engine timeout at this length; small enough to keep
# time-to-first-audio low, large enough to avoid choppy phrase-by-phrase prosody.
MAX_CHUNK_CHARS = 180
# Merge tiny streamed fragments up to this before emitting a synth chunk, and don't
# tokenize until at least this much text has buffered (mirrors basic.SentenceTokenizer).
MIN_TOKEN_LEN = 30
MIN_CTX_LEN = 10

# Characters that ALWAYS end a chunk (cut right after them). Thai itself rarely uses
# these, but the localizer/verbalizer output can contain them, and newlines mark
# step boundaries in SOP text.
_HARD_BOUNDARY = ".!?。！？\n"


def split_thai_sentences(
    text: str, *, max_len: int = MAX_CHUNK_CHARS
) -> list[tuple[str, int, int]]:
    """Split `text` into (chunk, start, end) tuples for LiveKit's BufferedTokenStream.

    `end` is the index in `text` immediately AFTER the consumed segment (including its
    trailing boundary/space) — BufferedTokenStream slices `buf[end:]` to advance, so
    these offsets MUST be accurate. Chunk text is stripped for synthesis; offsets stay
    relative to the original `text` (same convention as basic.SentenceTokenizer).
    """
    out: list[tuple[str, int, int]] = []
    n = len(text)
    start = 0            # start of the current chunk
    last_soft = -1       # index just AFTER the most recent space within the chunk
    i = 0
    while i < n:
        ch = text[i]
        cut: int | None = None
        if ch in _HARD_BOUNDARY:
            cut = i + 1                      # keep the boundary char with the chunk
        elif (i - start) >= max_len:
            # Chunk is long enough — break at the last word boundary if we have one,
            # otherwise force a cut here (e.g. an unbroken run with no spaces).
            cut = last_soft if last_soft > start else i + 1
        if cut is not None:
            seg = text[start:cut]
            if seg.strip():
                out.append((seg.strip(), start, cut))
            start = cut
            last_soft = -1
            i = cut
            continue
        if ch == " ":
            last_soft = i + 1
        i += 1
    if start < n:
        seg = text[start:n]
        if seg.strip():
            out.append((seg.strip(), start, n))
    return out


class ThaiSentenceTokenizer(tokenize.SentenceTokenizer):
    """Drop-in SentenceTokenizer for tts.StreamAdapter that actually splits Thai."""

    def __init__(
        self,
        *,
        max_chunk_chars: int = MAX_CHUNK_CHARS,
        min_token_len: int = MIN_TOKEN_LEN,
        min_ctx_len: int = MIN_CTX_LEN,
    ) -> None:
        self._max_chunk_chars = max_chunk_chars
        self._min_token_len = min_token_len
        self._min_ctx_len = min_ctx_len

    def tokenize(self, text: str, *, language: str | None = None) -> list[str]:
        return [t[0] for t in split_thai_sentences(text, max_len=self._max_chunk_chars)]

    def stream(self, *, language: str | None = None) -> tokenize.SentenceStream:
        return token_stream.BufferedSentenceStream(
            tokenizer=functools.partial(split_thai_sentences, max_len=self._max_chunk_chars),
            min_token_len=self._min_token_len,
            min_ctx_len=self._min_ctx_len,
        )


if __name__ == "__main__":
    import sys
    try:  # robust Thai output on a cp1252 Windows console
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    passed = failed = 0

    def check(name: str, condition: bool, detail: str = "") -> None:
        global passed, failed
        passed += condition
        failed += not condition
        print(f"[{'PASS' if condition else 'FAIL'}] {name}" + (f" :: {detail}" if detail else ""))

    print("=" * 64)
    print("THAI TOKENIZER — TTS-path sentence chunking")
    print("=" * 64)

    # 1) Short Thai turn → a single chunk (no needless splitting).
    short = "สวัสดีค่ะ ยินดีให้บริการนะคะ"
    s1 = split_thai_sentences(short)
    check("short turn → 1 chunk", len(s1) == 1, str([t[0] for t in s1]))
    check("short chunk text preserved", s1[0][0] == short.strip(), s1[0][0])

    # 2) A long, punctuation-FREE Thai SOP answer (the bug case) → multiple chunks,
    #    each within the cap. This is exactly what blingfire would NOT split.
    long_th = (
        "ในการเปลี่ยนเครื่องใหม่ให้เข้าสู่ระบบแอปพลิเคชันของธนาคารด้วยรหัสผู้ใช้และรหัสผ่านเดิมก่อน "
        "จากนั้นเลือกเมนูตั้งค่าอุปกรณ์แล้วทำการยืนยันตัวตนด้วยรหัส OTP ที่ส่งไปยังหมายเลขโทรศัพท์ที่ลงทะเบียนไว้ "
        "หากไม่ได้รับรหัสให้ตรวจสอบสัญญาณเครือข่ายและรอสักครู่แล้วลองขอรหัสใหม่อีกครั้ง "
        "เมื่อยืนยันสำเร็จแล้วระบบจะผูกอุปกรณ์ใหม่ให้โดยอัตโนมัติและสามารถใช้งานได้ทันที "
        "หากยังพบปัญหาให้ติดต่อเจ้าหน้าที่เพื่อขอความช่วยเหลือเพิ่มเติมในขั้นตอนถัดไป"
    )
    s2 = split_thai_sentences(long_th, max_len=120)
    check("long turn → multiple chunks", len(s2) >= 3, f"{len(s2)} chunks")
    check("every chunk within cap (len<=120+slack)", all(len(t[0]) <= 130 for t in s2),
          str([len(t[0]) for t in s2]))

    # 3) Offsets must be monotonic and end at/within len(text) — BufferedTokenStream
    #    slices buf[end:] to advance, so wrong offsets corrupt the buffer.
    ends_ok = all(0 < t[2] <= len(long_th) for t in s2)
    monotonic = all(s2[k][2] <= s2[k + 1][2] for k in range(len(s2) - 1))
    check("offsets within text bounds", ends_ok)
    check("end offsets monotonic non-decreasing", monotonic)
    check("first chunk starts at 0", s2[0][1] == 0, str(s2[0][1]))

    # 4) Reconstruction: concatenating the raw spans (start:end) covers the whole text
    #    with no gaps/overlap (so no audio is dropped or duplicated).
    covered = "".join(long_th[t[1]:t[2]] for t in s2)
    check("spans cover the full text exactly", covered == long_th,
          f"covered_len={len(covered)} text_len={len(long_th)}")

    # 5) Hard boundary (newline / '?') ends a chunk.
    s3 = split_thai_sentences("ทำตามขั้นตอนนี้\nแล้วยืนยันตัวตนอีกครั้งนะคะ")
    check("newline splits into 2 chunks", len(s3) == 2, str([t[0] for t in s3]))

    # 6) Unbroken run longer than the cap (no spaces) → still force-split (never one
    #    giant token → never a timeout).
    runon = "ก" * 400
    s4 = split_thai_sentences(runon, max_len=180)
    check("space-less run is force-split", len(s4) >= 2, f"{len(s4)} chunks")
    check("force-split chunks within cap", all(len(t[0]) <= 181 for t in s4),
          str([len(t[0]) for t in s4]))

    # 7) The tokenizer wrapper exposes both tokenize() and a stream().
    tok = ThaiSentenceTokenizer(max_chunk_chars=120)
    toks = tok.tokenize(long_th)
    check("ThaiSentenceTokenizer.tokenize → list[str]", isinstance(toks, list) and all(isinstance(x, str) for x in toks))
    check("tokenize count matches split count", len(toks) == len(split_thai_sentences(long_th, max_len=120)))
    strm = tok.stream()
    check("ThaiSentenceTokenizer.stream() constructs", strm is not None, type(strm).__name__)

    print("\n" + "-" * 64)
    total = passed + failed
    print(f"SUMMARY: {passed}/{total} passed, {failed} failed")
    print("-" * 64)
    raise SystemExit(0 if failed == 0 else 1)
