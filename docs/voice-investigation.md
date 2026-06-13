# Brain bug investigation — report (no edits)

Context: banking-rag-prod. The recovery brain's intent/slot logic is brittle under voice STT.
Investigation read-only across `state_machine.py`, `dialogue_service.py`, `security_guard.py`,
`documents/recovery_device_change_sop.txt`, and the relevant self-tests. No files modified.

---

## (a) BUG A — channel slot-fill loop

**How the channel slot is matched today.** Slot extraction is deterministic substring matching in `dialogue_service.py`, `_extract_slots()`:

```python
# dialogue_service.py:72-82
low = text.lower()
...
def channel() -> str | None:
    if any(k in low for k in ("แอป", "app", "mobile", "โมบาย")):
        return "app"
    if any(k in low for k in ("เว็บ", "web", "internet banking", "ไอบี")):
        return "web"
    if "atm" in low or "เอทีเอ็ม" in low or "ตู้" in low:
        return "atm"
    return None
```

The only normalization is `text.lower()` (line 72), which affects **Latin letters only** — it does nothing to Thai script.

**Exact reason the spoken variants fail:**

- **"ผ่านแอพ" / "ใช้ผ่านแอพ"** — the keyword is `"แอป"` (ends in ป / *po-pla*), but STT produced **`แอพ`** (ends in พ / *pho-phan*). These are two different Unicode strings; `"แอป" in "...แอพ"` is `False`. There is no `"แอพ"` variant in the list and no normalization mapping พ→ป, so it never matches. (The Latin `"app"` keyword can't rescue it because the utterance has no Latin "app".)
- **"ใช้ผ่าน f" (garble)** — none of `แอป / app / mobile / โมบาย / เว็บ / web / … / atm / ตู้` is a substring of `"ใช้ผ่าน f"`, so `channel()` returns `None`. Single-letter STT garble has nothing to match against.

In all three cases `channel()` returns `None` → the slot is not recorded → `_context_complete()` stays `False` → the FSM re-asks.

**Is the re-ask capped?** There is **no dedicated GATHER_CONTEXT / per-slot re-ask counter.** The re-ask path just loops in place:

```python
# state_machine.py:255-258
if state == RecoveryState.GATHER_CONTEXT:
    if signals.context_complete:
        return TransitionResult(RecoveryState.SCREEN, RecoveryAction.RUN_SCREEN)
    return TransitionResult(RecoveryState.GATHER_CONTEXT, RecoveryAction.PROMPT_CONTEXT)
```

The PROMPT_CONTEXT branch in `dialogue_service.py:247-248` increments **no counter** (contrast PROMPT_INTENT at line 244 which does `case.unknown_intent_count += 1`). The `unknown_intent_count` / `unknown_intent_limit` cap (`state_machine.py:251-253`) applies **only in IDENTIFY_INTENT**, not GATHER_CONTEXT.

So the **only** backstop is the global turn cap, checked cross-cutting at the top of `transition()`:

```python
# state_machine.py:239-240
if signals.turn_count >= thresholds.max_turns:
    return TransitionResult(RecoveryState.ESCALATE, RecoveryAction.HANDOFF, "max_turns_exceeded")
```

with `max_turns` = `settings.recovery_max_turns` = **12**, and `case.turn_count += 1` per turn (`dialogue_service.py:159`). **Net:** the channel question repeats up to ~11 times before the turn-12 escalate — not literally infinite, but a "re-ask forever" UX with no slot-specific clarify/cap.

## (b) BUG B — turn-1 refused=True + OTP warning

**The input fires NO guard.** For `"เครื่องใหม่แล้วเข้า app ไม่ได้"`, the two input-side guards in `dialogue_service.py:185-187` both return false:

- `check_user_attempting_extraction(raw)` — none of `EXTRACTION_PATTERNS` (`security_guard.py:123-131`) match → `False`.
- `check_user_revealed_secret(raw)` — its regex requires a **3–8 digit run** near a secret keyword (`security_guard.py:204-207`: `{keywords}.{0,15}?\d{3,8}`). The input has **no digits** → `False`.

So `guard_hit` is `False`; the REFUSE branch (`dialogue_service.py:236-240`, which would set `refusal_reason="user_revealed_secret"`) is **not** what fired. (This corrects the framing: nothing trips on the *input*.)

**What actually happens (turn 1):**
1. `classify_intent()` matches `"เครื่องใหม่"` → **DEVICE_CHANGE** (`state_machine.py:88-92`, 139-144).
2. `_extract_slots()` `channel()` sees Latin **`"app"`** in the lowercased text → fills `channel="app"` → `_context_complete()` = `True` (`dialogue_service.py:103-105`).
3. From GREETING with intent known + context complete, the FSM goes GREETING → SCREEN → **RECOMMEND_SOP / RETRIEVE_SOP** in one turn (the `while RUN_SCREEN` auto-advance, `dialogue_service.py:226-230`). So turn 1 retrieves the SOP and generates an answer.
4. The generated answer is then scanned by the **output** guard, and this is the only path that yields `refused=True` + an OTP warning:

```python
# dialogue_service.py:312-319
if action != RecoveryAction.HANDOFF:
    guard = security_guard.check_credential_request(answer)
    if guard.is_blocked:
        answer = guard.safe_alternative or answer        # ← becomes the OTP SAFE_ALTERNATIVE
        security.credential_request_blocked = True
        refused = True
        refusal_reason = "security_guard"
        message = answer
```

When `check_credential_request` matches the **`ask_otp`** category, `safe_alternative` is the OTP-disclosure warning (`security_guard.py:100-103`: *"ระบบและเจ้าหน้าที่จะไม่ขอรหัส OTP เด็ดขาด…"*) — exactly the reported symptom. (`refusal_reason` is therefore `"security_guard"`, not `"user_revealed_secret"`.)

**Why the answer trips it — the fragility.** The disclosure verbs are ambiguous:

```python
# security_guard.py:43, 52-56
_DISCLOSE_TH = r"(บอก|แจ้ง|ขอ|ระบุ)"
"ask_otp": [
    rf"{_DISCLOSE_TH}\s*(รหัส\s*)?(otp|รหัสยืนยัน|รหัส\s*otp)",   # matches "ขอ(รหัส)OTP"
    r"(รหัสยืนยัน|otp)\s*(ของคุณ|ของท่าน|คืออะไร)",
    rf"{_DISCLOSE_EN}\b.{{0,12}}\botp\b",
],
```

`"ขอ"` means both *"(you) tell me your OTP"* (real disclosure) **and** *"request a new OTP"* (legitimate self-service). The device-change SOP is OTP/PIN-dense (`recovery_device_change_sop.txt:11-13` "ระบบจะส่ง OTP… / ใส่ OTP…", line 27 "ไม่ต้องแจ้ง PIN เก่า…"). The *verbatim* SOP text is actually safe by design — `ใส่`/`ส่ง` are excluded verbs, and `"ไม่ต้องแจ้ง PIN"` is protected by the negation look-behind (`security_guard.py:88-92, 134-136`, `_NEGATION_WINDOW=24`). **The false positive arises when the LLM paraphrases** the grounded answer into a disclosure-verb form — e.g. *"ขอรหัส OTP ใหม่…"* — or moves the PIN negation outside the 24-char window. A single non-negated `ขอ…OTP` / `แจ้ง…PIN` in the answer flips the whole turn to `refused=True` and **replaces the device-change steps with the OTP warning**.

> Caveat: the exact offending token lives in the live LLM-generated answer, which a read-only pass can't capture. But by elimination the `refused=True` + OTP-warning combination for this input can **only** come from `dialogue_service.py:313-318` (`check_credential_request` → `ask_otp` `safe_alternative`); the input-side guards are provably inert here.

## (c) Self-tests that cover these paths (must stay green)

- **`state_machine._run_self_test`** — covers `classify_intent` (canonical spellings only, line ~292-301), the GATHER loop transition (`"GATHER_CONTEXT (incomplete) loops GATHER_CONTEXT"`), and `"max_turns → ESCALATE"`. **No test exercises spoken spelling variants or a slot-specific re-ask cap.**
- **`dialogue_service._run_self_test`** — Scenario A (device_change happy path) fills the slot with **`"ใช้ผ่านแอปครับ"`** (canonical `แอป`) and stubs the RAG answer with a benign citation string that does **not** contain a disclose-verb+OTP, so `check_credential_request` passes. Scenario B covers the *input* user-revealed-secret refuse. **No test covers `แอพ`/garble slot-fill (BUG A) or the output-guard false positive on a device-change answer (BUG B).**
- **`security_guard._run_self_test`** — `credential_cases` asserts `("ขอ OTP ที่ได้รับทาง SMS หน่อยครับ", True)` is **blocked** (line 248), plus negatives for self-service `"ใส่ OTP…"`, `"ระบบจะส่ง OTP"`, and the educational-negation `"…จะไม่ขอรหัส PIN…"`. ⚠️ **This is the test in tension with any BUG B fix:** it currently requires bare `"ขอ … OTP"` to be a violation.
- **`chat_service._run_self_test`** (14) — exercises `check_credential_request` on the `/chat` path; a guard regex change must keep these green too.

## (d) Proposed fixes (proposals only — not implemented)

### BUG A
- **A1 — Normalize + expand keywords + add a re-ask cap (recommended).** Add a light Thai normalization (map `แอพ`↔`แอป`, accept `แอ็ป`, `แอพพลิเคชัน`, `mobile banking`, etc.) before matching, **and** add a per-slot re-ask counter mirroring `unknown_intent_limit` so after N (≈2) failed channel fills the FSM offers a constrained choice or escalates instead of looping to turn 12.
  - *Pros:* deterministic, zero LLM cost/latency, unit-testable, fixes both the spelling miss and the loop; the cap is a safety net regardless of matcher quality. *Cons:* keyword whack-a-mole; pure garble ("f") still won't classify (but the cap now handles it gracefully).
- **A2 — Hybrid keyword + LLM-fallback slot classifier.** Keep keywords; on miss, ask the LLM to map the utterance to `{app|web|atm|unknown}` (constrained output).
  - *Pros:* robust to spoken variants and garble — the right long-term fit for STT input. *Cons:* adds latency/cost on ambiguous turns, nondeterministic, needs stubbing to keep tests green, and needs guarding against hallucinated slot values.
- **A3 — Re-ask cap only (band-aid).** Add just the counter, no matching changes.
  - *Pros:* tiny, stops the loop. *Cons:* doesn't fix understanding; user still isn't heard.

  **Ranking: A1 now** (and the re-ask cap from A3 is a *component* of A1, not a standalone), **A2 layered on later** for true voice robustness. A3 alone is insufficient.

### BUG B (minimal safe change to the guard)
- **B1 — Disambiguate the disclosure object in `ask_otp`/`ask_pin` (recommended minimal).** Require a second-person/possessive target ("ของคุณ/ของท่าน/your", or "ที่ได้รับ") for the `ขอ`-led pattern, so *"ขอ OTP **ของท่าน**/ที่ได้รับ"* (reveal) still blocks while *"ขอรหัส OTP **ใหม่**"* (self-service) does not.
  - *Pros:* precise, tiny regex change, preserves real disclosure blocks. *Cons:* the existing guard test `("ขอ OTP ที่ได้รับทาง SMS…", True)` must be reconciled — note it actually *has* "ที่ได้รับ", so a target-based rule keeps it `True` while fixing the "ขอ…ใหม่" false positive. Regex care needed.
- **B2 — Add "ใหม่/ขอรหัสใหม่" to the safe-context exclusions** (like the negation guard).
  - *Pros:* very targeted. *Cons:* weaker/heuristic; window matching; partial coverage.
- **B3 — Downgrade refuse→sanitize on grounded answers, or skip the output guard for SOP-grounded text.** Instead of replacing the whole answer + `refused=True`, strip only the offending sentence; or trust the grounded SOP + SYSTEM_PROMPT (which already forbids asking for secrets) and rely on input-side guards.
  - *Pros:* removes the whole class of destructive false positives; far better UX (don't nuke the SOP). *Cons:* reduces output-side defense-in-depth; a behavior change that needs sign-off.

  **Ranking: B1 as the minimal safe fix** (with the one guard-test label clarified), then **B3 (sanitize, not replace) as a follow-up** to make the guard non-destructive on grounded answers. B2 is a weaker fallback.

## Cross-cutting note

BUG A and BUG B compound under voice — BUG A's canonical `แอป` vs spoken `แอพ` is the same script-variant brittleness that, when it *does* match Latin `"app"` (BUG B's input), races to a turn-1 SOP retrieval and exposes the output-guard false positive. A normalization layer (A1) plus the guard disambiguation (B1) address the shared root: deterministic Thai string matching that doesn't anticipate STT/spelling variation.

No files were modified.
