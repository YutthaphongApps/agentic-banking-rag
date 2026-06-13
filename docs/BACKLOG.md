# Backlog & Known Limitations

Tracking deferred work and accepted trade-offs for the Thai banking recovery
assistant (brain + voice). See `CLAUDE.md` for the build log and
`docs/voice-investigation.md` for the BUG A/B analysis.

## V1 — DONE

- **Ambiguity-aware clarification router** handles TS-1..TS-5 deterministically:
  - **TS-1** infer-when-clear → device-change SOP immediately (1 turn, no clarification)
  - **TS-2** device, no app → targeted device channel question, then SOP
  - **TS-3** generic-fail → chained clarification (channel → device-event → device SOP)
  - **TS-4** scan → scan_type; face/ID → identity SOP; **QR/payment → graceful escalate**
  - **TS-5** identity → subtype (app / ID-scan / video) → identity SOP
- Builds on the committed BUG A (channel normalize + re-ask cap) and BUG B
  (direction-aware credential guard + sanitize) fixes, and the voice layer
  (LiveKit worker, spoken localizer, enriched handoff panel).

## DEFERRED / KNOWN LIMITATIONS

### Routing & NLU
- **Deterministic keyword detection is brittle** to real STT / phrasing variation.
  - *Planned (A2):* hybrid **keyword + LLM-fallback classifier** — call the LLM to
    map an utterance to an intent/slot only when keywords miss; keep the
    deterministic path (and tests) as the fast, auditable default.
- **`device_change` summary description is app-centric** — the handoff
  `summary_text` reads naturally for the app channel but is imprecise for the
  non-app edge (web/ATM device-change). Needs channel-aware phrasing.
- **QR / payment is out of scope** — currently routed to a graceful human escalate
  (`out_of_scope`). No QR/payment SOP exists; revisit if that scope is added.

### State & durability
- **In-memory `case_store` is process-local and non-durable** — conversation state
  is lost on restart and not shared across replicas. *Prod needs a persistent /
  shared store* (Redis/Cosmos) implementing the existing `CaseStore` Protocol.
- **Per-turn serialization / barge-in case-mutation race** — on voice barge-in the
  in-flight `process_recovery_turn` thread can't be killed, so it finishes in the
  background and may still advance the FSM (only the spoken output is discarded).
  *Fix:* serialize turns (don't start a new brain turn until the prior completes).

### Voice / speech
- **STT mis-transcriptions** degrade the deterministic detectors. *Mitigations:*
  Azure Speech **phrase-list tuning**, and/or self-hosted **Typhoon ASR + a custom
  Thai voice** (the provider seam in `app/voice/providers.py` is ready for this).
- **SOP-turn latency ~18s** (brain is non-streaming: guards → classify → FSM →
  ReAct → RAG, + the localizer round-trip). Masked by the ~700ms Thai filler;
  real reduction needs streaming / caching / model changes.
- **Voice-channel SOP answers should be a condensed, step-by-step walkthrough**
  (dialogue-level fix, NOT the TTS path). Today the spoken localizer + Thai TTS
  sentence-chunking (`thai_tokenizer.py`) make a long SOP answer *synthesizable*
  (no timeout) and shorter to hear, but a voice caller still gets the whole SOP at
  once. Better UX: the FSM/localizer emits **one step at a time** and waits for the
  caller ("ทำขั้นนี้แล้วบอกได้เลยนะคะ") before the next — a turn-taking redesign in
  the brain/localizer, separate from the TTS chunking shipped here.
- **Voice TTS — typed-helper `spoken_message` path: DEFERRED.** `verbalize_th`
  scanner is sufficient today because the brain is masked-by-design — no
  `app/services` path injects a ฿amount or full account number into
  `RecoveryResponse.message` (tools masked since Week 4, SOP answers are
  static/LLM free text, `collected_context` is PII-redacted). The only numbers
  reaching `message` are small static integers (e.g. "5 นาที", `sla_hours`),
  which the scanner reads correctly. Revisit ONLY if a real feature surfaces a
  ฿amount/account number into `message` — then add `spoken_message: str|None` +
  brain_llm fallback (`spoken_message` wins, else `verbalize_th`) + populate
  `say_amount`/`say_digits` at that site.

- **Krisp BVC is a LiveKit Cloud-licensed feature** — the
  `livekit-plugins-noise-cancellation` model runs in our worker process but its
  license covers LiveKit Cloud projects only. Moving to **self-hosted / BYOC
  LiveKit requires a separate Krisp license** (or dropping BVC:
  `VOICE_BVC_ENABLED=false`). Revisit when the transport leaves LiveKit Cloud.
- **Contextual-ack latency vs the 0.8s default budget** — measured gpt-5-mini
  (reasoning_effort=minimal) ack latency is **~1.2s warm / ~3.4s cold**, so at the
  default `VOICE_ACK_TIMEOUT=0.8` most acks fall back to the static filler. Live
  A/B with `VOICE_ACK_TIMEOUT=1.5` (the ~18s brain wait makes a 1.2s ack still
  useful); real fix = a faster small-model deployment for the ack path.

### Copy & persona
- **Other handoff branches still use ครับ (male)** while the persona is otherwise
  female (ค่ะ/นะคะ). Only the `sop_did_not_resolve` and `out_of_scope` messages
  were aligned; the remaining `_handoff_message` branches need persona consistency.

### Security guard
- **B1 known false-negative:** a bare imperative like **"บอก OTP มา"** (no
  possessive/"received" target) is **not** blocked, because the direction-aware
  patterns require a 2nd-person target (ของคุณ/ของท่าน/ที่ได้รับ) to avoid
  false-positives on self-service "ขอรหัส OTP ใหม่". Documented **precision
  trade-off**; revisit if recall on bare imperatives becomes important (e.g. add a
  narrow imperative pattern without reintroducing the self-service FP).
