# Week 5 — Real-time Thai Voice front-end (`app/voice/`)

A LiveKit Agents voice worker that lets you **speak Thai** to the existing
multi-turn **recovery** dialogue — the same brain behind `POST /api/v1/recovery`
(`app/services/dialogue_service.py::process_recovery_turn`). It wraps the
**recovery flow, not `/api/v1/chat`**.

> **Additive only.** Nothing in the brain changed. No edits to `dialogue_service`,
> `state_machine`, `agent_loop`, `banking_tools`, `case_store`, `security_guard`,
> `pii_service`, `rag_service`, any route/schema, `app/main.py`, or `app/config.py`.
> All voice code lives under `app/voice/` with its own config + token server.

```
🎙 mic ──► LiveKit Cloud (audio transport only)
            │
            ▼
  Worker (LOCAL, app/voice/agent.py)
    Azure th-TH STT ─► BrainLLM.chat() ─► process_recovery_turn(RecoveryRequest)  [in-process]
                                              guards → PII redact → FSM → ReAct tools → RAG
    Azure th-TH TTS ◄── RecoveryResponse.message  ◄───────────────────────────────────┘
            │
            └─ should_escalate ─► handoff packet ─► room data channel ─► web handoff panel
```

**Audio transport** goes through LiveKit Cloud. The **brain, PII redaction, the
agentic tool loop, and the correlation-linked audit trail all run locally** — no
conversation content or PII leaves your machine except the audio stream.

---

## What it does (per the brain's design)

- **`session_id` = LiveKit room name**, stable for the whole call → exactly one
  `RecoveryCase` per call. Because every turn runs in the **one local worker
  process**, the in-memory `case_store` stays consistent across turns.
- **`channel="voice"`** on every `RecoveryRequest` (the schema already supports it).
- **`user_id` is omitted** for the demo → the brain derives `cust_{session_id}`;
  the agent loop's IDOR overwrite still pins every tool call to the server id. No auth.
- **Per-turn `request_id`** (`req_…`, via `app.observability.new_request_id`) is
  threaded into `process_recovery_turn(...)`, so a voice turn's audit/correlation
  trail is **identical to an HTTP `/api/v1/recovery` turn**.
- **Greeting** (see below), **latency-masking filler**, and **barge-in** for natural feel.
- **Escalation** → speaks the handoff line (already in the brain's `message`) and
  publishes a non-secret handoff packet (case summary + SOP citation + reason) to
  the room; the web demo renders it as a handoff view.

### Greeting decision (no duplication)
The FSM **never emits a standalone greeting**. On turn 1 (state `GREETING`),
`process_recovery_turn` classifies the user's first utterance and transitions
straight to `gather_context` / `identify_intent`; the `สวัสดีครับ…` clarify line
only appears when the intent is *unknown*. So the voice worker speaks a **static
Thai greeting on connect, before any brain turn** (`session.say`, does not consume
an FSM turn) — it cannot duplicate brain output. The first thing the user says is
processed from the `GREETING` state. Customize via `VOICE_GREETING_TEXT`.

### Non-streaming brain + filler
The brain is **non-streaming** and runs guards → classify → FSM → ReAct → RAG
(~2–4s on `gpt-5-mini`). It runs in `asyncio.to_thread` (it's blocking). If it
hasn't returned within `VOICE_FILLER_DELAY_MS` (default **700ms**), the worker
speaks a short Thai filler (`VOICE_FILLER_TEXT`, default **"ขอสักครู่นะคะ"**),
then speaks the full answer (TTS sentence-chunks it).

### Phase 3 naturalness (each independently env-toggleable; off = prior behaviour)
- **Krisp BVC** (`VOICE_BVC_ENABLED`, default `true`): inbound noise cancellation
  via `livekit-plugins-noise-cancellation`. ⚠️ LiveKit Cloud feature — self-hosted
  / BYOC needs a separate Krisp license (see `docs/BACKLOG.md`).
- **Contextual-ack filler** (`VOICE_ACK_MODE=llm|static`, default `llm`): instead
  of the static filler, a short acknowledge-only ack mirrors the user's topic
  ("ค่ะ เรื่องเข้าแอปไม่ได้ใช่ไหมคะ ขอสักครู่นะคะ"). Generated CONCURRENTLY with the
  brain (never delays it); a code-side validation gate (`ack_filler.validate_ack`)
  rejects digits / content keywords / over-length / impolite endings, and any
  reject/timeout (`VOICE_ACK_TIMEOUT`, default `0.8`s) falls back to the static
  filler. Measured gpt-5-mini latency: **~1.2s warm / ~3.4s cold** → at 0.8s most
  acks fall back; try `VOICE_ACK_TIMEOUT=1.5` for live A/B. Audited per turn in
  the trace panel (`ack_filler` node: `llm | static | skipped`).
- **Thinking SFX** (`VOICE_THINKING_SFX_ENABLED`, default `true`;
  `VOICE_THINKING_SFX_VOLUME`, default `0.12`): soft keyboard-typing
  (`BackgroundAudioPlayer` + `BuiltinAudioClip.KEYBOARD_TYPING`) while the agent
  is in the `thinking` state; fades out the moment speech starts. Note: the
  filler/ack is part of the reply stream, so the SFX covers the FIRST gap
  (turn-end → filler), not the long post-filler brain wait.
  ⚠️ `BackgroundAudioPlayer` publishes a **second audio track**
  (`background_audio`) — it does NOT mix into the voice track. The web client
  must attach **one `<audio>` element per subscribed track** (livekit-client's
  `attach(el)` evicts any other audio track from a shared element, so a single
  element plays only the last-attached track → the call goes silent whenever
  the SFX track exists). Fixed in `web/app.js` (per-track elements +
  `TrackUnsubscribed` cleanup). Both the SFX and BVC blocks in `agent.py` are
  fail-open (`try/except`): an optional-extra failure logs and continues — it
  can never kill the main voice path (session start + greeting).
- **BVC "not authenticated" / "failed to initialize the audio filter"**: emitted
  by the NATIVE filter when the caller's audio stream starts (after
  `session.start`) if the LiveKit Cloud project's Krisp entitlement can't be
  validated. It is a warning-level degradation — frames pass through
  unfiltered and the call continues (upstream: livekit/agents#4369, no fix).
  Not reachable from Python (`BVC()` is just an options object); if it
  persists, check the Cloud project's noise-cancellation entitlement (Krisp is
  billed per-minute) and the machine clock (token validation).

### Barge-in
`AgentSession(allow_interruptions=True)` + Silero VAD: speaking over the
assistant cancels the in-flight TTS and turn. ⚠️ A Python thread can't be killed,
so the in-flight `process_recovery_turn` is **allowed to finish in the background**
(it still saves the case); only the spoken output is discarded. This means an
interrupted turn may have already advanced the FSM — the known
**barge-in/case-mutation race** (production follow-up: serialize turns so no new
brain turn starts until the prior one completes).

---

## Required environment (all in the project-root `.env`)

The worker calls the brain **in-process**, so it needs the brain's Azure creds in
addition to LiveKit + Speech. Missing keys → **fail fast** with an aggregated message.

| Variable | Purpose |
|---|---|
| `LIVEKIT_URL` | LiveKit Cloud project URL (`wss://<proj>.livekit.cloud`) |
| `LIVEKIT_API_KEY` / `LIVEKIT_API_SECRET` | LiveKit API credentials (token minting + worker) |
| `AZURE_SPEECH_KEY` / `AZURE_SPEECH_REGION` | Azure **Speech** resource (th-TH STT/TTS) — *separate from Azure OpenAI* |
| `AZURE_OPENAI_ENDPOINT` | brain: chat + embeddings (already set for the rest of the app) |
| `AZURE_SEARCH_ENDPOINT` | brain: hybrid retrieval |
| `AZURE_OPENAI_API_KEY` / `AZURE_SEARCH_API_KEY` | optional — brain falls back to Managed Identity (`rag_service.py`, Phase 5b) |
| `ELEVENLABS_API_KEY` / `VOICE_TTS_VOICE_ID` / `VOICE_TTS_MODEL` | required **only** when `VOICE_TTS_PROVIDER=elevenlabs` (see below) |
| `GOOGLE_APPLICATION_CREDENTIALS` / `VOICE_TTS_GOOGLE_VOICE` / `VOICE_TTS_GOOGLE_LOCATION` | required **only** when `VOICE_TTS_PROVIDER=google` (see below) |

Optional voice knobs (defaults in `config.py`):
`VOICE_STT_PROVIDER` (`azure`), `VOICE_TTS_PROVIDER` (`azure`),
`VOICE_STT_LANGUAGE` (`th-TH`), `VOICE_TTS_VOICE` (`th-TH-PremwadeeNeural`, Azure),
`VOICE_TTS_VOICE_ID` (ElevenLabs voice id), `VOICE_TTS_MODEL` (`eleven_turbo_v2_5`),
`VOICE_TTS_GOOGLE_VOICE` (Chirp 3 HD th-TH voice), `VOICE_TTS_GOOGLE_LOCATION` (`asia-southeast1`),
`VOICE_FILLER_DELAY_MS` (`700`), `VOICE_FILLER_TEXT`, `VOICE_GREETING_TEXT`,
`VOICE_SPOKEN_LOCALIZER` (`true`), `VOICE_SPOKEN_OFFER_TEXT`,
`VOICE_BVC_ENABLED` (`true`), `VOICE_ACK_MODE` (`llm`), `VOICE_ACK_TIMEOUT` (`0.8`),
`VOICE_THINKING_SFX_ENABLED` (`true`), `VOICE_THINKING_SFX_VOLUME` (`0.12`),
`VOICE_TOKEN_SERVER_PORT` (`8080`), `VOICE_ROOM_PREFIX` (`recovery`).

### TTS provider A/B (Week 5.2)
All TTS engines sit behind the same `build_tts` seam; the spoken text the
localizer produces is fed to whichever is selected (citation/panel handling
unchanged). Default is **Azure** (th-TH). STT always stays Azure th-TH — only the
TTS switches. Each provider **fails fast** if selected without its creds.

**Google Chirp 3 HD (the Thai A/B candidate vs Azure):**
```
VOICE_TTS_PROVIDER=google
GOOGLE_APPLICATION_CREDENTIALS=C:\path\to\service-account.json
VOICE_TTS_GOOGLE_VOICE=th-TH-Chirp3-HD-Achernar     # any Chirp 3 HD th-TH voice
VOICE_TTS_GOOGLE_LOCATION=asia-southeast1           # default
```
Chirp 3 HD supports th-TH. **Streaming is OFF by default** — the google plugin's
streaming path has an `aclose()` race (`RuntimeError: aclose(): asynchronous
generator is already running`) that tears the job down with no audio. Non-streaming
synthesizes the full localized spoken text (~hundreds of chars) in **one request**,
which is fine for these short spoken answers. Opt back in with
`VOICE_TTS_GOOGLE_STREAMING=true` once the plugin bug is fixed.

> ⚠️ **Residency:** Google synth runs in `VOICE_TTS_GOOGLE_LOCATION`
> (default **asia-southeast1 / Singapore**) — the **same SEA residency tier** as
> the Azure Speech SEA resource, acceptable for the demo. **In-Thailand**
> residency (Botnoi / a self-hosted custom voice) stays the **phase-3 voice item**
> in `docs/BACKLOG.md`.

**ElevenLabs (non-Thai A/B only):**
```
VOICE_TTS_PROVIDER=elevenlabs
ELEVENLABS_API_KEY=<your key>
VOICE_TTS_VOICE_ID=<voice id>
VOICE_TTS_MODEL=eleven_turbo_v2_5
```
> ⚠️ The real-time v2.5 **turbo/flash models do NOT support Thai** (Thai is
> v3-only, and v3 is not a real-time model). Use **`google`** for the Thai A/B;
> ElevenLabs is kept selectable for non-Thai comparison. Synthesis runs on
> ElevenLabs (US).

### Spoken localizer (Week 5.1)
The brain returns a full chat-style SOP answer with `[Source: …]` tags — too long
and robotic to *speak*. `localizer.py` keeps that full answer **in the transcript
panel + handoff + audit (unchanged)** but **speaks a short version**:
- `[Source: …]` tags are **always** stripped from TTS (never from the panel/audit).
- Long grounded SOP answers are **faithfully compressed** (no facts added/changed)
  to 2–3 spoken Thai sentences + the offer *"อยากให้อ่านทีละขั้นไหมคะ"*; saying
  "อ่านทีละขั้น / read it all" speaks the full (stripped) answer instead.
- Greeting/prompts/handoff/refusal are already short → spoken as-is (just stripped).
- Adds a compression round-trip **only on SOP-answer turns** (~1.6–4 s warm via
  `reasoning_effort="minimal"`); any LLM failure falls back to deterministic
  truncation so a turn never breaks. **A/B:** set `VOICE_SPOKEN_LOCALIZER=false`
  to speak the full (citation-stripped) answer.

Agent bubbles in the web panel come from the `agent_answer` data channel (the full
answer); the client ignores LiveKit's agent transcription (which mirrors the short
spoken text). User bubbles still come from LiveKit STT.

Check resolved config (secrets masked) any time:
```powershell
python -m app.voice.config
```

---

## Run (Windows + PowerShell)

Prereq: deps installed (`pip install -r requirements.txt`) and the recovery SOPs
already ingested into Azure AI Search (Weeks 1–4). Two terminals:

**Terminal 1 — the voice worker** (STT/LLM-brain/TTS):
```powershell
.\venv\Scripts\Activate.ps1
# First run only: pre-download the Silero VAD model
python -m app.voice.agent download-files
# Start the worker (auto-dispatched into every new room)
python -m app.voice.agent dev
```

**Terminal 2 — token server + web client:**
```powershell
.\venv\Scripts\Activate.ps1
python -m app.voice.token_server      # http://localhost:8080
```

Then open **http://localhost:8080**, click **เริ่มการโทร (Start call)**, allow the
mic, and speak Thai.

### Demo script
1. *"เปลี่ยนมือถือเครื่องใหม่แล้วเข้าแอปไม่ได้"* → intent `device_change`, asks for channel
2. *"ใช้ผ่านแอปครับ"* → SOP steps spoken **with `[Source: recovery_device_change_sop.txt]`**
3. (If asked about OTP/PIN, the brain will **never ask you to read out a code** — guarded)
4. *"ทำตามแล้วยังเข้าไม่ได้"* → `sop_did_not_resolve` → **escalation**: handoff line spoken
   + the **handoff panel** appears (reason, SOP citation, case summary, correlation IDs)

You can interrupt the assistant mid-sentence at any time (barge-in).

---

## Self-tests (same convention as the rest of the app, no pytest)

```powershell
python -m app.voice.config       # resolved config + validate (no asserts; informational)
python -m app.voice.providers    # STT/TTS provider routing + unknown-provider rejection
python -m app.voice.handoff      # handoff packet from case.summary() + sources (no PII)
python -m app.voice.brain_llm    # brain-stubbed LLM stream: message, filler, handoff, session/req-id
```
`providers` / `handoff` / `brain_llm` use stubs — **no Azure, no LiveKit, no network**.
(`brain_llm` imports the brain, which reads — but does not call — Azure config from `.env`.)

---

## Swapping STT/TTS (the seam)

`app/voice/providers.py` is the only file that knows the vendor. Set
`VOICE_STT_PROVIDER` / `VOICE_TTS_PROVIDER`; default `azure`. To move to
**self-hosted Typhoon ASR + a custom Thai voice**, implement the `typhoon`
branches (wrap as a `livekit.agents.stt.STT` / `tts.TTS`) — no other file
changes. OpenAI TTS is intentionally **not** offered (poor Thai quality).

---

## Production notes (not built here)

- **Shared case store.** `InMemoryCaseStore` is process-local. On multi-replica
  AKS, turns of one call could hit different worker processes and lose state — use
  a shared **Redis/Cosmos** store implementing the same `CaseStore` Protocol
  (`app/services/case_store.py`). Single-worker local dev is fine as-is.
- **Serialize turns** to remove the barge-in/case-mutation race (don't start a new
  brain turn until the prior one completes / is truly cancelled).
- **Auth.** The token endpoint has no auth (demo). Gate it and scope grants per room.
- **No PSTN/SIP yet** — web voice only.
