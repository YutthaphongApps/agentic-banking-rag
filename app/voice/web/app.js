/*
 * app/voice/web/app.js - Minimal LiveKit browser client for the voice demo.
 *
 * Flow: GET /token -> connect to the room -> publish mic -> play agent audio,
 * render live transcripts, and show a handoff panel when the brain escalates
 * (data message on the "handoff" topic). No build step; uses the livekit-client
 * UMD global (window.LivekitClient).
 */
const LK = window.LivekitClient;
const { Room, RoomEvent, Track } = LK;

const startBtn = document.getElementById("startBtn");
const stopBtn = document.getElementById("stopBtn");
const statusEl = document.getElementById("status");
const transcriptEl = document.getElementById("transcript");
const agentAudioBox = document.getElementById("agentAudioBox");
const roomNameEl = document.getElementById("roomName");
const identityEl = document.getElementById("identity");
const traceList = document.getElementById("traceList");

let room = null;
// Track in-progress transcript bubbles by segment id so interim text updates in place.
const segments = new Map();

function setStatus(text, live) {
  statusEl.innerHTML = `<span class="dot ${live ? "live" : ""}"></span>${text}`;
}

function upsertBubble(id, who, text, isFinal) {
  let el = segments.get(id);
  if (!el) {
    el = document.createElement("div");
    el.className = `msg ${who === "agent" ? "agent" : "user"}`;
    el.innerHTML = `<span class="who">${who === "agent" ? "ผู้ช่วย (assistant)" : "คุณ (you)"}</span><span class="body"></span>`;
    transcriptEl.appendChild(el);
    segments.set(id, el);
  }
  el.querySelector(".body").textContent = text;
  if (isFinal) el.dataset.final = "1";
  transcriptEl.scrollTop = transcriptEl.scrollHeight;
}

let agentSeq = 0;
function addAgentBubble(data) {
  // Full grounded agent answer (with [Source: ...] citations intact). One bubble
  // per turn; the spoken audio is a shorter localized version.
  const el = document.createElement("div");
  el.className = "msg agent";
  el.dataset.id = "agent-" + agentSeq++;
  el.innerHTML = `<span class="who">ผู้ช่วย (assistant)</span><span class="body"></span>`;
  el.querySelector(".body").textContent = data.text || "";
  transcriptEl.appendChild(el);
  transcriptEl.scrollTop = transcriptEl.scrollHeight;
}

function escHtml(s) {
  const d = document.createElement("div");
  d.textContent = String(s == null ? "" : s);
  return d.innerHTML;
}

const CHK = '<span class="chk">✓</span>';

// One node row: leading Tabler icon + label + (mono) value + right-aligned mark.
function trow(icon, label, valHtml, markHtml, cls) {
  return `<div class="tnode ${cls || ""}">`
    + `<i class="ti ti-${icon}"></i>`
    + `<span class="lbl">${label}</span>`
    + `<span class="val">${valHtml}</span>`
    + `<span class="mark">${markHtml || ""}</span></div>`;
}

// One audit-timeline card per turn (presentation only — same fields as before):
// Intent → FSM → RAG[sop cited] → OTP/PIN guard → Answer → Escalate[→ human].
function addTraceCard(p) {
  const empty = traceList.querySelector(".empty");
  if (empty) empty.remove();
  // Panel header reflects the latest turn's case / correlation id.
  const caseEl = document.getElementById("traceCase");
  const corrEl = document.getElementById("traceCorr");
  if (caseEl) caseEl.textContent = p.case_id || "—";
  if (corrEl) corrEl.textContent = p.correlation_id || "—";

  const rag = p.rag || {}, guard = p.guard || {}, ans = p.answer || {}, esc = p.escalate || {}, pii = p.pii || {};
  const ms = (p.timings_ms || {}).processing;
  const intentOk = p.intent && p.intent !== "unknown";

  let nodes = "";
  nodes += trow("target", "Intent", escHtml(p.intent || "—"), intentOk ? CHK : "", intentOk ? "" : "muted");
  if (pii.detected) {
    const n = (pii.types || []).length;
    nodes += trow("eye-off", "PII mask", `masked · ${n} type${n === 1 ? "" : "s"}`, CHK);
  } else {
    nodes += trow("eye-off", "PII mask", "no PII", "", "muted");
  }
  nodes += trow("arrows-right", "FSM", escHtml(p.state || "—"), p.state ? CHK : "", p.state ? "" : "muted");
  if (rag.sop)
    nodes += trow("database-search", "RAG", escHtml(rag.sop), '<span class="pill-cited">cited</span>');
  else
    nodes += trow("database-search", "RAG", `retrieved ${rag.retrieved ?? 0}`, "", "muted");
  if (guard.credential_refused) nodes += trow("shield-check", "OTP/PIN", "credential refused", "", "warn");
  else if (guard.sanitized) nodes += trow("shield-check", "OTP/PIN", "sanitized (kept)", CHK);
  else nodes += trow("shield-check", "OTP/PIN", "clean", CHK);
  if (ans.grounded) nodes += trow("message", "Answer", "grounded" + (ans.has_citation ? " + citation" : ""), CHK);
  else nodes += trow("message", "Answer", "no SOP answer", "", "muted");
  // Latency-masking filler audit: contextual llm ack vs static filler vs skipped
  // (brain was fast enough that no filler was spoken).
  if (p.ack_filler) {
    const a = p.ack_filler;
    if (a.used === "llm")
      nodes += trow("message-dots", "Ack", escHtml(a.text || ""),
        `<span class="pill-cited">llm · ${Math.round(a.latency_ms || 0)} ms</span>`);
    else if (a.used === "static")
      nodes += trow("message-dots", "Ack", escHtml(a.text || "static filler"), CHK, "muted");
    else
      nodes += trow("message-dots", "Ack", "skipped (brain fast)", "", "muted");
  }
  // Voiced-number audit: what the TTS engine actually read (numbers→Thai words).
  // Panel shows the original formatted text; only the audio uses the verbalized form.
  if (p.tts) {
    if (p.tts.verbalized)
      nodes += trow("volume", "Voiced", escHtml(p.tts.spoken), '<span class="pill-cited">verbalized</span>');
    else
      nodes += trow("volume", "Voiced", "read as-is", CHK, "muted");
  }
  if (esc.flag)
    nodes += trow("arrow-ramp-right", "Escalate", escHtml(esc.reason || "yes"), '<span class="pill-human">→ human</span>', "warn");
  else
    nodes += trow("arrow-ramp-right", "Escalate", "no", CHK, "muted");

  const head = `<span class="tn">TURN ${p.turn ?? "?"}</span>`
    + (p.user_text ? ` · “${escHtml(p.user_text)}”` : "");
  const card = document.createElement("div");
  card.className = "trace-card";
  card.innerHTML = `<div class="thead">${head}</div>${nodes}`
    + (ms != null ? `<div class="tmeta">${ms} ms</div>` : "");
  traceList.appendChild(card);
  traceList.scrollTop = traceList.scrollHeight;
}

function showHandoff(p) {
  // Order: Reason, SOP Citation, Summary, Risk Level, Correlation ID,
  // Session ID, Suggested Next Action, Safety Note.
  document.getElementById("hoReason").textContent = p.reason_text || p.reason || "—";
  document.getElementById("hoSop").textContent = p.recommended_sop || "—";
  // Readable Thai narrative from the brain-derived case fields (deterministic).
  document.getElementById("hoSummary").textContent = p.summary_text || "—";
  document.getElementById("hoRisk").textContent = p.risk_level || "—";
  document.getElementById("hoCorr").textContent = (p.correlation_ids || []).join(", ") || "—";
  document.getElementById("hoSession").textContent = p.session_id || "—";
  document.getElementById("hoNext").textContent = p.suggested_next_action || "—";
  document.getElementById("hoSafety").textContent = p.safety_note || "—";
  document.getElementById("handoff").classList.add("show");
}

async function startCall() {
  startBtn.disabled = true;
  setStatus("requesting token…");
  let info;
  try {
    const res = await fetch("/token");
    info = await res.json();
  } catch (e) {
    setStatus("token request failed");
    startBtn.disabled = false;
    return;
  }
  roomNameEl.textContent = info.room;
  identityEl.textContent = info.identity;

  room = new Room({ adaptiveStream: true, dynacast: true });

  room
    .on(RoomEvent.Connected, () => setStatus(`connected: ${info.room}`, true))
    .on(RoomEvent.Disconnected, () => setStatus("disconnected"))
    .on(RoomEvent.TrackSubscribed, (track, pub) => {
      if (track.kind === Track.Kind.Audio) {
        // ONE element PER track. The agent publishes TWO audio tracks when the
        // thinking SFX is on (the TTS voice + a separate "background_audio"
        // track — BackgroundAudioPlayer publishes its own track, it does not
        // mix into the voice). livekit-client's attach(el) removes any other
        // audio track from the element's MediaStream, so attaching both to a
        // single element makes the LAST one replace the voice → silent call.
        const el = track.attach();
        el.dataset.trackSid = pub?.trackSid || "";
        agentAudioBox.appendChild(el);
      }
    })
    .on(RoomEvent.TrackUnsubscribed, (track) => {
      track.detach().forEach((el) => el.remove());
    })
    .on(RoomEvent.TranscriptionReceived, (segs, participant) => {
      // Render ONLY the user's STT here. Agent text comes via the "agent_answer"
      // data channel (the FULL grounded answer + citations) — TTS speaks a short
      // localized version, so we must not render LiveKit's agent transcription.
      if (participant && !participant.isLocal) return;
      for (const s of segs) {
        upsertBubble(s.id, "user", s.text, s.final);
      }
    })
    .on(RoomEvent.DataReceived, (payload, _participant, _kind, topic) => {
      let data;
      try {
        data = JSON.parse(new TextDecoder().decode(payload));
      } catch (e) {
        console.error("bad data message", e);
        return;
      }
      if (topic === "handoff") showHandoff(data);
      else if (topic === "agent_answer") addAgentBubble(data);
      else if (topic === "trace") addTraceCard(data);
    });

  try {
    await room.connect(info.url, info.token);
    await room.localParticipant.setMicrophoneEnabled(true);
    setStatus(`live: ${info.room}`, true);
    stopBtn.disabled = false;
  } catch (e) {
    setStatus("connect failed: " + e.message);
    startBtn.disabled = false;
  }
}

async function endCall() {
  stopBtn.disabled = true;
  if (room) {
    await room.disconnect();
    room = null;
  }
  agentAudioBox.replaceChildren();
  setStatus("idle");
  startBtn.disabled = false;
}

startBtn.addEventListener("click", startCall);
stopBtn.addEventListener("click", endCall);
