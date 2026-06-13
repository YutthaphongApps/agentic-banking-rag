# Agentic Conversational Banking — Thai Retail-Banking RAG

A **production-pattern** Retrieval-Augmented Generation (RAG) system for **Thai retail-banking
loan pre-screening** (personal loan, home loan, credit card), extended into a **stateful agentic
recovery assistant** and a **real-time Thai voice front-end**.

It retrieves from bank policy documents and generates **grounded, cited answers in Thai**, with
hard guardrails (no approve/deny decisions, prompt-injection resistance, PII redaction) designed
for a regulated banking context (**PDPA / Bank of Thailand alignment**).

> Built as a hands-on reference architecture by **[appmlai](https://appmlai.com)**. It runs against
> Azure OpenAI + Azure AI Search and is engineered for **security, compliance, and scalability** —
> not a toy demo. All secrets are supplied at runtime; **no credentials live in this repo.**

> **Scope note (read me):** This repo implements the **application core** — RAG, the agentic
> recovery brain, the Thai voice front-end, and a fully keyless Kubernetes deployment. The
> **edge, caching, and HA tiers** described under *Production Reference Architecture* are the
> target production topology this design is built for; items are marked **[implemented]** or
> **[reference]** so nothing is overclaimed.

---

## Why this repo is worth reading

A deliberate, layer-by-layer build that shows **how I think as a Solution Architect** — not just
that the happy path works.

| Theme | What's demonstrated |
|---|---|
| **Grounded RAG** | Hybrid retrieval (vector + keyword + semantic rerank) with a vector-only fallback, a confidence gate that *refuses* out-of-scope queries, and a Thai persona prompt with hard guardrails. |
| **Security maturity** | A 5-phase evolution: `kubectl` secrets -> Azure **Key Vault + Workload Identity** -> **fully keyless RBAC** (no API key in etcd, Key Vault, or env). |
| **Compliance (PDPA / BoT)** | PII detection & redaction *before* retrieval; no raw PII or secrets at rest; correlation-ID audit trail per case; explicit human handoff for identity-verification steps. |
| **Infrastructure as Code** | Terraform (`azurerm`) provisions ACR + AKS + Key Vault + federated Workload Identity + scoped role assignments. Tear down to \$0, rebuild identically with one `apply`. |
| **Kubernetes progression** | Local **kind** -> **AKS** -> Key Vault/WI -> keyless -> **production ingress + TLS (Let's Encrypt) + HPA + PodDisruptionBudget**. Four coexisting, documented variants. |
| **Agentic tool-calling** | A hand-written **ReAct loop** (deliberately *not* a framework) with masked-by-construction mock banking tools, **IDOR prevention** (server overwrites the model's `customer_id`), and cap-to-escalate safety. |
| **Real-time voice** | A spoken **Thai** front-end on LiveKit Agents wrapping the same dialogue brain in-process, with barge-in, a deterministic Thai TTS number verbalizer, and a non-secret handoff packet. |
| **Observability** | Per-request correlation IDs, structured logging, `/health` + `/ready` probes, request-timing headers. |

---

## Application architecture

```mermaid
flowchart LR
    Q["User query (Thai)"] --> EMB["Embed query"]
    EMB --> HS["Hybrid search<br/>vector + keyword + semantic rerank"]
    HS --> CTX["Build grounded context"]
    CTX --> LLM["LLM<br/>Thai banking persona + guardrails"]
    LLM --> ANS["Grounded answer<br/>+ [Source: file] citations<br/>+ Thai disclaimer"]

    subgraph Azure
        AOAI["Azure OpenAI<br/>chat + embeddings"]
        AISEARCH["Azure AI Search<br/>HNSW vector + semantic"]
    end
    EMB -. embeddings .-> AOAI
    HS -. query .-> AISEARCH
    LLM -. completion .-> AOAI
```

On top of the stateless `/api/v1/chat` endpoint, the repo adds:

- **`/api/v1/recovery`** — a multi-turn, session-aware dialogue driven by a deterministic
  finite-state machine (`GREETING -> IDENTIFY_INTENT -> GATHER_CONTEXT -> SCREEN -> RECOMMEND_SOP ->
  {RESOLVED | ESCALATE}`), with an agentic **hand-written ReAct** tool loop inside `RECOMMEND_SOP`.
- **Voice front-end** (`app/voice/`) — Azure th-TH STT/TTS + LiveKit Agents wrapping the recovery
  brain in-process.

### Why deterministic FSM + hand-written ReAct

Regulators require **auditable, reproducible** paths. The FSM owns the conversation flow as pure,
unit-tested functions, so every transition is traceable and replayable. The ReAct loop is scoped
**only** to tool execution, where flexibility is actually needed — and it is hand-written (not a
framework) so every reasoning/acting step is explicit, inspectable, and testable.

---

## Production Reference Architecture (target topology)

The application core above is designed to sit inside a hardened, scalable production topology.
This is the **Senior-SA view** of the full system — the trust boundaries, edge controls, and HA
tiers a regulated deployment needs.

```
                         Internet / users  [untrusted]
                                  |
   +-------------------- Public edge / DMZ ----------------------+
   |  CDN  +  WAF (OWASP, DDoS, bot)        [reference]          |
   |  L7 Load balancer / Ingress + TLS      [implemented: AKS]   |
   +----------------------------+-------------------------------+
                                |  public -> private boundary
   +-------------------- Private network (VNet) -----------------+
   |  FastAPI service on AKS - stateless, HPA, PDB  [implemented]|
   |        |                  |                  |             |
   |   Redis cache       Azure AI Search      Case / audit DB   |
   |   [reference]       (vector) [impl.]     (ACID) [reference] |
   +----------------------------+-------------------------------+
                                |  private link
                 Core banking / on-prem  (VPN / ExpressRoute)  [reference]

   Cross-cutting: keyless RBAC . Key Vault . audit (BYOC) .
                  logging / metrics / tracing . data residency
```

| Layer | Role | Status |
|---|---|---|
| **CDN** | Cache + serve static assets close to the user; absorb edge traffic | reference |
| **WAF / firewall** | L7 filtering — OWASP Top 10, SQLi/XSS, DDoS, bot mitigation; file-upload sanitization | reference |
| **Load balancer / Ingress** | TLS termination, routing, rate limiting; spreads traffic across pods | **implemented** (AKS ingress + Let's Encrypt TLS) |
| **API tier** | Stateless FastAPI pods — horizontally scalable behind HPA + PodDisruptionBudget | **implemented** |
| **Redis cache** | Cache embeddings, retrieval results, and session lookups to cut latency and Azure OpenAI / Search spend | reference |
| **Vector store** | Azure AI Search (HNSW vector + semantic) — the retrieval "database" | **implemented** |
| **Case / audit DB** | ACID-compliant store (e.g., PostgreSQL) for session state, case records, and the audit trail | reference (in-repo `case_store` abstraction) |
| **Observability** | Correlation IDs, structured logs, health/readiness probes, timing headers; export to metrics/tracing backend | **implemented** (app) / reference (backend) |

---

## Data, consistency & scalability

- **Stateless API -> horizontal scale.** The FastAPI tier holds no session affinity, so it scales
  out behind HPA; cluster-autoscaler adds nodes when HPA needs them.
- **ACID where it matters, eventual where it's fine.** Conversation/case state and the audit trail
  belong in an **ACID** store (atomic writes, consistent reads