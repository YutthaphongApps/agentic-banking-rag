"""
app/voice/ - Real-time Thai VOICE front-end for the recovery dialogue (Week 5).

ADDITIVE ONLY. This package wraps the EXISTING multi-turn recovery brain
(app.services.dialogue_service.process_recovery_turn, the same logic behind
POST /api/v1/recovery) with a LiveKit Agents voice worker. It does NOT modify
the brain, the FSM, the agent loop, the banking tools, the case store, the
guards, the PII service, the RAG service, or any existing route/schema.

Pieces:
  • config.py       - voice/LiveKit/Speech env config (separate from app.config)
  • providers.py    - swappable STT/TTS factory seam (Azure th-TH default; Typhoon TODO)
  • brain_llm.py    - custom livekit llm.LLM that calls process_recovery_turn in-process
  • handoff.py      - builds the human-handoff packet from case.summary() + sources
  • agent.py        - the LiveKit worker entrypoint (greeting, filler, barge-in, handoff)
  • token_server.py - standalone token endpoint + static web demo client
  • web/            - minimal browser client (livekit-client)
"""
