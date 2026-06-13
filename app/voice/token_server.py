r"""
app/voice/token_server.py - Standalone token endpoint + static web demo client.

Kept SEPARATE from app/main.py (additive-only: no edits to the existing FastAPI
app). This tiny service just (a) serves the browser client and (b) mints a
short-lived LiveKit access token so the browser can join a room. The voice
worker (app/voice/agent.py) is auto-dispatched into that room.

Run:
    .\venv\Scripts\Activate.ps1
    python -m app.voice.token_server          # serves http://localhost:8080

Security note: this demo token endpoint has NO auth (per the build decision — no
auth for the demo). For anything real, gate it behind your own auth and scope
the grant to a single room.
"""
from __future__ import annotations

import logging
import secrets
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Query
from fastapi.responses import FileResponse, JSONResponse
from livekit import api

from app.voice.config import get_voice_config

logger = logging.getLogger("app.voice.token_server")

WEB_DIR = Path(__file__).parent / "web"

app = FastAPI(title="Banking RAG — Voice demo token server", docs_url=None, redoc_url=None)


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/app.js", include_in_schema=False)
def app_js() -> FileResponse:
    return FileResponse(WEB_DIR / "app.js", media_type="application/javascript")


@app.get("/token")
def token(
    room: str | None = Query(default=None, description="Room to join (== recovery session_id)"),
    identity: str | None = Query(default=None, description="Caller identity"),
) -> JSONResponse:
    """Mint a LiveKit join token. The room name becomes the recovery session_id."""
    cfg = get_voice_config()
    cfg.validate()

    room = room or f"{cfg.room_prefix}-{secrets.token_hex(4)}"
    identity = identity or f"caller-{secrets.token_hex(3)}"

    grant = api.VideoGrants(room_join=True, room=room, can_publish=True, can_subscribe=True)
    jwt = (
        api.AccessToken(cfg.livekit_api_key, cfg.livekit_api_secret)
        .with_identity(identity)
        .with_name(identity)
        .with_grants(grant)
        .to_jwt()
    )
    logger.info("issued token: room=%s identity=%s", room, identity)
    return JSONResponse(
        {"token": jwt, "url": cfg.livekit_url, "room": room, "identity": identity}
    )


def main() -> None:
    from app.observability import configure_logging

    configure_logging()
    cfg = get_voice_config()
    cfg.validate()
    logger.info("Voice demo token server on http://%s:%d (LiveKit=%s)",
                cfg.token_server_host, cfg.token_server_port, cfg.livekit_url)
    uvicorn.run(app, host=cfg.token_server_host, port=cfg.token_server_port)


if __name__ == "__main__":
    main()
