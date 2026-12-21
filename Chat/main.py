import json
import logging
import os
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

import rules
from hub import ChatHub

HOST = os.getenv("CHAT_HOST", "127.0.0.1")
PORT = int(os.getenv("CHAT_PORT", "8000"))  # invalid value -> crashes at start (fail fast)
STATIC_DIR = Path(__file__).resolve().parent / "static"
CLOSE_REJECTED = 4000   # app-level close code: "do not auto-reconnect"

log = logging.getLogger("chat")
hub = ChatHub()
app = FastAPI(title="Chatroom")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")  # missing dir -> fails at import


def _event(kind: str, **fields) -> dict:  # time: O(k), space: O(k)  (k = field count)
    return {"type": kind, "time": datetime.now(timezone.utc).isoformat(timespec="seconds"), **fields}


async def _reject(ws: WebSocket, err: rules.ChatError) -> None:  # time: O(1), space: O(1)
    with suppress(Exception):
        await ws.send_json(_event("error", code=err.code, message=err.message, fatal=True))
        await ws.close(code=CLOSE_REJECTED)


async def _handle_frame(name: str, limiter: rules.RateLimiter, raw: object) -> None:
    # time: O(L + n), space: O(L + n)  (L = frame size, n = users)
    if not limiter.allow():
        raise rules.ChatError("rate_limited", "Slow down a little.")
    if not isinstance(raw, str) or len(raw) > rules.FRAME_MAX:
        raise rules.ChatError("bad_frame", "Unsupported or oversized frame.")
    try:
        data = json.loads(raw)
    except (ValueError, RecursionError):
        raise rules.ChatError("bad_json", "Malformed message.") from None
    if not isinstance(data, dict) or data.get("type") != "message":
        raise rules.ChatError("bad_type", "Unknown message type.")
    text = rules.clean_text(data.get("text"))
    await hub.broadcast(_event("message", user=name, text=text))


async def _session(ws: WebSocket, name: str) -> None:  # time: O(frames * n), space: O(n)
    limiter = rules.RateLimiter()
    while True:
        frame = await ws.receive()
        if frame["type"] == "websocket.disconnect":
            return
        try:
            await _handle_frame(name, limiter, frame.get("text"))
        except rules.ChatError as err:  # the sender is told; the session continues
            await ws.send_json(_event("error", code=err.code, message=err.message))


@app.websocket("/ws")
async def chat_socket(ws: WebSocket, username: str = Query(default="")) -> None:
    # time: O(n) per join/leave plus _session, space: O(n)
    await ws.accept()
    try:
        name = rules.clean_name(username)
        hub.join(name, ws)
    except rules.ChatError as err:
        await _reject(ws, err)
        return
    log.info("join: %s (%d online)", name, hub.count())
    try:
        await ws.send_json(_event("welcome", name=name))
        await hub.broadcast(_event("presence", text=f"{name} joined", users=hub.users()))
        await _session(ws, name)
    except (WebSocketDisconnect, RuntimeError):
        pass  # client vanished mid-send/receive: normal
    finally:
        if hub.leave(name, ws):
            log.info("leave: %s (%d online)", name, hub.count())
            await hub.broadcast(_event("presence", text=f"{name} left", users=hub.users()))


@app.get("/limits")
async def limits() -> dict:  # time: O(1), space: O(1)
    """Lets the page use the same limits as the server (DRY)."""
    return {"nameMin": rules.NAME_MIN, "nameMax": rules.NAME_MAX, "textMax": rules.TEXT_MAX}


@app.get("/health")
async def health() -> dict:  # time: O(1), space: O(1)
    return {"status": "ok", "online": hub.count()}


@app.get("/")
async def index() -> FileResponse:  # time: O(1), space: O(1)
    return FileResponse(STATIC_DIR / "index.html")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")
    uvicorn.run(app, host=HOST, port=PORT, ws_max_size=rules.FRAME_MAX)
