import json
import socket
import threading
import time

import pytest
import uvicorn
from websockets.sync.client import connect
from starlette.testclient import TestClient

import rules
from main import app, hub


@pytest.fixture()
def client():  # time: O(1), space: O(1)
    with TestClient(app) as c:
        yield c
    assert hub.count() == 0, "a test leaked a connection"




def test_welcome_and_presence(client):  # time: O(1), space: O(1)
    with client.websocket_connect("/ws?username=Alice") as ws:
        assert ws.receive_json()["type"] == "welcome"
        presence = ws.receive_json()
        assert presence["users"] == ["Alice"]


def test_message_reaches_everyone(client):  # time: O(1), space: O(1)
    with client.websocket_connect("/ws?username=Alice") as a:
        a.receive_json(); a.receive_json()
        with client.websocket_connect("/ws?username=Bob") as b:
            b.receive_json(); b.receive_json(); a.receive_json()
            a.send_json({"type": "message", "text": "  hello  "})
            for ws in (a, b):
                ev = ws.receive_json()
                assert (ev["user"], ev["text"]) == ("Alice", "hello")


def test_duplicate_name_is_rejected_case_insensitively(client):  # time: O(1), space: O(1)
    with client.websocket_connect("/ws?username=Alice") as a:
        a.receive_json(); a.receive_json()
        with client.websocket_connect("/ws?username=aLiCe") as dup:
            err = dup.receive_json()
            assert err["code"] == "name_taken" and err["fatal"] is True


@pytest.mark.parametrize("name", ["", "a", "x" * 21, "<b>hi</b>", "..", "   "])
def test_bad_names_are_rejected(client, name):  # time: O(1), space: O(1)
    with client.websocket_connect(f"/ws?username={name}") as ws:
        assert ws.receive_json()["code"] == "bad_name"


@pytest.mark.parametrize("payload,code", [
    ('{"type":"message","text":"   "}', "empty"),
    ('{"type":"message","text":"' + "x" * 501 + '"}', "too_long"),
    ('{"type":"message","text":5}', "bad_text"),
    ("not json", "bad_json"),
    ("[" * 3000, "bad_json"),
    ('{"type":"nope"}', "bad_type"),
    ("[]", "bad_type"),
])
def test_bad_frames_get_an_error_and_session_survives(client, payload, code):  # time: O(1), space: O(1)
    with client.websocket_connect("/ws?username=Alice") as ws:
        ws.receive_json(); ws.receive_json()
        ws.send_text(payload)
        assert ws.receive_json()["code"] == code
        ws.send_json({"type": "message", "text": "still alive"})
        assert ws.receive_json()["text"] == "still alive"


def test_binary_frame_is_handled(client):  # time: O(1), space: O(1)
    with client.websocket_connect("/ws?username=Alice") as ws:
        ws.receive_json(); ws.receive_json()
        ws.send_bytes(b"\x00\x01")
        assert ws.receive_json()["code"] == "bad_frame"


def test_rate_limit(client):  # time: O(1), space: O(1)
    with client.websocket_connect("/ws?username=Alice") as ws:
        ws.receive_json(); ws.receive_json()
        for _ in range(rules.RATE_COUNT + 1):
            ws.send_json({"type": "message", "text": "spam"})
        codes = [ws.receive_json().get("code") for _ in range(rules.RATE_COUNT + 1)]
        assert codes[-1] == "rate_limited"


def test_room_full(client, monkeypatch):  # time: O(1), space: O(1)
    monkeypatch.setattr(hub, "_max_users", 1)
    with client.websocket_connect("/ws?username=Alice") as a:
        a.receive_json(); a.receive_json()
        with client.websocket_connect("/ws?username=Bob") as b:
            assert b.receive_json()["code"] == "room_full"


def test_rate_limiter_window():  # time: O(1), space: O(1)
    now = [0.0]
    lim = rules.RateLimiter(2, 10, clock=lambda: now[0])
    assert lim.allow() and lim.allow() and not lim.allow()
    now[0] = 10.0
    assert lim.allow()


def test_pages(client):  # time: O(1), space: O(1)
    assert client.get("/").status_code == 200
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/limits").json()["textMax"] == rules.TEXT_MAX
    assert client.get("/health").json()["status"] == "ok"


@pytest.fixture()
def live_url():  # time: O(1), space: O(1)
    """Real uvicorn server: the in-process TestClient cancels handlers on exit, a real server does not."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning",
                                           ws_max_size=rules.FRAME_MAX))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 5
    while not server.started:
        assert time.time() < deadline, "server did not start"
        time.sleep(0.05)
    yield f"ws://127.0.0.1:{port}/ws"
    server.should_exit = True
    thread.join(timeout=5)


def test_leave_is_announced(live_url):  # time: O(1), space: O(1)
    with connect(f"{live_url}?username=Alice", close_timeout=2) as a:
        a.recv(); a.recv()
        with connect(f"{live_url}?username=Bob", close_timeout=2) as b:
            b.recv(); b.recv(); a.recv(timeout=3)
        left = json.loads(a.recv(timeout=3))
        assert left["text"] == "Bob left" and left["users"] == ["Alice"]
