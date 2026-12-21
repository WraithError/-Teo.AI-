"""Tracks who is connected and delivers events to everyone. No chat rules here (SRP)."""
import asyncio
import contextlib

from fastapi import WebSocket

import rules


class ChatHub:
    def __init__(self, max_users: int = rules.MAX_USERS) -> None:  # time: O(1), space: O(1)
        if max_users < 1:
            raise ValueError("max_users must be >= 1")
        self._max_users = max_users
        self._clients: dict[str, tuple[str, WebSocket]] = {}  # casefolded name -> (name, socket)

    def join(self, name: str, ws: WebSocket) -> None:  # time: O(L), space: O(1)
        """Register a user. Synchronous on purpose: check + insert can never interleave."""
        key = name.casefold()
        if key in self._clients:
            raise rules.ChatError("name_taken", "That name is already in use.")
        if len(self._clients) >= self._max_users:
            raise rules.ChatError("room_full", "The room is full. Try again later.")
        self._clients[key] = (name, ws)

    def leave(self, name: str, ws: WebSocket) -> bool:  # time: O(L), space: O(1)
        """Unregister a user. Safe to call twice; returns True only if it removed them."""
        key = name.casefold()
        entry = self._clients.get(key)
        if entry is None or entry[1] is not ws:
            return False
        del self._clients[key]
        return True

    def users(self) -> list[str]:  # time: O(n log n), space: O(n)
        return sorted((name for name, _ in self._clients.values()), key=str.casefold)

    def count(self) -> int:  # time: O(1), space: O(1)
        return len(self._clients)

    async def broadcast(self, payload: dict) -> None:  # time: O(n), space: O(n)
        """Send to everyone concurrently; a failing client never blocks or breaks the rest."""
        sockets = [ws for _, ws in self._clients.values()]
        results = await asyncio.gather(*(self._send(ws, payload) for ws in sockets))
        for ws, delivered in zip(sockets, results):
            if not delivered:
                await self._close_quietly(ws)  # its own receive loop will then run leave()

    async def _send(self, ws: WebSocket, payload: dict) -> bool:  # time: O(1), space: O(1)
        try:
            await asyncio.wait_for(ws.send_json(payload), rules.SEND_TIMEOUT)
            return True
        except Exception:  # noqa: BLE001 - any failure means "undeliverable"
            return False

    async def _close_quietly(self, ws: WebSocket) -> None:  # time: O(1), space: O(1)
        with contextlib.suppress(Exception):
            await asyncio.wait_for(ws.close(), rules.SEND_TIMEOUT)
