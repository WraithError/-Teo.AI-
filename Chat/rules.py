"""Single source of truth for limits and input validation (DRY)."""
import re
import time
from collections import deque
from typing import Any, Callable

NAME_MIN = 2
NAME_MAX = 20
TEXT_MAX = 500
FRAME_MAX = 4096        # bytes accepted per incoming frame
MAX_USERS = 100
RATE_COUNT = 5          # max frames ...
RATE_WINDOW = 3.0       # ... per this many seconds, per connection
SEND_TIMEOUT = 5.0      # a client that cannot receive within this is dropped

_NAME_RE = re.compile(r"[\w\-. ]+")  # letters/digits (any language), _ - . and space


class ChatError(Exception):
    """Expected, user-facing failure: a machine code plus a human message."""

    def __init__(self, code: str, message: str) -> None:  # time: O(1), space: O(1)
        super().__init__(message)
        self.code = code
        self.message = message


def clean_name(raw: Any) -> str:  # time: O(L), space: O(L)  (L = input length)
    """Return a valid display name or raise ChatError."""
    if not isinstance(raw, str):
        raise ChatError("bad_name", "Name must be text.")
    name = raw.strip()
    if not NAME_MIN <= len(name) <= NAME_MAX:
        raise ChatError("bad_name", f"Name must be {NAME_MIN}-{NAME_MAX} characters.")
    if not _NAME_RE.fullmatch(name) or not any(c.isalnum() for c in name):
        raise ChatError("bad_name", "Use letters, digits, spaces, '-', '_' or '.' only.")
    return name


def clean_text(raw: Any) -> str:  # time: O(L), space: O(L)  (L = input length)
    """Return a valid message body or raise ChatError."""
    if not isinstance(raw, str):
        raise ChatError("bad_text", "Message must be text.")
    text = raw.strip()
    if not text:
        raise ChatError("empty", "Message is empty.")
    if len(text) > TEXT_MAX:
        raise ChatError("too_long", f"Message is longer than {TEXT_MAX} characters.")
    return text


class RateLimiter:
    """Sliding-window limiter: at most `count` hits per `window` seconds."""

    def __init__(
        self,
        count: int = RATE_COUNT,
        window: float = RATE_WINDOW,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:  # time: O(1), space: O(1)
        if count < 1 or window <= 0:
            raise ValueError("count must be >= 1 and window must be > 0")
        self._count = count
        self._window = window
        self._clock = clock
        self._hits: deque[float] = deque()

    def allow(self) -> bool:  # time: O(1) (queue never exceeds count), space: O(1)
        now = self._clock()
        while self._hits and now - self._hits[0] >= self._window:
            self._hits.popleft()
        if len(self._hits) >= self._count:
            return False
        self._hits.append(now)
        return True
