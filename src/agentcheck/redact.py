"""Keeps secrets out of cassettes."""

import base64
import copy
import re
from collections.abc import Hashable, Iterable, Mapping, Sequence
from typing import Any

from .body import Body

MASK = "[secret]"

CREDENTIAL_HEADERS = ("x-api-key", "api-key", "x-goog-api-key", "authorization", "proxy-authorization")

# Values under these names are masked, in bodies and in URLs.
SECRET_NAMES = (
    "access_token",
    "refresh_token",
    "id_token",
    "api_key",
    "apikey",
    "client_secret",
    "private_key",
    "password",
    "passwd",
    "authorization",
)
SECRET_URL_NAMES = (*SECRET_NAMES, "key", "token", "sig", "signature", "x-amz-signature", "x-amz-security-token")

_NAMES = "|".join(SECRET_NAMES)
SECRET_PATTERNS = (
    r"\bsk-[A-Za-z0-9_-]{16,}",
    r"\bgh[pousr]_[A-Za-z0-9]{30,}",
    r"\bgithub_pat_[A-Za-z0-9_]{30,}",
    r"\bxox[abeoprs]-[A-Za-z0-9-]{10,}",
    r"\bAIza[A-Za-z0-9_-]{35}",
    r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b",
    r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}",
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----",
    # The names again, for JSON that sits inside a string, as in a tool result, and for form data.
    rf'(?i)"(?:{_NAMES})"\s*:\s*"(?P<secret>(?:[^"\\]|\\.)+)',
    rf"(?i)(?:^|&)(?:{_NAMES})=(?P<secret>[^&\s]+)",
)


class Redactor:
    """Masks what the patterns match. If a pattern has a group named `secret`, only that part is masked."""

    def __init__(self, patterns: Iterable[str] = ()) -> None:
        self._patterns = [re.compile(pattern) for pattern in (*SECRET_PATTERNS, *patterns)]
        self._known: set[str] = set()

    def learn(self, headers: Mapping[str, str]) -> None:
        """Remembers the credentials a request was sent with, so that they are masked if they turn up in a body."""
        for name in CREDENTIAL_HEADERS:
            value = headers.get(name, "")
            secret = value.partition(" ")[2] or value
            if len(secret) >= 8 and secret not in self._known:
                self._known.add(secret)
                self._patterns.insert(0, re.compile(re.escape(secret)))

    def text(self, text: str) -> str:
        return self._pieces([text])[0]

    def body(self, body: Body | None) -> Body | None:
        if body is None:
            return None
        if body.kind == "events":
            return Body("events", self._events(body.value))
        if body.kind == "base64":
            # Latin-1 maps every byte to one character and back, so the patterns can search bytes as text.
            text = self.text(base64.b64decode(body.value).decode("latin-1"))
            return Body("base64", base64.b64encode(text.encode("latin-1")).decode())
        return Body(body.kind, self.value(body.value))

    def value(self, value: Any) -> Any:
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, list):
            return [self.value(item) for item in value]
        if isinstance(value, dict):
            return {
                self.text(name): MASK if isinstance(item, str) and name.lower() in SECRET_NAMES else self.value(item)
                for name, item in value.items()
            }
        return value

    def _events(self, events: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Masks a stream. A secret can be split over several events, so text at the same place in each is joined."""
        events = copy.deepcopy(events)
        places: dict[Hashable, list[tuple[Any, Any]]] = {}
        for event in events:
            data = event.get("data")
            block = data.get("index") if isinstance(data, dict) else None
            for path, holder, key in _strings(event):
                places.setdefault((block, path), []).append((holder, key))
        for holders in places.values():
            pieces = self._pieces([holder[key] for holder, key in holders])
            for (holder, key), piece in zip(holders, pieces, strict=True):
                holder[key] = piece
        masked: list[dict[str, Any]] = self.value(events)
        return masked

    def _pieces(self, pieces: list[str]) -> list[str]:
        for pattern in self._patterns:
            group = "secret" if "secret" in pattern.groupindex else 0
            spans = [match.span(group) for match in pattern.finditer("".join(pieces)) if match[group]]
            if spans:
                pieces = _mask_spans(pieces, spans)
        return pieces


def _strings(value: Any, path: tuple[Hashable, ...] = ()) -> Iterable[tuple[tuple[Hashable, ...], Any, Any]]:
    """Every string inside a value, as its path and the list or dict that holds it."""
    if not isinstance(value, dict | list):
        return
    for key, item in value.items() if isinstance(value, dict) else enumerate(value):
        if isinstance(item, str):
            yield (*path, key), value, key
        else:
            yield from _strings(item, (*path, key))


def _mask_spans(pieces: Sequence[str], spans: Sequence[tuple[int, int]]) -> list[str]:
    """Cuts spans of the joined text out of its pieces, and puts the mask in the piece where each span starts."""
    masked = []
    offset = 0
    for piece in pieces:
        end = offset + len(piece)
        text, at = "", offset
        for start, stop in spans:
            if stop <= at or start >= end:
                continue
            text += piece[at - offset : max(start, at) - offset]
            if start >= offset:
                text += MASK
            at = min(stop, end)
        masked.append(text + piece[at - offset :])
        offset = end
    return masked
