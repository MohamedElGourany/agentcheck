"""Turns HTTP bodies into something a person can read in a diff, and back into bytes."""

import base64
import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache
from typing import Any, Literal

import httpx2

Kind = Literal["json", "events", "text", "base64"]
KINDS: tuple[Kind, ...] = ("json", "events", "text", "base64")


@dataclass(frozen=True)
class Body:
    """A decoded body.

    `json` holds the parsed value. `events` holds a server-sent event stream: one dict per event, with the
    event's name under `event` and its data under `data` if it is JSON or `text` if it is not. Anything that
    would not survive those forms is kept as `text`, or as `base64` when it is not even text.
    """

    kind: Kind
    value: Any


def parse(content: bytes, content_type: str) -> Body | None:
    if not content:
        return None
    try:
        text = content.decode()
    except UnicodeDecodeError:
        return Body("base64", base64.b64encode(content).decode())
    media_type = content_type.partition(";")[0].strip().lower()
    if media_type == "text/event-stream":
        events = _parse_events(text)
        if events is not None:
            return Body("events", events)
    elif media_type.endswith("json"):
        found, value = _parse_json(text)
        if found:
            return Body("json", value)
    return Body("text", text)


def chunks(body: Body | None) -> Iterator[bytes]:
    """The body as bytes. A stream comes one event at a time, as it did from the server."""
    if body is None:
        return
    if body.kind == "json":
        yield _dump_json(body.value).encode()
    elif body.kind == "text":
        yield body.value.encode()
    elif body.kind == "base64":
        yield base64.b64decode(body.value)
    else:
        for event in body.value:
            lines = [f"event: {event['event']}"] if "event" in event else []
            data = _dump_json(event["data"]) if "data" in event else event["text"]
            lines += [f"data: {line}" for line in data.split("\n")]
            yield ("\n".join(lines) + "\n\n").encode()


def decompress(content: bytes, encoding: str) -> bytes | None:
    """Undoes gzip and the like. Returns None if this machine cannot."""
    codings = [coding.strip().lower() for coding in encoding.split(",") if coding.strip()]
    if not _known_codings().issuperset(codings):
        return None
    try:
        return httpx2.Response(200, headers={"content-encoding": encoding}, content=content).content
    except httpx2.DecodingError:
        return None


@cache
def _known_codings() -> frozenset[str]:
    """HTTPX2 silently skips codings it lacks a package for. Its default header names the ones it can undo."""
    with httpx2.Client(verify=False) as client:
        return frozenset(client.headers["accept-encoding"].replace(" ", "").split(",")) | {"identity"}


def _parse_json(text: str) -> tuple[bool, Any]:
    """Refuses JSON that would come back different, such as a number too big for a float."""
    try:
        value = json.loads(text)
        _dump_json(value).encode()
    except ValueError:
        return False, None
    return True, value


def _dump_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _parse_events(text: str) -> list[dict[str, Any]] | None:
    """Returns None for a stream that uses features the readable form cannot hold."""
    events = []
    text = re.sub(r"\r\n|\r", "\n", text)
    if not text.endswith("\n\n"):
        return None
    for block in re.split(r"\n{2,}", text.strip("\n")):
        event: dict[str, Any] = {}
        data = []
        for line in block.split("\n"):
            name, _, value = line.partition(":")
            value = value.removeprefix(" ")
            if name == "":
                continue  # A comment, sent to keep the connection open.
            if name == "event":
                event["event"] = value
            elif name == "data":
                data.append(value)
            else:
                return None
        if not data:
            if event:
                return None
            continue
        found, parsed = _parse_json("\n".join(data))
        if found:
            event["data"] = parsed
        else:
            event["text"] = "\n".join(data)
        events.append(event)
    return events
