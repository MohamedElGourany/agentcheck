"""The cassette file: a YAML recording of the requests one test made, and the answers."""

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import yaml

from .body import KINDS, Body
from .request import Request, canonical

VERSION = 1


class CassetteError(Exception):
    """A cassette that cannot be read."""


@dataclass(frozen=True)
class Interaction:
    request: Request
    status: int
    headers: Mapping[str, str]
    body: Body | None


@dataclass
class Cassette:
    interactions: list[Interaction] = field(default_factory=list)
    test: str = ""
    recorded: str = ""
    note: str = ""

    def save(self, path: Path) -> None:
        """Writes the whole file or nothing."""
        text = dump(self)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{os.getpid()}")
        try:
            temporary.write_text(text, encoding="utf-8", newline="\n")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def is_cassette(path: Path) -> bool:
    with open(path, encoding="utf-8", errors="replace") as file:
        return any(file.readline().startswith("agentcheck:") for _ in range(5))


def dump(cassette: Cassette) -> str:
    content: dict[str, Any] = {"agentcheck": VERSION}
    if cassette.note:
        content["note"] = cassette.note
    content["test"] = cassette.test
    content["recorded"] = cassette.recorded or date.today().isoformat()
    requests = [interaction.request for interaction in cassette.interactions]
    content["interactions"] = [
        {"request": _pack_request(requests, index), "response": _pack_response(interaction)}
        for index, interaction in enumerate(cassette.interactions)
    ]
    text: str = yaml.dump(content, Dumper=_Dumper, sort_keys=False, allow_unicode=True, width=float("inf"))
    return "# Recorded by agentcheck. Read it as a conversation with: agentcheck show <this file>\n" + text


def load(path: Path) -> Cassette:
    try:
        content = yaml.load(path.read_text(encoding="utf-8"), Loader=_Loader)
        if not isinstance(content, dict) or "agentcheck" not in content:
            raise CassetteError("it is not an agentcheck cassette")
        if content["agentcheck"] != VERSION:
            raise CassetteError(f"it has format {content['agentcheck']}, and this version reads format {VERSION}")
        interactions: list[Interaction] = []
        for item in content["interactions"]:
            request = _unpack_request(item["request"], [interaction.request for interaction in interactions])
            response = item["response"]
            interactions.append(
                Interaction(request, int(response["status"]), response.get("headers", {}), _unpack_body(response))
            )
    except CassetteError as error:
        raise CassetteError(f"Cannot read {path}: {error}.") from None
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as error:
        raise CassetteError(f"Cannot read {path}: {error}") from error
    except (KeyError, TypeError, ValueError, IndexError, AttributeError) as error:
        raise CassetteError(f"Cannot read {path}: it was changed by hand or damaged ({error!r}).") from error
    return Cassette(
        interactions, str(content.get("test", "")), str(content.get("recorded", "")), str(content.get("note", ""))
    )


# An agent sends the whole conversation again on every turn. Written out in full, a cassette would grow with the
# square of the conversation, and changing one word of the system prompt would show up in every request. So a
# request that builds on an earlier one says which, how many of its messages it keeps, and what is new.


def _pack_request(requests: Sequence[Request], index: int) -> dict[str, Any]:
    request = requests[index]
    base = _find_base(requests, index)
    if base is not None:
        earlier, kept = base
        before, now = _conversation(requests[earlier]), _conversation(request)
        assert before is not None and now is not None
        changed = {
            name: value
            for name, value in now.items()
            if name != "messages" and (name not in before or canonical(before[name]) != canonical(value))
        }
        if new := now["messages"][kept:]:
            changed["messages"] = new
        packed: dict[str, Any] = {"continues": earlier + 1, "messages_kept": kept}
        return {**packed, "json": changed} if changed else packed
    packed = {"method": request.method, "url": request.url}
    if request.headers:
        packed["headers"] = dict(request.headers)
    return {**packed, **_pack_body(request.body)}


def _find_base(requests: Sequence[Request], index: int) -> tuple[int, int] | None:
    """The earlier request that shares the most messages with this one, and how many."""
    request = requests[index]
    now = _conversation(request)
    if now is None:
        return None
    best = None
    for earlier in range(index):
        before = _conversation(requests[earlier])
        if before is None or not before.keys() <= now.keys():
            continue
        if any(getattr(requests[earlier], part) != getattr(request, part) for part in ("method", "url", "headers")):
            continue
        kept = _shared(before["messages"], now["messages"])
        same_setup = any(name in before and before[name] == now[name] for name in ("system", "tools"))
        if (kept or same_setup) and (best is None or kept >= best[1]):
            best = earlier, kept
    return best


def _conversation(request: Request) -> dict[str, Any] | None:
    body = request.body
    if body and body.kind == "json" and isinstance(body.value, dict) and isinstance(body.value.get("messages"), list):
        return body.value
    return None


def _shared(before: Sequence[Any], now: Sequence[Any]) -> int:
    count = 0
    for old, new in zip(before, now, strict=False):
        if canonical(old) != canonical(new):
            break
        count += 1
    return count


def _unpack_request(packed: dict[str, Any], earlier: Sequence[Request]) -> Request:
    if "continues" not in packed:
        return Request(packed["method"], packed["url"], packed.get("headers", {}), _unpack_body(packed))
    number, kept = packed["continues"], packed["messages_kept"]
    if not 1 <= number <= len(earlier):
        raise ValueError(f"continues: {number}")
    base = earlier[number - 1]
    before = _conversation(base)
    if before is None or not 0 <= kept <= len(before["messages"]):
        raise ValueError(f"messages_kept: {kept}")
    changed = packed.get("json", {})
    messages = [*before["messages"][:kept], *changed.get("messages", [])]
    return Request(base.method, base.url, base.headers, Body("json", {**before, **changed, "messages": messages}))


def _pack_response(interaction: Interaction) -> dict[str, Any]:
    packed: dict[str, Any] = {"status": interaction.status}
    if interaction.headers:
        packed["headers"] = dict(interaction.headers)
    return {**packed, **_pack_body(interaction.body)}


def _pack_body(body: Body | None) -> dict[str, Any]:
    if body is None:
        return {}
    return {body.kind: [_pack_event(event) for event in body.value] if body.kind == "events" else body.value}


def _unpack_body(packed: dict[str, Any]) -> Body | None:
    for kind in KINDS:
        if kind in packed:
            value = packed[kind]
            return Body(kind, [_unpack_event(event) for event in value] if kind == "events" else value)
    return None


# Each event takes one line. The Messages API names an event twice, before the data and as the `type` in it. Then the
# data alone is enough. The long form has no `type`, so the two cannot be confused.


def _pack_event(event: dict[str, Any]) -> dict[str, Any]:
    data = event.get("data")
    if isinstance(data, dict) and "event" in event and data.get("type") == event["event"]:
        return _OneLine(data)
    return _OneLine(event)


def _unpack_event(packed: dict[str, Any]) -> dict[str, Any]:
    return {"event": packed["type"], "data": packed} if "type" in packed else packed


class _OneLine(dict[str, Any]):
    """A dict that is written on one line."""


class _Dumper(yaml.SafeDumper):
    def ignore_aliases(self, data: Any) -> bool:
        return True

    def increase_indent(self, flow: bool = False, indentless: bool = False) -> None:
        super().increase_indent(flow, False)


def _write_text(dumper: yaml.SafeDumper, text: str) -> yaml.Node:
    """Text with line breaks is written as lines. PyYAML picks quotes itself if that would lose something."""
    style = "|" if "\n" in text else None
    if any(mark in text for mark in "\x85\u2028\u2029"):
        style = '"'  # YAML counts these as line breaks too, and would fold them.
    return dumper.represent_scalar("tag:yaml.org,2002:str", text, style=style)


_Dumper.add_representer(str, _write_text)
_Dumper.add_representer(_OneLine, lambda dumper, data: dumper.represent_mapping("tag:yaml.org,2002:map", data, True))

# The version written in C is several times faster, but is not part of every build of PyYAML.
_Loader: Any = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
