"""Explains how a request differs from a recorded one."""

import difflib
import json
from collections.abc import Iterator, Mapping
from typing import Any

from .render import printable
from .request import Request, canonical

LONG = 160
MAX_CHANGES = 12


def changes(recorded: Request, sent: Request) -> list[tuple[str, list[str]]]:
    """The places where two requests differ, each with lines that start with `-` (recorded) or `+` (sent)."""
    return list(_walk("", _parts(recorded), _parts(sent)))


def explain(recorded: Request, sent: Request) -> str:
    found = changes(recorded, sent)
    lines = []
    for place, difference in found[:MAX_CHANGES]:
        lines += [f"  {place}", *(f"    {line}" for line in difference)]
    if len(found) > MAX_CHANGES:
        lines.append(f"  and {len(found) - MAX_CHANGES} more")
    return "\n".join(lines)


def _parts(request: Request) -> dict[str, Any]:
    parts: dict[str, Any] = {"method": request.method, "url": request.url}
    parts |= {f"header {name}": value for name, value in request.headers.items()}
    if request.body is None:
        return parts
    if request.body.kind == "json" and isinstance(request.body.value, dict):
        return parts | request.body.value
    return parts | {f"body ({request.body.kind})": request.body.value}


def _walk(place: str, old: Any, new: Any) -> Iterator[tuple[str, list[str]]]:
    if canonical(old) == canonical(new):
        return
    if isinstance(old, Mapping) and isinstance(new, Mapping):
        for name in [*old, *(name for name in new if name not in old)]:
            inner = f"{place}.{name}" if place else name
            if name not in new:
                yield inner, [f"- {_short(old[name])}"]
            elif name not in old:
                yield inner, [f"+ {_short(new[name])}"]
            else:
                yield from _walk(inner, old[name], new[name])
    elif isinstance(old, list) and isinstance(new, list):
        yield from _walk_lists(place, old, new)
    elif isinstance(old, str) and isinstance(new, str):
        yield place, _compare_texts(old, new)
    else:
        yield place, [f"- {_short(old)}", f"+ {_short(new)}"]


def _walk_lists(place: str, old: list[Any], new: list[Any]) -> Iterator[tuple[str, list[str]]]:
    matcher = difflib.SequenceMatcher(None, [canonical(i) for i in old], [canonical(i) for i in new], autojunk=False)
    for kind, old_at, old_end, new_at, new_end in matcher.get_opcodes():
        if kind == "equal":
            continue
        both = min(old_end - old_at, new_end - new_at)
        for step in range(both):
            yield from _walk(f"{place}[{new_at + step}]", old[old_at + step], new[new_at + step])
        for index in range(old_at + both, old_end):
            yield f"{place}[{index}]", [f"- {_short(old[index])}"]
        for index in range(new_at + both, new_end):
            yield f"{place}[{index}]", [f"+ {_short(new[index])}"]


def _compare_texts(old: str, new: str) -> list[str]:
    if "\n" not in old and "\n" not in new:
        return _compare_lines(old, new)
    found = []
    old_lines, new_lines = old.split("\n"), new.split("\n")
    matcher = difflib.SequenceMatcher(None, old_lines, new_lines, autojunk=False)
    for kind, old_at, old_end, new_at, new_end in matcher.get_opcodes():
        if kind == "equal":
            continue
        if old_end - old_at == new_end - new_at:
            for before, after in zip(old_lines[old_at:old_end], new_lines[new_at:new_end], strict=True):
                found += _compare_lines(before, after)
        else:
            found += [f"- {_clip(line)}" for line in old_lines[old_at:old_end]]
            found += [f"+ {_clip(line)}" for line in new_lines[new_at:new_end]]
    return found


def _compare_lines(old: str, new: str) -> list[str]:
    """Two versions of one line. If they are long, only the part around the change."""
    if max(len(old), len(new)) > LONG:
        start = _shared(old, new)
        end = _shared(old[start:][::-1], new[start:][::-1])
        old, new = (_window(text, start, len(text) - end) for text in (old, new))
    return [f"- {printable(old)}", f"+ {printable(new)}"]


def _shared(old: str, new: str) -> int:
    """How many characters two texts have in common at the start."""
    return next((at for at, (a, b) in enumerate(zip(old, new, strict=False)) if a != b), min(len(old), len(new)))


def _window(text: str, start: int, end: int) -> str:
    start, end = max(0, start - 40), min(len(text), end + 40)
    return ("…" if start else "") + _clip(text[start:end]) + ("…" if end < len(text) else "")


def _short(value: Any) -> str:
    return _clip(json.dumps(value, ensure_ascii=False))


def _clip(text: str) -> str:
    return printable(text if len(text) <= LONG else f"{text[:LONG]}… ({len(text) - LONG} more characters)")
