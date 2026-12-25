"""Shows a run as a conversation, for failure messages and for `agentcheck show`."""

import json
from collections.abc import Mapping, Sequence

from .run import Other, Step, ToolCall, Turn

SHORT = 200


def render(entries: Sequence[Turn | Other], marks: Mapping[Step, str] | None = None, full: bool = False) -> str:
    """One line for each step. Marked steps get an arrow and a remark. Long texts are cut unless `full` is set."""
    lines = []
    marks = marks or {}

    def add(label: str, text: str, step: Step | None = None, number: str = "") -> None:
        first, *rest = (text if full else _cut(text)).split("\n")
        mark = marks.get(step) if step else None
        remark = f"   <-- {printable(mark)}" if mark else ""
        lines.append(f"{'>' if mark else ' '} {number:>2} {label:<8}{printable(first)}{remark}".rstrip())
        lines.extend(f"{'':13}{printable(line)}".rstrip() for line in rest)

    for entry in entries:
        if isinstance(entry, Other):
            add("request", entry.label, entry)
            continue
        if entry.prompt:
            add("user", entry.prompt)
        number = str(entry.number)
        if entry.text or not entry.calls:
            unusual = "" if entry.stop_reason in ("end_turn", "tool_use") else f"[{entry.stop_reason}]"
            add("agent", "\n".join(part for part in (entry.text, unusual) if part), entry, number)
            number = ""
        elif entry in marks:
            add("agent", "", entry, number)
            number = ""
        for call in entry.calls:
            add("call", _signature(call), call, number)
            number = ""
            if call.result is not None:
                add("error" if call.failed else "result", call.result)
    turns = [entry for entry in entries if isinstance(entry, Turn)]
    tokens_in, tokens_out = sum(turn.input_tokens for turn in turns), sum(turn.output_tokens for turn in turns)
    lines.append(f"     total   {count(len(turns), 'turn')}, {tokens_in:,} tokens in, {tokens_out:,} out")
    return "\n".join(lines)


def count(number: int, noun: str) -> str:
    return f"{number} {noun}{'' if number == 1 else 's'}"


def printable(text: str) -> str:
    """Escapes control characters. Text from a model or a web page must not be able to steer the terminal."""
    return "".join(char if char.isprintable() else char.encode("unicode_escape").decode() for char in text)


def _signature(call: ToolCall) -> str:
    arguments = (f"{name}={json.dumps(value, ensure_ascii=False)}" for name, value in call.input.items())
    return f"{call.name}({', '.join(arguments)})"


def _cut(text: str) -> str:
    return text if len(text) <= SHORT else f"{text[:SHORT]}… ({len(text) - SHORT} more characters)"
