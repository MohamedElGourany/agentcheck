"""Reads what an agent did from the requests it sent and the answers it got.

This is the only module that knows the Messages API. It takes data as it comes, because a cassette may also hold
answers from other services.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from .body import Body
from .cassette import Interaction


@dataclass(eq=False)
class ToolCall:
    """A tool the model asked for. `result` is what the agent sent back, or None if it sent nothing."""

    name: str
    input: dict[str, Any]
    id: str
    turn: int
    result: str | None = None
    failed: bool = False


@dataclass(eq=False)
class Turn:
    """One answer from the model."""

    number: int
    prompt: str
    """What the user or the program said since the answer before. Tool results are under `calls`."""
    text: str
    calls: list[ToolCall]
    stop_reason: str
    input_tokens: int
    """All input, including what was read from the cache or written to it."""
    output_tokens: int


@dataclass(eq=False)
class Other:
    """A request that got no answer from a model: an error, or a call to something else."""

    label: str


Step = Turn | ToolCall | Other


@dataclass
class Run:
    """Everything that happened, in order."""

    entries: list[Turn | Other] = field(default_factory=list)

    @property
    def turns(self) -> list[Turn]:
        return [entry for entry in self.entries if isinstance(entry, Turn)]


def read_run(interactions: Sequence[Interaction]) -> Run:
    run = Run()
    calls: dict[str, ToolCall] = {}
    for interaction in list(interactions):
        _collect_results(interaction, calls)
        message = _read_message(interaction.body) if interaction.status < 400 else None
        if message is None:
            run.entries.append(Other(_label(interaction)))
            continue
        turn = _read_turn(len(run.turns) + 1, message, interaction)
        calls |= {call.id: call for call in turn.calls}
        _collect_blocks(message.get("content"), calls)  # Tools that the API runs itself answer in the same turn.
        run.entries.append(turn)
    return run


def _read_message(body: Body | None) -> dict[str, Any] | None:
    if body and body.kind == "json" and isinstance(body.value, dict) and body.value.get("type") == "message":
        return body.value
    if body and body.kind == "events":
        return _join_events([event["data"] for event in body.value if isinstance(event.get("data"), dict)])
    return None


def _join_events(events: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Puts a streamed message back together."""
    message: dict[str, Any] | None = None
    blocks: dict[int, dict[str, Any]] = {}
    partial: dict[int, str] = {}
    for event in events:
        kind, index = event.get("type"), event.get("index", 0)
        if kind == "message_start":
            message = dict(event["message"])
        elif message is None:
            return None
        elif kind == "content_block_start":
            blocks[index] = dict(event["content_block"])
        elif kind == "content_block_delta" and index in blocks:
            delta = event["delta"]
            if delta.get("type") == "text_delta":
                blocks[index]["text"] = blocks[index].get("text", "") + delta["text"]
            elif delta.get("type") == "input_json_delta":
                partial[index] = partial.get(index, "") + delta["partial_json"]
        elif kind == "message_delta":
            message |= event["delta"]
            usage = {name: value for name, value in event.get("usage", {}).items() if value is not None}
            message["usage"] = {**message.get("usage", {}), **usage}
        elif kind == "error":
            message["stop_reason"] = f"error: {event.get('error', {}).get('message', 'unknown')}"
    if message is None:
        return None
    for index, text in partial.items():
        if text:
            try:
                blocks[index]["input"] = json.loads(text)
            except ValueError:
                blocks[index]["input"] = {"(incomplete)": text}
    message["content"] = [blocks[index] for index in sorted(blocks)]
    return message


def _read_turn(number: int, message: dict[str, Any], interaction: Interaction) -> Turn:
    blocks = [block for block in message.get("content") or [] if isinstance(block, dict)]
    usage = message.get("usage") or {}
    cached = ("cache_creation_input_tokens", "cache_read_input_tokens")
    return Turn(
        number=number,
        prompt=_read_prompt(interaction),
        text="\n".join(block["text"] for block in blocks if block.get("type") == "text"),
        calls=[
            ToolCall(block["name"], block.get("input") or {}, block["id"], number)
            for block in blocks
            if str(block.get("type")).endswith("tool_use")
        ],
        stop_reason=message.get("stop_reason") or "",
        input_tokens=sum(usage.get(name) or 0 for name in ("input_tokens", *cached)),
        output_tokens=usage.get("output_tokens") or 0,
    )


def _messages(interaction: Interaction) -> list[dict[str, Any]]:
    body = interaction.request.body
    if body and body.kind == "json" and isinstance(body.value, dict):
        messages = body.value.get("messages")
        if isinstance(messages, list):
            return [message for message in messages if isinstance(message, dict)]
    return []


def _read_prompt(interaction: Interaction) -> str:
    """The text in the messages after the last answer."""
    texts: list[str] = []
    for message in reversed(_messages(interaction)):
        if message.get("role") == "assistant":
            break
        texts.insert(0, _text(message.get("content")))
    return "\n".join(text for text in texts if text)


def _collect_results(interaction: Interaction, calls: dict[str, ToolCall]) -> None:
    for message in _messages(interaction):
        if message.get("role") == "user":
            _collect_blocks(message.get("content"), calls)


def _collect_blocks(content: Any, calls: dict[str, ToolCall]) -> None:
    for block in content if isinstance(content, list) else []:
        call = calls.get(block.get("tool_use_id", "")) if isinstance(block, dict) else None
        if call:
            result = block.get("content")
            call.result = _text(result) or json.dumps(result, ensure_ascii=False) if result else ""
            call.failed = bool(block.get("is_error"))


def _text(content: Any) -> str:
    """The text in a message, with a word in brackets for each block of another kind."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts = []
    for block in content:
        kind = block.get("type") if isinstance(block, dict) else None
        if kind == "text":
            parts.append(block["text"])
        elif kind and "tool_result" not in kind:
            parts.append(f"[{kind}]")
    return "\n".join(parts)


def _label(interaction: Interaction) -> str:
    request, body = interaction.request, interaction.body
    label = f"{request.method} {request.url} -> {interaction.status}"
    if interaction.status >= 400 and body and isinstance(body.value, dict):
        error = body.value.get("error")
        if isinstance(error, dict):
            label += f" {error.get('type', '')}: {error.get('message', '')}"
    return label
