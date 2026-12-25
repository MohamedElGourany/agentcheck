import random
import subprocess
from pathlib import Path
from typing import Any

import pytest

from agentcheck.body import Body, chunks, parse
from agentcheck.cassette import Cassette, CassetteError, Interaction, dump, load
from agentcheck.request import Request

TOOLS = [{"name": "find", "description": "Finds things.\nReturns a list.", "input_schema": {"type": "object"}}]


def request(messages: list[Any], **more: Any) -> Request:
    value = {"model": "m", "system": "You are\nhelpful.", "tools": TOOLS, **more, "messages": messages}
    return Request("POST", "https://api.example.com/v1/messages", {"anthropic-version": "1"}, Body("json", value))


def cassette(*requests: Request) -> Cassette:
    answer = Body("json", {"type": "message"})
    return Cassette([Interaction(item, 200, {"content-type": "application/json"}, answer) for item in requests], "t")


def round_trip(tape: Cassette, folder: Path) -> Cassette:
    tape.save(folder / "a.yaml")
    return load(folder / "a.yaml")


def test_a_conversation_is_written_once(tmp_path: Path) -> None:
    messages = [{"role": "user", "content": f"message {number}"} for number in range(5)]
    tape = cassette(*(request(messages[:length]) for length in (1, 3, 5)))
    text = dump(tape)
    assert [text.count(f"message {number}\n") for number in range(5)] == [1] * 5
    assert text.count("helpful.") == 1
    assert "continues: 2\n      messages_kept: 3\n" in text
    assert round_trip(tape, tmp_path).interactions == tape.interactions


def test_changes_between_turns_survive(tmp_path: Path) -> None:
    first, second, third = ({"role": "user", "content": word} for word in ("one", "two", "three"))
    requests = [
        request([first, second]),
        request([first, third]),  # A changed message.
        request([first, second], tool_choice={"type": "any"}),  # A new setting.
        request([first, second]),  # The setting is gone again.
        request([first, second]),  # A plain retry.
        request([third]),  # Another conversation with the same setup.
        request([third], system="Other", tools=[]),
        request([{"role": "user", "content": 1}]),
        request([{"role": "user", "content": True}]),  # Equal in Python, but not in JSON.
        Request("GET", "https://example.com/", {}, None),
        Request("POST", "https://example.com/", {}, Body("text", "plain")),
    ]
    assert round_trip(cassette(*requests), tmp_path).interactions == cassette(*requests).interactions


def test_events_take_one_line_each(tmp_path: Path) -> None:
    events = [
        {"event": "ping", "data": {"type": "ping", "text": "a\nb"}},  # Named twice, so written once.
        {"event": "ping", "data": {"type": "pong"}},
        {"data": {"type": "ping"}},
        {"event": "ping", "data": {"text": "x", "data": 1}},
        {"event": "ping", "data": ["type"]},
        {"text": "[DONE]"},
    ]
    tape = Cassette([Interaction(request([]), 200, {}, Body("events", events))])
    assert round_trip(tape, tmp_path).interactions == tape.interactions
    assert '- {type: ping, text: "a\\nb"}\n' in dump(tape)
    assert dump(tape).endswith("- {text: '[DONE]'}\n")


def test_a_changed_prompt_is_a_small_git_diff(tmp_path: Path) -> None:
    messages = [{"role": "user", "content": f"message {number}"} for number in range(7)]
    prompt = "You sort mail.\nBe brief.\nNever guess."
    for name, system in (("old.yaml", prompt), ("new.yaml", prompt.replace("brief", "kind"))):
        cassette(*(request(messages[:n], system=system) for n in (1, 3, 5, 7))).save(tmp_path / name)
    result = subprocess.run(
        ["git", "diff", "--no-index", "-U0", "old.yaml", "new.yaml"], cwd=tmp_path, capture_output=True, text=True
    )
    changed = [line for line in result.stdout.splitlines() if line[0] in "+-" and line[:3] not in ("+++", "---")]
    assert [line.replace(" ", "") for line in changed] == ["-Bebrief.", "+Bekind."]


def test_any_text_survives(tmp_path: Path) -> None:
    """YAML has many special cases, so this tries a few thousand odd strings."""
    chance = random.Random(1)
    letters = [
        "\n",
        "\n",
        " ",
        " ",
        "\t",
        "\r",
        "\x00",
        "\x1b",
        "\x7f",
        "\x85",
        "\u2028",
        "\ufeff",
        "é",
        "🎈",
        "a",
        "-",
    ]
    letters += [
        ":",
        "#",
        "|",
        ">",
        "'",
        '"',
        "\\",
        "{",
        "[",
        "&",
        "*",
        "!",
        "%",
        "@",
        "`",
        "~",
        "=",
        "1",
        ".",
        "0",
        "e",
    ]
    odd = [
        "yes",
        "no",
        "null",
        "~",
        "1",
        "1.0",
        "1e5",
        "0x1",
        "2026-12-25",
        "12:30:00",
        "<<",
        "=",
        "",
        " ",
        "\n",
        "---",
    ]
    texts = odd + ["".join(chance.choices(letters, k=chance.randint(1, 12))) for _ in range(4000)]
    numbers = [0, -1, 2**70, 0.1, 1e-7, 1e22, 1.5e300, -0.0, True, False, None]
    messages = [{"role": "user", "content": texts}]
    settings = {**dict.fromkeys(texts, 1), "numbers": numbers}
    events = Body("events", [{"event": text, "data": {text: text}} for text in texts if "\n" not in text])
    tape = Cassette([Interaction(request(messages, settings=settings), 200, {}, events)], note="a: b\n#c")
    loaded = round_trip(tape, tmp_path)
    assert loaded.interactions == tape.interactions
    assert loaded.note == "a: b\n#c"


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ('event: a\ndata: {"x": 1}\n\n', "events"),
        ('event: a\r\ndata: {"x": 1}\r\n\r\ndata: [DONE]\r\n\r\n', "events"),
        (": keep-alive\n\ndata: one\ndata: two\n\n", "events"),
        ("id: 7\ndata: {}\n\n", "text"),
        ('data: {}\n\ndata: {"cut', "text"),
        ("event: a\n\n", "text"),
    ],
)
def test_event_streams_keep_their_meaning(text: str, kind: str) -> None:
    body = parse(text.encode(), "text/event-stream; charset=utf-8")
    assert body is not None and body.kind == kind
    again = parse(b"".join(chunks(body)), "text/event-stream")
    assert again == body


@pytest.mark.parametrize(
    ("content", "content_type", "kind"),
    [
        (b'{"a": 1}', "application/json", "json"),
        (b'{"a": 1}', "application/problem+json; charset=utf-8", "json"),
        (b'{"a": 1}', "text/plain", "text"),
        (b"{broken", "application/json", "text"),
        (b'{"a": 1e999}', "application/json", "text"),
        (b'{"a": "\\ud800"}', "application/json", "text"),
        (b"\xff\x00", "application/json", "base64"),
    ],
)
def test_bodies_that_have_no_readable_form_are_kept_as_they_are(content: bytes, content_type: str, kind: str) -> None:
    body = parse(content, content_type)
    assert body is not None and body.kind == kind
    if kind != "json":
        assert b"".join(chunks(body)) == content


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        (lambda text: "- just\n- a list\n", "not an agentcheck cassette"),
        (lambda text: text.replace("agentcheck: 1", "agentcheck: 9"), "format 9"),
        (lambda text: text.replace("continues: 1", "continues: 2"), "changed by hand or damaged"),
        (lambda text: text.replace("status: 200", "state: 200"), "changed by hand or damaged"),
        (lambda text: "<<<<<<< HEAD\n" + text + ">>>>>>> main\n", "Cannot read"),
    ],
)
def test_a_damaged_cassette_is_named(tmp_path: Path, change: Any, problem: str) -> None:
    path = tmp_path / "a.yaml"
    path.write_text(change(dump(cassette(request([]), request([1])))))
    with pytest.raises(CassetteError, match=problem) as error:
        load(path)
    assert str(path) in str(error.value)
