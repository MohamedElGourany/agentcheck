"""Records with the real Anthropic SDK against a local server, stops using the server, and replays."""

import asyncio
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, TypeVar

import anthropic
import httpx2
import pytest
from server import Reply, Server, message, stream, text, tool

from agentcheck import Options, Recorder, UnexpectedRequest

T = TypeVar("T")
KEY = "sk-ant-api03-not-a-real-key-0123456789"
QUESTION = [{"role": "user", "content": "Hi"}]


def client(server: Server, **more: Any) -> anthropic.Anthropic:
    return anthropic.Anthropic(**{"api_key": KEY, "base_url": server.url, **more})


def ask(client: anthropic.Anthropic, **changes: Any) -> anthropic.types.Message:
    settings: dict[str, Any] = {"model": "claude-sonnet-5-6", "max_tokens": 100, "messages": QUESTION, **changes}
    result: anthropic.types.Message = client.messages.create(**settings)
    return result


def record(path: Path, server: Server, act: Callable[[], T], options: Options | None = None) -> T:
    with Recorder(path, "record", options) as recorder:
        result = act()
    recorder.save()
    server.requests.clear()
    server.replies.clear()  # From here on, any request that reaches the server fails.
    return result


def test_a_recorded_answer_comes_back_without_the_network(server: Server, tmp_path: Path) -> None:
    server.replies = [Reply(text("Hello!"))]
    first = record(tmp_path / "a.yaml", server, lambda: ask(client(server)))
    with Recorder(tmp_path / "a.yaml") as recorder:
        again = ask(client(server, api_key="another-key"))
    assert again == first
    assert again.content[0].text == "Hello!"
    assert again._request_id == "req_1"
    assert server.requests == []
    assert recorder.unplayed() == ""


def test_the_key_order_and_the_client_do_not_matter(server: Server, tmp_path: Path) -> None:
    server.replies = [Reply(text("Hello!"))]
    schema = {"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "string"}}}
    turned = {"properties": {"b": {"type": "string"}, "a": {"type": "string"}}, "type": "object"}
    record(
        tmp_path / "a.yaml",
        server,
        lambda: ask(client(server), tools=[{"name": "t", "input_schema": schema}], extra_body={"temperature": 1}),
    )
    other = client(server, default_headers={"user-agent": "x", "x-stainless-package-version": "9.9.9"}, timeout=3)
    with Recorder(tmp_path / "a.yaml"):
        ask(other, extra_body={"temperature": 1.0}, tools=[{"input_schema": turned, "name": "t"}])


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({"model": "claude-opus-5-6"}, ["model", "- claude-sonnet-5-6", "+ claude-opus-5-6"]),
        ({"max_tokens": 101}, ["max_tokens", "- 100", "+ 101"]),
        ({"system": "Be brief."}, ["system", '+ "Be brief."']),
        ({"messages": [{"role": "user", "content": "Bye"}]}, ["messages[0].content", "- Hi", "+ Bye"]),
        ({"extra_headers": {"anthropic-beta": "new-thing"}}, ["header anthropic-beta", '+ "new-thing"']),
        ({"extra_query": {"beta": "true"}}, ["url", "?beta=true"]),
    ],
)
def test_a_changed_request_fails_and_says_what_changed(
    server: Server, tmp_path: Path, change: dict[str, Any], expected: list[str]
) -> None:
    server.replies = [Reply(text("Hello!"))]
    record(tmp_path / "a.yaml", server, lambda: ask(client(server)))
    with (
        Recorder(tmp_path / "a.yaml", test="tests/test_x.py::test_y") as recorder,
        pytest.raises(UnexpectedRequest) as error,
    ):
        ask(client(server), **change)
    for part in ("differs", "test_recorder.py", "pytest 'tests/test_x.py::test_y' --agentcheck=rewrite", *expected):
        assert part in str(error.value)
    assert recorder.problems == [str(error.value)]
    assert server.requests == []


def test_the_failure_is_not_retried_and_passes_through_the_sdk(server: Server, tmp_path: Path) -> None:
    start = time.monotonic()
    with Recorder(tmp_path / "none.yaml") as recorder, pytest.raises(UnexpectedRequest, match="no recording"):
        try:
            ask(client(server, max_retries=5))
        except Exception:
            pytest.fail("An agent that catches every exception must not swallow this one.")
    assert time.monotonic() - start < 0.5
    assert len(recorder.problems) == 1


def test_a_request_is_answered_as_often_as_it_was_recorded(server: Server, tmp_path: Path) -> None:
    server.replies = [Reply(text("One")), Reply(text("Two"))]
    record(tmp_path / "a.yaml", server, lambda: [ask(client(server)) for _ in range(2)])
    with Recorder(tmp_path / "a.yaml") as recorder:
        assert "2 of 2 were never sent (number 1, 2)" in recorder.unplayed()
        assert ask(client(server)).content[0].text == "One"
        assert "1 of 2 were never sent (number 2)" in recorder.unplayed()
        assert ask(client(server)).content[0].text == "Two"
        with pytest.raises(UnexpectedRequest, match="more often"):
            ask(client(server))
        with pytest.raises(UnexpectedRequest, match="another request after all 2"):
            ask(client(server), max_tokens=7)


@pytest.mark.parametrize("compressed", [False, True])
def test_streams(server: Server, tmp_path: Path, compressed: bool) -> None:
    answer = message(
        [
            {"type": "text", "text": "Voilà — a “quote”\nand a line\u2028break 🎈"},
            {"type": "tool_use", "id": "toolu_1", "name": "find", "input": {"q": "é", "n": [1, 2.5]}},
        ],
        stop_reason="tool_use",
    )
    server.replies = [Reply(stream(answer), gzip=compressed)]

    def act() -> tuple[list[str], anthropic.types.Message]:
        with client(server).messages.stream(model="m", max_tokens=9, messages=QUESTION) as events:  # type: ignore[arg-type]
            return list(events.text_stream), events.get_final_message()

    first = record(tmp_path / "a.yaml", server, act)
    with Recorder(tmp_path / "a.yaml") as recorder:
        pieces, whole = act()
    assert (pieces, whole) == first
    assert len(pieces) > 5
    assert whole.content[1].input == {"q": "é", "n": [1, 2.5]}
    assert "content_block_delta" in (tmp_path / "a.yaml").read_text()
    assert recorder.trajectory.turns[0].text == answer["content"][0]["text"]
    assert recorder.trajectory.tool_calls[0].input == {"q": "é", "n": [1, 2.5]}


def test_a_stream_the_agent_leaves_early_is_recorded_in_full(server: Server, tmp_path: Path) -> None:
    server.replies = [Reply(stream(text("A long answer that nobody reads to the end")))]

    def first_piece() -> str:
        with client(server).messages.stream(model="m", max_tokens=9, messages=QUESTION) as events:  # type: ignore[arg-type]
            return next(iter(events.text_stream))

    assert record(tmp_path / "a.yaml", server, first_piece) == "A lo"
    with Recorder(tmp_path / "a.yaml") as recorder:
        assert first_piece() == "A lo"
    assert recorder.trajectory.turns[0].text.endswith("to the end")


def test_async_clients_and_requests_at_the_same_time(server: Server, tmp_path: Path) -> None:
    def slow_first(request: Any) -> Reply:
        word = request["messages"][0]["content"]
        time.sleep(0.1 if word == "0" else 0)
        return Reply(text(f"answer {word}"), gzip=True)

    async def act(order: list[int]) -> list[str]:
        async with anthropic.AsyncAnthropic(api_key=KEY, base_url=server.url) as client:
            replies = await asyncio.gather(
                *(
                    client.messages.create(model="m", max_tokens=9, messages=[{"role": "user", "content": str(number)}])
                    for number in order
                )
            )
        return [reply.content[0].text for reply in replies]  # type: ignore[union-attr]

    server.replies = [slow_first]
    record(tmp_path / "a.yaml", server, lambda: asyncio.run(act([0, 1, 2])))
    with Recorder(tmp_path / "a.yaml") as recorder:
        assert asyncio.run(act([2, 0, 1])) == ["answer 2", "answer 0", "answer 1"]
    assert recorder.unplayed() == ""


def test_an_unexpected_request_gets_through_an_async_client(server: Server, tmp_path: Path) -> None:
    async def act() -> None:
        async with anthropic.AsyncAnthropic(api_key=KEY, base_url=server.url) as client:
            asking = client.messages.create(model="m", max_tokens=9, messages=QUESTION)  # type: ignore[arg-type]
            await asyncio.gather(asking, asyncio.sleep(0))

    with (
        Recorder(tmp_path / "none.yaml"),
        pytest.raises(UnexpectedRequest, match=r"no recording[^$]*test_recorder.py:\d+"),
    ):
        asyncio.run(act())
    assert server.requests == []


def test_threads(server: Server, tmp_path: Path) -> None:
    server.replies = [lambda request: Reply(text(f"answer {request['max_tokens']}"))]

    def act() -> list[str]:
        shared = client(server)
        with ThreadPoolExecutor(4) as pool:
            return [reply.content[0].text for reply in pool.map(lambda n: ask(shared, max_tokens=n), range(1, 9))]

    first = record(tmp_path / "a.yaml", server, act)
    with Recorder(tmp_path / "a.yaml"):
        assert act() == first == [f"answer {n}" for n in range(1, 9)]


def test_a_recorded_retry_is_replayed_without_waiting(server: Server, tmp_path: Path) -> None:
    error = {"type": "error", "error": {"type": "rate_limit_error", "message": "Slow down"}}
    server.replies = [Reply(error, status=429, headers={"retry-after": "0.05"}), Reply(text("Hello!"))]
    record(tmp_path / "a.yaml", server, lambda: ask(client(server)))
    path = tmp_path / "a.yaml"
    path.write_text(path.read_text().replace("retry-after: '0.05'", "retry-after: '30'"))
    start = time.monotonic()
    with Recorder(path) as recorder:
        assert ask(client(server)).content[0].text == "Hello!"
    assert time.monotonic() - start < 2
    assert "429 rate_limit_error: Slow down" in str(recorder.trajectory)
    assert len(recorder.trajectory.turns) == 1


def test_other_requests_are_recorded_too(server: Server, tmp_path: Path) -> None:
    server.replies = [Reply(b"\x89PNG\x00\xff", headers={"content-type": "image/png"}, gzip=True)]
    fetch = lambda: httpx2.get(f"{server.url}/a.png?token=abc&size=2").content  # noqa: E731
    assert record(tmp_path / "a.yaml", server, fetch) == b"\x89PNG\x00\xff"
    with Recorder(tmp_path / "a.yaml"):
        assert fetch() == b"\x89PNG\x00\xff"
    assert "a.png?size=2&token=[secret]" in (tmp_path / "a.yaml").read_text()


def test_an_encoding_this_machine_cannot_undo_is_kept(server: Server, tmp_path: Path) -> None:
    server.replies = [Reply(b"\x0b\x02\x80", headers={"content-encoding": "x-unknown"})]
    record(tmp_path / "a.yaml", server, lambda: httpx2.get(server.url))
    with Recorder(tmp_path / "a.yaml"):
        reply = httpx2.get(server.url)
    assert (reply.content, reply.headers["content-encoding"]) == (b"\x0b\x02\x80", "x-unknown")


def test_what_changes_on_every_run_can_be_left_out(server: Server, tmp_path: Path) -> None:
    options = Options(replace={r"\d{4}-\d\d-\d\d": "DATE"}, ignore=["metadata.user_id"])
    server.replies = [Reply(text("Hello!"))]
    record(
        tmp_path / "a.yaml",
        server,
        lambda: ask(client(server), system="Today is 2026-12-25.", metadata={"user_id": "one"}),
        options,
    )
    with Recorder(tmp_path / "a.yaml", options=options):
        ask(client(server), system="Today is 2027-01-02.", metadata={"user_id": "two"})
    assert "Today is DATE." in (tmp_path / "a.yaml").read_text()
    assert "one" not in (tmp_path / "a.yaml").read_text()


def test_a_passthrough_host_is_left_alone(server: Server, tmp_path: Path) -> None:
    server.replies = [Reply(text("Hello!"))]
    with Recorder(tmp_path / "none.yaml", options=Options(passthrough=["127.0.0.1"])):
        assert ask(client(server)).content[0].text == "Hello!"


def test_only_one_recorder_at_a_time(tmp_path: Path) -> None:
    with Recorder(tmp_path / "a.yaml"), pytest.raises(RuntimeError, match="Only one"), Recorder(tmp_path / "b.yaml"):
        pass


def test_no_connection_means_no_recording(tmp_path: Path) -> None:
    with Recorder(tmp_path / "a.yaml", "record") as recorder, pytest.raises(anthropic.APIConnectionError):
        ask(anthropic.Anthropic(api_key=KEY, base_url="http://127.0.0.1:1", max_retries=0))
    assert recorder.interactions == []


def test_a_tool_conversation_replays_in_order(server: Server, tmp_path: Path) -> None:
    server.replies = [Reply(tool("find", {"q": "x"})), Reply(text("Found."))]

    def act() -> str:
        messages: list[Any] = [*QUESTION]
        reply = ask(client(server), messages=messages)
        messages += [
            {"role": "assistant", "content": [block.model_dump() for block in reply.content]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "x!"}]},
        ]
        return str(ask(client(server), messages=messages).content[0].text)

    record(tmp_path / "a.yaml", server, act)
    with Recorder(tmp_path / "a.yaml") as recorder:
        assert act() == "Found."
    assert recorder.trajectory.assert_called("find", {"q": "x"}).result == "x!"
    assert (tmp_path / "a.yaml").read_text().count("content: Hi") == 1
