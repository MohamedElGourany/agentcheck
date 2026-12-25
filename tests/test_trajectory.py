import re
from typing import Any

import pytest
from server import message, stream, text, tool

from agentcheck import Interaction, Trajectory
from agentcheck.body import Body
from agentcheck.request import Request


def interaction(messages: list[Any], answer: Any, status: int = 200) -> Interaction:
    kind: Any = "events" if isinstance(answer, list) else "json"
    value = [{"event": event["type"], "data": event} for event in answer] if kind == "events" else answer
    request = Request("POST", "https://api.example.com/v1/messages", {}, Body("json", {"messages": messages}))
    return Interaction(request, status, {}, Body(kind, value))


def run(*answers: Any, results: dict[str, str] | None = None) -> Trajectory:
    """An agent that gets these answers one after the other, and answers each tool call."""
    messages: list[Any] = [{"role": "user", "content": "My jug arrived broken."}]
    interactions = []
    for answer in answers:
        interactions.append(interaction(list(messages), answer))
        blocks = answer["content"] if isinstance(answer, dict) else []
        messages.append({"role": "assistant", "content": blocks})
        messages.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": block["id"],
                        "content": [{"type": "text", "text": (results or {}).get(block["id"], "ok")}],
                    }
                    for block in blocks
                    if block["type"] == "tool_use"
                ],
            }
        )
    return Trajectory(interactions)


LOOKUP = tool("lookup_order", {"order": "A-1"}, id="1")
REFUND = tool("issue_refund", {"order": "A-1", "amount": 40, "why": {"code": "broken", "note": "jug"}}, id="2")
DONE = text("You get 40 back.")
NORMAL = run(LOOKUP, REFUND, DONE, results={"1": '{"total": 40}'})


def test_reads_a_run() -> None:
    assert [turn.number for turn in NORMAL.turns] == [1, 2, 3]
    assert NORMAL.turns[0].prompt == "My jug arrived broken."
    assert NORMAL.turns[2].text == "You get 40 back."
    assert [(call.name, call.turn, call.result) for call in NORMAL.tool_calls] == [
        ("lookup_order", 1, '{"total": 40}'),
        ("issue_refund", 2, "ok"),
    ]
    assert (NORMAL.input_tokens, NORMAL.output_tokens, NORMAL.total_tokens) == (30, 15, 45)


def test_checks_that_hold() -> None:
    call = NORMAL.assert_called("issue_refund", {"amount": 40})
    assert call.input["order"] == "A-1"
    NORMAL.assert_called("issue_refund", {"order": re.compile(r"^A-\d$"), "amount": lambda amount: amount <= 40})
    NORMAL.assert_called("issue_refund", {"why": {"code": "broken"}}, times=1)
    NORMAL.assert_called("issue_refund", {"amount": pytest.approx(40.0001, abs=0.01)})
    NORMAL.assert_not_called("send_email")
    NORMAL.assert_not_called("issue_refund", {"amount": 41})
    NORMAL.assert_called_before("lookup_order", "issue_refund")
    NORMAL.assert_max_turns(3)
    NORMAL.assert_max_tokens(45)


def fails(check: Any, *args: Any, on: Trajectory = NORMAL, **more: Any) -> str:
    with pytest.raises(AssertionError) as error:
        getattr(on, check)(*args, **more)
    return str(error.value)


def test_a_failure_shows_the_whole_run_and_marks_the_step() -> None:
    assert fails("assert_called", "issue_refund", {"amount": 25}) == (
        """\
issue_refund was called, but not with the expected arguments.

     user    My jug arrived broken.
   1 call    lookup_order(order="A-1")
     result  {"total": 40}
>  2 call    issue_refund(order="A-1", amount=40, why={"code": "broken", "note": "jug"})   <-- amount is 40, expected 25
     result  ok
   3 agent   You get 40 back.
     total   3 turns, 30 tokens in, 15 out"""
    )


def is_small(amount: int) -> bool:
    return amount < 10


@pytest.mark.parametrize(
    ("check", "args", "expected"),
    [
        ("assert_called", ("send_email",), "there was none. The agent used issue_refund, lookup_order."),
        ("assert_called", ("issue_refund", {"why": {"code": "late"}}), '<-- why.code is "broken", expected "late"'),
        ("assert_called", ("issue_refund", {"to": "card"}), "<-- to is missing"),
        ("assert_called", ("issue_refund", {"amount": True}), "<-- amount is 40, expected true"),
        ("assert_called", ("issue_refund", {"order": re.compile("^B")}), "expected a match for '^B'"),
        (
            "assert_called",
            ("issue_refund", {"amount": lambda n: n < 9}),
            "is 40, expected a value that passes the check",
        ),
        ("assert_called", ("issue_refund", {"amount": is_small}), "that passes is_small"),
        ("assert_not_called", ("issue_refund",), "<-- not allowed"),
        ("assert_called_before", ("issue_refund", "lookup_order"), "<-- before issue_refund"),
        ("assert_called_before", ("send_email", "issue_refund"), "send_email was never called"),
        ("assert_called_before", ("lookup_order", "send_email"), "send_email was never called"),
        ("assert_max_turns", (2,), "but there were 3."),
        ("assert_max_tokens", (29,), "but 45 were used."),
    ],
)
def test_checks_that_fail(check: str, args: Any, expected: str) -> None:
    assert expected in fails(check, *args)


def test_limits_mark_the_step_that_went_over() -> None:
    assert ">  3 agent   You get 40 back.   <-- over the limit" in fails("assert_max_turns", 2)
    assert ">  2 agent      <-- 30 tokens so far\n     call    issue_refund" in fails("assert_max_tokens", 29)


def test_counting_calls() -> None:
    twice = run(LOOKUP, tool("lookup_order", {"order": "A-2"}, id="3"), DONE)
    twice.assert_called("lookup_order", times=2)
    message = fails("assert_called", "lookup_order", times=1, on=twice)
    assert "Expected a call to lookup_order, but there were 2." in message
    assert "<-- call 1" in message and "<-- call 2" in message
    assert "Expected 2 calls to lookup_order" in fails(
        "assert_called", "lookup_order", {"order": "A-2"}, times=2, on=twice
    )
    with pytest.raises(ValueError, match="assert_not_called"):
        twice.assert_called("lookup_order", times=0)


def test_two_calls_in_the_same_turn_are_not_one_before_the_other() -> None:
    both = run(message([*LOOKUP["content"], *REFUND["content"]], stop_reason="tool_use"), DONE)
    message_ = fails("assert_called_before", "lookup_order", "issue_refund", on=both)
    assert "before the result was known" in message_
    assert "<-- in the same turn as lookup_order" in message_


def test_nothing_seen_is_not_a_pass() -> None:
    for check, args in (("assert_not_called", ("x",)), ("assert_max_turns", (1,)), ("assert_max_tokens", (1,))):
        assert "no answer from a model was seen" in fails(check, *args, on=Trajectory([]))
    broken = Trajectory([interaction([], {"type": "error", "error": {"type": "api_error", "message": "Down"}}, 500)])
    assert "-> 500 api_error: Down" in fails("assert_not_called", "x", on=broken)


def test_streams_cached_tokens_and_cut_off_arguments() -> None:
    answer = message(
        [{"type": "text", "text": "Hm."}, {"type": "tool_use", "id": "1", "name": "find", "input": {"q": "jug"}}]
    )
    answer["usage"] |= {"cache_read_input_tokens": 1000, "cache_creation_input_tokens": None}
    events = stream(answer)
    whole = run(events)
    assert (whole.turns[0].text, whole.tool_calls[0].input) == ("Hm.", {"q": "jug"})
    assert whole.total_tokens == 1015

    cut = [event for event in events if '"}' not in str(event.get("delta", {}).get("partial_json"))]
    assert "(incomplete)" in run(cut).tool_calls[0].input


def test_output_cannot_steer_the_terminal() -> None:
    shown = str(run(text("\x1b[2J\x1b]0;owned\x07 fine\u202e")))
    assert "\x1b" not in shown and "\x07" not in shown and "\u202e" not in shown
    assert "\\x1b[2J" in shown


def test_long_results_are_cut_in_failures_but_not_in_full() -> None:
    long = run(LOOKUP, DONE, results={"1": "x" * 5000})
    assert "… (4800 more characters)" in fails("assert_not_called", "lookup_order", on=long)
    assert "x" * 5000 in str(long)
