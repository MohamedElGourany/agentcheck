"""Checks on what an agent did."""

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from .cassette import Interaction
from .render import render
from .run import Run, Step, ToolCall, Turn, read_run


class Trajectory:
    """The steps of a run, read from the requests an agent sent and the answers it got.

    Arguments are compared by name, and arguments you do not list are not checked. A value can be a plain value,
    a regular expression from `re.compile`, or a function that returns whether the value is right.
    """

    def __init__(self, interactions: Sequence[Interaction]) -> None:
        self._interactions = interactions

    @property
    def turns(self) -> list[Turn]:
        return read_run(self._interactions).turns

    @property
    def tool_calls(self) -> list[ToolCall]:
        return [call for turn in self.turns for call in turn.calls]

    @property
    def input_tokens(self) -> int:
        return sum(turn.input_tokens for turn in self.turns)

    @property
    def output_tokens(self) -> int:
        return sum(turn.output_tokens for turn in self.turns)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def __str__(self) -> str:
        return render(read_run(self._interactions).entries, full=True)

    def assert_called(
        self, tool: str, arguments: Mapping[str, Any] | None = None, *, times: int | None = None
    ) -> ToolCall:
        """The tool was called with these arguments, at least once or exactly `times`. Returns the first such call."""
        __tracebackhide__ = True
        if times is not None and times < 1:
            raise ValueError("times must be at least 1. Use assert_not_called to check that a tool was not used.")
        run = self._start()
        named = [call for turn in run.turns for call in turn.calls if call.name == tool]
        problems = {call: _find_mismatch(arguments or {}, call.input) for call in named}
        matching = [call for call in named if not problems[call]]
        if matching and times in (None, len(matching)):
            return matching[0]
        wanted = _describe(tool, arguments)
        if matching:
            marks: dict[Step, str] = {call: f"call {number}" for number, call in enumerate(matching, 1)}
            raise _failure(f"Expected {_times(times)} to {wanted}, but there were {len(matching)}.", run, marks)
        if named:
            marks = {call: problems[call] for call in named}
            raise _failure(f"{tool} was called, but not with the expected arguments.", run, marks)
        used = sorted({call.name for turn in run.turns for call in turn.calls})
        others = f"The agent used {', '.join(used)}." if used else "The agent used no tools."
        raise _failure(f"Expected a call to {wanted}, but there was none. {others}", run, {})

    def assert_not_called(self, tool: str, arguments: Mapping[str, Any] | None = None) -> None:
        """The tool was never called, or never with these arguments."""
        __tracebackhide__ = True
        run = self._start()
        marks: dict[Step, str] = {
            call: "not allowed"
            for turn in run.turns
            for call in turn.calls
            if call.name == tool and not _find_mismatch(arguments or {}, call.input)
        }
        if marks:
            raise _failure(f"Expected no call to {_describe(tool, arguments)}.", run, marks)

    def assert_called_before(self, first: str, then: str) -> None:
        """Both tools were called, and `first` in an earlier turn than any call to `then`.

        Calls in the same turn do not count as before: the model asked for both at once, so it had not seen the
        result of `first` when it decided on `then`.
        """
        __tracebackhide__ = True
        run = self._start()
        calls = [call for turn in run.turns for call in turn.calls]
        for tool in (first, then):
            if not any(call.name == tool for call in calls):
                raise _failure(f"Expected {first} before {then}, but {tool} was never called.", run, {})
        start = min(call.turn for call in calls if call.name == first)
        early: dict[Step, str] = {call: f"before {first}" for call in calls if call.name == then and call.turn < start}
        same: dict[Step, str] = {
            call: f"in the same turn as {first}" for call in calls if call.name == then and call.turn == start
        }
        if early or same:
            hint = "" if early else " It was asked for in the same turn, before the result was known."
            raise _failure(f"Expected {first} before {then}.{hint}", run, {**early, **same})

    def assert_max_turns(self, limit: int) -> None:
        """The model was asked at most `limit` times. Attempts that ended in an error do not count."""
        __tracebackhide__ = True
        run = self._start()
        if len(run.turns) > limit:
            marks: dict[Step, str] = {run.turns[limit]: "over the limit"}
            raise _failure(f"Expected at most {limit} turns, but there were {len(run.turns)}.", run, marks)

    def assert_max_tokens(self, limit: int) -> None:
        """All turns together used at most `limit` tokens, input and output."""
        __tracebackhide__ = True
        run = self._start()
        used = 0
        for turn in run.turns:
            used += turn.input_tokens + turn.output_tokens
            if used > limit:
                marks: dict[Step, str] = {turn: f"{used:,} tokens so far"}
                raise _failure(f"Expected at most {limit:,} tokens, but {self.total_tokens:,} were used.", run, marks)

    def _start(self) -> Run:
        """Reads the run for a check. With no model calls at all, "was not called" would hold for the wrong reason."""
        __tracebackhide__ = True
        run = read_run(self._interactions)
        if not run.turns:
            message = "There is nothing to check: no answer from a model was seen."
            if run.entries:
                raise _failure(message, run, {})
            raise AssertionError(f"{message} Did the agent run, and does it use HTTPX2 for its requests?")
        return run


def _failure(message: str, run: Run, marks: Mapping[Step, str]) -> AssertionError:
    return AssertionError(f"{message}\n\n{render(run.entries, marks)}")


def _times(times: int | None) -> str:
    return "a call" if times in (None, 1) else f"{times} calls"


def _describe(tool: str, arguments: Mapping[str, Any] | None) -> str:
    if not arguments:
        return tool
    return f"{tool} with {', '.join(f'{name}={_expected(value)}' for name, value in arguments.items())}"


def _find_mismatch(expected: Mapping[str, Any], actual: Mapping[str, Any], place: str = "") -> str:
    """The first argument that is not as expected, or an empty string."""
    for name, value in expected.items():
        where = f"{place}{name}"
        if name not in actual:
            return f"{where} is missing"
        found = actual[name]
        if isinstance(value, Mapping) and isinstance(found, Mapping):
            if problem := _find_mismatch(value, found, f"{where}."):
                return problem
        elif not _matches(value, found):
            return f"{where} is {json.dumps(found, ensure_ascii=False)}, expected {_expected(value)}"
    return ""


def _matches(expected: Any, actual: Any) -> bool:
    if isinstance(expected, re.Pattern):
        return isinstance(actual, str) and expected.search(actual) is not None
    if callable(expected):
        return bool(expected(actual))
    if isinstance(expected, int | float) and isinstance(expected, bool) != isinstance(actual, bool):
        return False  # Python says that True equals 1. The model would not have said the same.
    return bool(expected == actual)


def _expected(value: Any) -> str:
    if isinstance(value, re.Pattern):
        return f"a match for {value.pattern!r}"
    if callable(value):
        name = getattr(value, "__name__", "<lambda>")
        return "a value that passes the check" if name == "<lambda>" else f"a value that passes {name}"
    try:
        return json.dumps(value, ensure_ascii=False)
    except (TypeError, ValueError):
        return repr(value)
