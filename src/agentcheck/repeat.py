"""Runs one test many times and decides whether that shows the required pass rate.

One lucky pass says little about a model that answers differently each time. Neither does "9 out of 10": an agent
that is right 70% of the time gets there in 15% of all cases. So the question asked here is how sure we can be, given
these runs, that the true pass rate is at least the required one.
"""

from collections.abc import Iterator
from dataclasses import dataclass

import httpx2
import pytest
from _pytest.runner import runtestprotocol

from .stats import passes_needed, runs_needed

SUMMARY = "agentcheck"
"""The name of the report property that holds a line for the end of the test session."""

_error = pytest.StashKey[BaseException | None]()


@dataclass(frozen=True)
class Goal:
    rate: float
    runs: int
    confidence: float
    needed: int
    """How many runs must pass."""


def read_goal(marker: pytest.Mark, test: str) -> Goal:
    """Reads the arguments of the marker, and refuses a goal that no result could reach."""
    try:
        goal = _read_arguments(*marker.args, **marker.kwargs)
    except (TypeError, ValueError) as error:
        raise pytest.UsageError(f"{test}: pass_rate(rate, runs, confidence=0.95): {error}") from None
    return goal


def _read_arguments(rate: float, runs: int, confidence: float = 0.95) -> Goal:
    if not 0 < rate < 1:
        raise ValueError("rate must be between 0 and 1. No number of runs can show that an agent never fails.")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1.")
    needed = passes_needed(runs, rate, confidence)
    if needed is None:
        raise ValueError(
            f"{runs} runs cannot show a pass rate of {rate:.0%} with {confidence:.0%} confidence, even if all pass. "
            f"It takes at least {runs_needed(rate, confidence)}."
        )
    return Goal(rate, runs, confidence, needed)


def run_repeatedly(item: pytest.Item, nextitem: pytest.Item | None, goal: Goal) -> Iterator[pytest.TestReport]:
    """Runs the test with fresh fixtures each time, and yields the reports of a single test."""
    passed = failed = 0
    seconds = 0.0
    first_failure: tuple[int, pytest.TestReport] | None = None
    while passed < goal.needed and failed <= goal.runs - goal.needed:
        item.stash[_error] = None
        # Naming the parent as what comes next takes down the test's own fixtures, and keeps those of its module.
        reports = runtestprotocol(item, log=False, nextitem=item.parent)  # type: ignore[arg-type]
        _forget_instance(item)
        broken = _find_obstacle(reports, item.stash[_error])
        if broken:
            number = passed + failed + 1
            if broken.failed:
                broken.longrepr = (
                    f"Run {number} could not be completed, so there is no result.\n\n{broken.longreprtext}"
                )
            yield from (report for report in reports if report.when != "teardown")
            if broken.when == "teardown":
                yield broken
            yield _take_down(item, nextitem)
            return
        setup, call, _ = reports
        seconds += call.duration
        if call.passed:
            passed += 1
        else:
            failed += 1
            first_failure = first_failure or (passed + failed, call)
    summary = _summarise(goal, passed, failed)
    item.user_properties.append((SUMMARY, f"{item.nodeid}: {summary}"))
    call.duration = seconds
    call.outcome = "passed" if passed >= goal.needed else "failed"
    call.longrepr = None
    if call.failed and first_failure:
        number, report = first_failure
        call.longrepr = f"{summary}\n\nThe first run that failed was run {number}:\n\n{report.longreprtext}"
        call.sections = report.sections
    yield setup
    yield call
    yield _take_down(item, nextitem)


def note_error(item: pytest.Item, error: BaseException) -> None:
    """Remembers why a run failed. A report only has the text."""
    item.stash[_error] = error


def _summarise(goal: Goal, passed: int, failed: int) -> str:
    total = passed + failed
    aim = f"a pass rate of at least {goal.rate:.0%} with {goal.confidence:.0%} confidence"
    if passed >= goal.needed:
        return f"{passed} of {total} runs passed, which shows {aim}."
    stopped = f" Stopped after {total}, as it could no longer succeed." if total < goal.runs else ""
    return f"{passed} of {total} runs passed. It takes {goal.needed} of {goal.runs} to show {aim}.{stopped}"


def _find_obstacle(reports: list[pytest.TestReport], error: BaseException | None) -> pytest.TestReport | None:
    """The report of a run that says nothing about the agent: a skip, a broken fixture or an unreachable model."""
    for report in reports:
        if report.skipped or (report.failed and report.when != "call"):
            return report
        if report.failed and _is_outage(error):
            return report
    return None


def _is_outage(error: BaseException | None) -> bool:
    """Whether the model could not be asked. An error that the agent caused, such as status 400, is its failure."""
    while error:
        response = getattr(error, "response", None)  # HTTPX2 and the SDKs built on it use the same name.
        if isinstance(response, httpx2.Response):
            return response.status_code in (401, 403, 408, 429) or response.status_code >= 500
        if isinstance(error, httpx2.TransportError):
            return True
        error = error.__cause__ or error.__context__
    return False


def _take_down(item: pytest.Item, nextitem: pytest.Item | None) -> pytest.TestReport:
    """Takes down what the next test does not need, and reports it as the end of this one.

    The teardown hook cannot be used for this. It already ran for the last run, and other plugins expect it once.
    """
    call = pytest.CallInfo.from_call(
        lambda: item.session._setupstate.teardown_exact(nextitem),
        when="teardown",
        reraise=(pytest.exit.Exception, KeyboardInterrupt),
    )
    return pytest.TestReport.from_item_and_call(item, call)


def _forget_instance(item: pytest.Item) -> None:
    """A method gets a new instance of its class for each run, as it does for each test."""
    if isinstance(item, pytest.Function) and item.cls is not None:
        item.__dict__.pop("_instance", None)
        item._obj = None
