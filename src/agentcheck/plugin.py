"""The pytest plugin: fixtures, markers and the --agentcheck option."""

import hashlib
import os
import re
from collections.abc import Generator, Iterator
from pathlib import Path

import pytest

from .options import Options
from .recorder import Mode, Recorder, UnexpectedRequest, relative
from .render import count
from .repeat import SUMMARY, Goal, note_error, read_goal, run_repeatedly
from .trajectory import Trajectory

MODES = {
    "replay": "answer from cassettes and send nothing (default)",
    "record-new": "record tests that have no cassette yet, replay the others",
    "rewrite": "record all selected tests again",
}

_recorder = pytest.StashKey[Recorder]()
_passed = pytest.StashKey[bool]()
_goal = pytest.StashKey[Goal]()


def pytest_addoption(parser: pytest.Parser) -> None:
    text = "; ".join(f"{name}: {meaning}" for name, meaning in MODES.items())
    parser.getgroup("agentcheck").addoption("--agentcheck", choices=list(MODES), default="replay", help=text)


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "cassette(allow_unplayed=False): record this test's model requests, or answer them from its recording",
    )
    config.addinivalue_line(
        "markers",
        "pass_rate(rate, runs, confidence=0.95): run this test many times against a real model, and require that the "
        "runs show at least this pass rate. Skipped in replay mode",
    )
    if _mode(config) != "replay" and os.environ.get("CI", "").lower() not in ("", "0", "false"):
        raise pytest.UsageError(
            f"--agentcheck={_mode(config)} sends real requests, and is not allowed in CI (the CI variable is set). "
            "Record on your own machine and commit the cassettes."
        )


def pytest_report_header(config: pytest.Config) -> str | None:
    mode = _mode(config)
    return None if mode == "replay" else f"agentcheck: {mode}, real requests will be sent"


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    owners: dict[str, str] = {}
    for item in items:
        if not isinstance(item, pytest.Function):
            continue
        if marker := item.get_closest_marker("pass_rate"):
            item.stash[_goal] = read_goal(marker, item.nodeid)
            if _mode(config) == "replay":
                reason = "needs a real model, run with --agentcheck=record-new"
                item.add_marker(pytest.mark.skip(reason=reason))
        elif uses_cassette(item):
            path = cassette_path(item)
            other = owners.setdefault(str(path).casefold(), item.nodeid)
            if other != item.nodeid:
                raise pytest.UsageError(f"{other} and {item.nodeid} would share the cassette {path}. Rename one.")
        if (marker := item.get_closest_marker("cassette")) and (marker.args or set(marker.kwargs) - {"allow_unplayed"}):
            raise pytest.UsageError(f"{item.nodeid}: the cassette marker only takes allow_unplayed=True.")
        if uses_cassette(item):
            # First in line, so that requests made by other fixtures are recorded too.
            item.fixturenames[:] = ["cassette", *(name for name in item.fixturenames if name != "cassette")]


def uses_cassette(item: pytest.Item) -> bool:
    return isinstance(item, pytest.Function) and (
        "cassette" in item.fixturenames or item.get_closest_marker("cassette") is not None
    )


def cassette_path(item: pytest.Item) -> Path:
    """cassettes/<module>/<test>.yaml, next to the test module."""
    inner = item.nodeid.split("::")[1:]
    name = ".".join(inner)
    safe = re.sub(r"[^\w.]+", "-", name).strip("-")
    if re.search(r"[^\w.\[\]-]", name) or len(safe) > 100:
        # Something was lost, so two tests could end up with the same name.
        safe = f"{safe[:90]}-{hashlib.sha256(name.encode()).hexdigest()[:8]}"
    return item.path.parent / "cassettes" / item.path.stem / f"{safe}.yaml"


@pytest.fixture(scope="session")
def agentcheck_options() -> Options:
    """Override this fixture in conftest.py to change how requests are recorded and compared."""
    return Options()


@pytest.fixture
def cassette(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Iterator[Recorder]:
    """Handles the model requests of this test: replays them from its cassette, or records them."""
    item = request.node
    options = request.getfixturevalue("agentcheck_options")
    path = cassette_path(item)
    chosen = _mode(request.config)
    mode: Mode
    if _goal in item.stash:
        mode = "live"
    elif chosen == "rewrite" or (chosen == "record-new" and not path.exists()):
        mode = "record"
    else:
        mode = "replay"
        if not os.environ.get("ANTHROPIC_API_KEY"):
            # The SDK refuses to start without a key, even if nothing will be sent.
            monkeypatch.setenv("ANTHROPIC_API_KEY", "agentcheck-replay")
    with Recorder(path, mode, options, item.nodeid) as recorder:
        item.stash[_recorder] = recorder
        yield recorder
    del item.stash[_recorder]
    if mode == "record":
        _save(item, recorder, keep_old=not item.stash.get(_passed, False))


@pytest.fixture
def trajectory(cassette: Recorder) -> Trajectory:
    """What the agent did in this test, with checks on it."""
    return cassette.trajectory


def _save(item: pytest.Item, recorder: Recorder, keep_old: bool) -> None:
    """A failed test may leave a first recording behind, to work on without paying again, but replaces nothing."""
    path = relative(recorder.path)
    if keep_old and recorder.path.exists():
        line = f"kept the old recording because the test failed: {path}"
    elif recorder.interactions:
        recorder.save()
        line = f"recorded {count(len(recorder.interactions), 'request')}: {path}"
    else:
        recorder.path.unlink(missing_ok=True)
        return
    item.user_properties.append((SUMMARY, line))


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item: pytest.Item) -> Generator[None]:
    """Fails a test that passed although its agent asked for something else than was recorded."""
    item.stash[_passed] = False
    recorder = item.stash.get(_recorder, None)
    try:
        yield
    except (Exception, pytest.fail.Exception) as error:
        note_error(item, error)
        if recorder and recorder.problems and not isinstance(error, UnexpectedRequest):
            pytest.fail(f"{recorder.problems[0]}\n\nThe test then failed with {error!r}", pytrace=False)
        raise
    if recorder and recorder.problems:
        pytest.fail(f"{recorder.problems[0]}\n\nThe agent swallowed this error.", pytrace=False)
    marker = item.get_closest_marker("cassette")
    if recorder and not (marker and marker.kwargs.get("allow_unplayed")) and (missing := recorder.unplayed()):
        pytest.fail(missing, pytrace=False)
    item.stash[_passed] = True


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_protocol(item: pytest.Item, nextitem: pytest.Item | None) -> bool | None:
    goal = item.stash.get(_goal, None)
    if goal is None or _mode(item.config) == "replay":
        return None
    item.ihook.pytest_runtest_logstart(nodeid=item.nodeid, location=item.location)
    for report in run_repeatedly(item, nextitem, goal):
        item.ihook.pytest_runtest_logreport(report=report)
    item.ihook.pytest_runtest_logfinish(nodeid=item.nodeid, location=item.location)
    return True


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter) -> None:
    lines = [
        str(value)
        for reports in terminalreporter.stats.values()
        for report in reports
        if isinstance(report, pytest.TestReport) and report.when == "teardown"
        for name, value in report.user_properties
        if name == SUMMARY
    ]
    if lines:
        terminalreporter.section("agentcheck")
        terminalreporter.write("\n".join(sorted(lines)) + "\n")


def _mode(config: pytest.Config) -> str:
    mode: str = config.getoption("--agentcheck")
    return mode
