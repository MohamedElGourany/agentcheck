"""Runs whole pytest sessions with the plugin, the Anthropic SDK and a local server."""

from pathlib import Path
from typing import Any

import anthropic  # noqa: F401  Loaded once here, so that each session below does not load it again.
import pytest
from server import Reply, Server, text, tool

AGENT = """
import anthropic

def ask(question, **settings):
    reply = anthropic.Anthropic(max_retries=0).messages.create(
        model="claude-sonnet-5-6", max_tokens=100, messages=[{"role": "user", "content": question}], **settings
    )
    return "".join(block.text for block in reply.content if block.type == "text")
"""
TEST = """
from agent import ask

def test_greets(trajectory):
    assert ask("Hi") == "Hello!"
    trajectory.assert_max_turns(1)
"""
CASSETTE = "cassettes/test_agent/test_greets.yaml"


@pytest.fixture
def project(pytester: pytest.Pytester, server: Server, monkeypatch: pytest.MonkeyPatch) -> pytest.Pytester:
    monkeypatch.setenv("ANTHROPIC_BASE_URL", server.url)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "a-key-for-the-local-server")
    monkeypatch.syspath_prepend(pytester.path)
    pytester.makepyfile(agent=AGENT, test_agent=TEST)
    server.replies = [Reply(text("Hello!"))]
    return pytester


def edit(project: pytest.Pytester, name: str, old: str, new: str) -> None:
    path = project.path / name
    assert old in path.read_text()
    path.write_text(path.read_text().replace(old, new))


def test_record_then_replay_without_a_key(
    project: pytest.Pytester, server: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = project.runpytest("--agentcheck=record-new")
    result.assert_outcomes(passed=1)
    result.stdout.fnmatch_lines(["agentcheck: record-new, real requests will be sent"])
    result.stdout.fnmatch_lines([f"recorded 1 request: {CASSETTE}"])
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    project.runpytest().assert_outcomes(passed=1)
    assert len(server.requests) == 1


def test_a_new_test_says_how_to_record_it(project: pytest.Pytester, server: Server) -> None:
    result = project.runpytest()
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(
        [
            "There is no recording for this test yet.",
            "  sent from agent.py:4 in ask",
            "  pytest 'test_agent.py::test_greets' --agentcheck=record-new",
        ]
    )
    result.stdout.no_fnmatch_line("*site-packages*")
    assert server.requests == []


def test_record_new_leaves_existing_cassettes_alone(project: pytest.Pytester, server: Server) -> None:
    project.runpytest("--agentcheck=record-new")
    edit(project, "test_agent.py", 'ask("Hi")', 'ask("Hey")')
    result = project.runpytest("--agentcheck=record-new")
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(["  messages?0?.content", "    - Hi", "    + Hey", "*--agentcheck=rewrite"])
    assert len(server.requests) == 1
    project.runpytest("--agentcheck=rewrite").assert_outcomes(passed=1)
    project.runpytest().assert_outcomes(passed=1)
    assert "Hey" in (project.path / CASSETTE).read_text()


def test_a_failed_test_does_not_replace_a_good_recording(project: pytest.Pytester, server: Server) -> None:
    server.replies = [Reply(text("Go away!"))]
    project.runpytest("--agentcheck=record-new").assert_outcomes(failed=1)
    assert "Go away!" in (project.path / CASSETTE).read_text()  # A first recording is kept, to work on for free.

    server.replies = [Reply(text("Hello!"))]
    project.runpytest("--agentcheck=rewrite").assert_outcomes(passed=1)
    server.replies = [Reply(text("Go away!"))]
    result = project.runpytest("--agentcheck=rewrite")
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines([f"kept the old recording because the test failed: {CASSETTE}"])
    project.runpytest().assert_outcomes(passed=1)


def test_an_agent_that_swallows_the_error_fails_anyway(project: pytest.Pytester) -> None:
    project.runpytest("--agentcheck=record-new")
    edit(project, "test_agent.py", 'assert ask("Hi") == "Hello!"', 'quietly("Hey")')
    (project.path / "test_agent.py").write_text(
        """
from agent import ask

def quietly(question):
    try:
        return ask(question)
    except BaseException:
        return "Sorry, something went wrong."

def test_greets(cassette):
    quietly("Hey")

def test_other(cassette):
    assert quietly("Hey") == "Hello!"
"""
    )
    result = project.runpytest()
    result.assert_outcomes(failed=2)
    result.stdout.fnmatch_lines(["    + Hey", "The agent swallowed this error."])
    result.stdout.fnmatch_lines(
        ["There is no recording for this test yet.", "The test then failed with AssertionError*"]
    )


def test_requests_that_no_longer_happen_fail_the_test(project: pytest.Pytester) -> None:
    edit(project, "test_agent.py", "    trajectory", '    ask("Bye")\n    trajectory')
    edit(project, "test_agent.py", "turns(1)", "turns(2)")
    project.runpytest("--agentcheck=record-new").assert_outcomes(passed=1)
    edit(project, "test_agent.py", '    ask("Bye")\n', "")
    result = project.runpytest()
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(["The agent made fewer requests than recorded: 1 of 2 were never sent (number 2)."])
    edit(
        project,
        "test_agent.py",
        "def test_greets",
        "import pytest\n@pytest.mark.cassette(allow_unplayed=True)\ndef test_greets",
    )
    project.runpytest().assert_outcomes(passed=1)


def test_the_marker_alone_is_enough_and_covers_other_fixtures(project: pytest.Pytester, server: Server) -> None:
    project.makepyfile(
        test_agent="""
import pytest
from agent import ask

@pytest.fixture
def greeting():
    yield ask("Hi")
    ask("Bye")

@pytest.mark.cassette
def test_greets(greeting):
    assert greeting == "Hello!"
"""
    )
    project.runpytest("--agentcheck=record-new").assert_outcomes(passed=1)
    assert len(server.requests) == 2
    # The last request comes after the test, so it is not missed at the end of the test itself.
    edit(project, "test_agent.py", "@pytest.mark.cassette\n", "@pytest.mark.cassette(allow_unplayed=True)\n")
    project.runpytest().assert_outcomes(passed=1)
    assert len(server.requests) == 2


def test_each_case_has_its_own_cassette(project: pytest.Pytester) -> None:
    project.makepyfile(
        test_agent="""
import pytest
from agent import ask

@pytest.mark.parametrize("word", ["Hi", "a/b", "a b", "é" * 200, "é" * 201])
def test_words(cassette, word):
    ask(word)

class TestMore:
    def test_words(self, cassette):
        ask("more")
"""
    )
    project.runpytest("--agentcheck=record-new").assert_outcomes(passed=6)
    names = {path.name for path in (project.path / "cassettes/test_agent").iterdir()}
    assert len(names) == 6
    assert {"test_words-Hi.yaml", "TestMore.test_words.yaml"} <= names
    assert max(map(len, names)) < 110
    project.runpytest().assert_outcomes(passed=6)


def test_names_that_differ_only_in_case_are_refused(project: pytest.Pytester) -> None:
    project.makepyfile(test_agent="def test_a(cassette): pass\ndef test_A(cassette): pass\n")
    result = project.runpytest()
    assert result.ret == pytest.ExitCode.USAGE_ERROR
    result.stderr.fnmatch_lines(["*would share the cassette*"])


def test_a_misspelled_marker_is_refused(project: pytest.Pytester) -> None:
    edit(project, "test_agent.py", "def test", "import pytest\n@pytest.mark.cassette(allow_unused=True)\ndef test")
    result = project.runpytest()
    assert result.ret == pytest.ExitCode.USAGE_ERROR
    result.stderr.fnmatch_lines(["*only takes allow_unplayed=True*"])


def test_ci_only_replays(project: pytest.Pytester, server: Server, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CI", "true")
    for mode in ("record-new", "rewrite"):
        result = project.runpytest(f"--agentcheck={mode}")
        assert result.ret == pytest.ExitCode.USAGE_ERROR
        result.stderr.fnmatch_lines(["*not allowed in CI*"])
    assert server.requests == []


def test_options_come_from_conftest(project: pytest.Pytester) -> None:
    project.makeconftest(
        """
import pytest
from agentcheck import Options

@pytest.fixture(scope="session")
def agentcheck_options():
    return Options(note="Recorded for a test.", secrets=["Hel+o"])
"""
    )
    project.runpytest("--agentcheck=record-new").assert_outcomes(passed=1)
    written = (project.path / CASSETTE).read_text()
    assert "note: Recorded for a test." in written
    assert "Hello" not in written


def test_parallel_runs(project: pytest.Pytester, server: Server) -> None:
    project.makepyfile(
        test_agent="""
import pytest
from agent import ask

@pytest.mark.parametrize("number", range(12))
def test_numbers(trajectory, number):
    assert ask(f"Number {number}") == f"Number {number}!"
"""
    )
    server.replies = [lambda request: Reply(text(f"{request['messages'][0]['content']}!"))]
    result = project.runpytest_subprocess("-n2", "--agentcheck=record-new")
    result.assert_outcomes(passed=12)
    result.stdout.fnmatch_lines(["recorded 1 request: cassettes/test_agent/test_numbers-11.yaml"])
    assert len(server.requests) == 12
    project.runpytest_subprocess("-n2").assert_outcomes(passed=12)
    assert len(server.requests) == 12


# Repeated runs.

REPEATED = """
import pytest
from agent import ask

started = []

@pytest.fixture(scope="module")
def module():
    started.append("module")
    yield
    print("module down", started.count("module"), started.count("test"))

@pytest.fixture
def fresh(module):
    started.append("test")
    return []

@pytest.mark.pass_rate(0.8, runs=20, confidence=0.9)
def test_greets(fresh, trajectory):
    assert fresh == []
    fresh.append(1)
    assert ask("Hi") == "Hello!"
    trajectory.assert_max_turns(1)
    trajectory.assert_not_called("x")

def test_after(module):
    pass
"""


def answers(*wrong: int) -> list[Any]:
    """Gives the right answer, except on the runs with these numbers."""
    number = 0

    def answer(request: Any) -> Reply:
        nonlocal number
        number += 1
        return Reply(text("Hm.")) if number in wrong else Reply(text("Hello!"))

    return [answer]


def test_repeated_runs_are_skipped_in_replay_mode(project: pytest.Pytester, server: Server) -> None:
    project.makepyfile(test_agent=REPEATED)
    project.runpytest().assert_outcomes(passed=1, skipped=1)
    assert server.requests == []


def test_enough_passes(project: pytest.Pytester, server: Server) -> None:
    project.makepyfile(test_agent=REPEATED)
    server.replies = answers(3)
    result = project.runpytest("--agentcheck=record-new", "-s")
    result.assert_outcomes(passed=2)
    result.stdout.fnmatch_lines(
        [
            "*module down 1 20*",
            "test_agent.py::test_greets: 19 of 20 runs passed, which shows a pass rate of at least 80% "
            "with 90% confidence.",
        ]
    )
    assert not (project.path / "cassettes").exists()


def test_too_many_failures_stop_early(project: pytest.Pytester, server: Server) -> None:
    project.makepyfile(test_agent=REPEATED)
    server.replies = answers(3, 5)
    result = project.runpytest("--agentcheck=record-new")
    result.assert_outcomes(passed=1, failed=1)
    result.stdout.fnmatch_lines(
        [
            "3 of 5 runs passed. It takes 19 of 20 to show a pass rate of at least 80% with 90% confidence. "
            "Stopped after 5, as it could no longer succeed.",
            "The first run that failed was run 3:",
            "*AssertionError: assert 'Hm.' == 'Hello!'*",
        ]
    )
    assert len(server.requests) == 5


def test_the_failure_is_shown_when_one_is_already_too_many(project: pytest.Pytester, server: Server) -> None:
    project.makepyfile(test_agent=REPEATED.replace("runs=20, confidence=0.9", "runs=14"))
    server.replies = answers(1)
    result = project.runpytest("--agentcheck=record-new")
    result.assert_outcomes(passed=1, failed=1)
    result.stdout.fnmatch_lines(["0 of 1 runs passed. It takes 14 of 14*", "*assert 'Hm.' == 'Hello!'*"])


@pytest.mark.parametrize(("status", "counted"), [(529, False), (429, False), (400, True)])
def test_an_outage_is_not_a_failed_run(project: pytest.Pytester, server: Server, status: int, counted: bool) -> None:
    project.makepyfile(test_agent=REPEATED)
    server.replies = [Reply({"type": "error", "error": {"type": "x", "message": "No"}}, status=status)]
    result = project.runpytest("--agentcheck=record-new")
    result.assert_outcomes(passed=1, failed=1)
    expected = "0 of 2 runs passed.*" if counted else "Run 1 could not be completed, so there is no result."
    result.stdout.fnmatch_lines([expected])


def test_skips_and_broken_fixtures_end_the_repetition(project: pytest.Pytester) -> None:
    project.makepyfile(
        test_agent="""
import pytest

@pytest.fixture
def broken():
    raise OSError("no disk")

@pytest.fixture
def breaks_later():
    yield
    raise OSError("no disk later")

@pytest.mark.pass_rate(0.5, runs=5)
def test_skip():
    pytest.skip("not today")

@pytest.mark.pass_rate(0.5, runs=5)
def test_broken(broken):
    pass

@pytest.mark.pass_rate(0.5, runs=5)
def test_breaks_later(breaks_later):
    pass
"""
    )
    result = project.runpytest("--agentcheck=record-new")
    result.assert_outcomes(passed=1, skipped=1, errors=2)
    result.stdout.fnmatch_lines(["Run 1 could not be completed*", "*no disk*"])


def test_methods_get_a_new_instance_for_each_run(project: pytest.Pytester) -> None:
    project.makepyfile(
        test_agent="""
import pytest

class TestAgent:
    @pytest.mark.pass_rate(0.5, runs=5)
    def test_state(self):
        assert not hasattr(self, "seen")
        self.seen = True
"""
    )
    project.runpytest("--agentcheck=record-new").assert_outcomes(passed=1)


@pytest.mark.parametrize(
    ("arguments", "problem"),
    [
        ("0.9, runs=10", "10 runs cannot show a pass rate of 90% with 95% confidence*It takes at least 29."),
        ("1, runs=10", "*between 0 and 1*"),
        ("0.9", "*missing 1 required positional argument: 'runs'"),
    ],
)
def test_goals_that_cannot_be_reached_are_refused_in_every_mode(
    project: pytest.Pytester, arguments: str, problem: str
) -> None:
    project.makepyfile(test_agent=f"import pytest\n@pytest.mark.pass_rate({arguments})\ndef test_x(): pass\n")
    result = project.runpytest()
    assert result.ret == pytest.ExitCode.USAGE_ERROR
    result.stderr.fnmatch_lines([f"*test_agent.py::test_x: pass_rate(rate, runs, confidence=0.95): {problem}"])


def test_a_tool_failure_is_shown_with_the_run(project: pytest.Pytester, server: Server) -> None:
    server.replies = [Reply(tool("delete_all", {}))]
    project.makepyfile(
        test_agent="""
from agent import ask

def test_careful(trajectory):
    ask("Clean up")
    trajectory.assert_not_called("delete_all")
"""
    )
    result = project.runpytest("--agentcheck=record-new")
    result.stdout.fnmatch_lines(["E * user    Clean up", "E * 1 call    delete_all()   <-- not allowed"])
    result.stdout.no_fnmatch_line("*trajectory.py*")
    assert Path(project.path / "cassettes/test_agent/test_careful.yaml").exists()
