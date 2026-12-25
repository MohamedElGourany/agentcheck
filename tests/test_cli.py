import os
import subprocess
import sys
from pathlib import Path

import pytest

from agentcheck import Cassette, Interaction
from agentcheck.body import Body
from agentcheck.request import Request


def agentcheck(folder: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "agentcheck.cli", *arguments], cwd=folder, capture_output=True, text=True
    )


def add_cassette(path: Path, system: str = "Be brief.") -> None:
    settings = {
        "model": "m",
        "system": system,
        "tools": [{"name": "find"}],
        "messages": [{"role": "user", "content": "Hi"}],
    }
    usage = {"input_tokens": 1200, "output_tokens": 34}
    answer = {
        "type": "message",
        "content": [{"type": "text", "text": "Hello!"}],
        "stop_reason": "end_turn",
        "usage": usage,
    }
    request = Request("POST", "https://api.example.com/v1/messages", {}, Body("json", settings))
    Cassette(
        [Interaction(request, 200, {}, Body("json", answer))], "test_a.py::test_one", "2026-12-25", "A note."
    ).save(path)


@pytest.fixture
def project(tmp_path: Path) -> Path:
    (tmp_path / "pyproject.toml").write_text(
        '[tool.pytest.ini_options]\ntestpaths = ["elsewhere"]\naddopts = "-m fast"\n'
    )
    (tmp_path / "test_a.py").write_text(
        """
import pytest

def test_one(cassette): pass
def test_plain(): pass

@pytest.mark.cassette
@pytest.mark.parametrize("word", ["a", "b"])
def test_marked(word): pass
"""
    )
    for name in ("test_one", "test_marked-a", "test_marked-b", "test_marked-c", "test_plain"):
        add_cassette(tmp_path / f"cassettes/test_a/{name}.yaml")
    add_cassette(tmp_path / "cassettes/test_gone/test_x.yaml")
    (tmp_path / "cassettes/test_a/other.yaml").write_text("version: 1\ninteractions: []\n")  # From another tool.
    return tmp_path


def test_list(project: Path) -> None:
    result = agentcheck(project, "list")
    lines = result.stdout.splitlines()
    assert lines[0].split() == ["RECORDED", "REQUESTS", "TURNS", "TOKENS", "CASSETTE"]
    assert "2026-12-25         1      1   1,234  cassettes/test_a/test_one.yaml" in lines
    assert len(lines) == 7
    assert result.returncode == 0


def test_list_names_a_damaged_cassette_and_goes_on(project: Path) -> None:
    (project / "cassettes/test_a/test_one.yaml").write_text("agentcheck: 1\ninteractions: [")
    result = agentcheck(project, "list")
    assert result.returncode == 1
    assert "Cannot read cassettes/test_a/test_one.yaml" in result.stderr
    assert "test_plain.yaml" in result.stdout


def test_show(project: Path) -> None:
    add_cassette(project / "a.yaml", system="One.\nTwo. \x1b[31m")
    result = agentcheck(project, "show", "a.yaml")
    assert result.stdout == (
        """\
a.yaml
     test    test_a.py::test_one
     date    2026-12-25
     note    A note.
     model   m
     system  One.
             Two. \\x1b[31m
     tools   find

     user    Hi
   1 agent   Hello!
     total   1 turn, 1,200 tokens in, 34 out
"""
    )


def test_show_without_a_cassette(tmp_path: Path) -> None:
    result = agentcheck(tmp_path, "show", "missing.yaml")
    assert (result.returncode, result.stdout) == (1, "")
    assert result.stderr.startswith("Cannot read missing.yaml")


def test_unused(project: Path) -> None:
    result = agentcheck(project, "unused")
    assert result.stdout.splitlines() == [
        "cassettes/test_a/test_marked-c.yaml",
        "cassettes/test_a/test_plain.yaml",
        "cassettes/test_gone/test_x.yaml",
    ]
    assert result.stderr == "6 cassettes, 3 unused\n"
    assert result.returncode == 1
    for path in result.stdout.splitlines():
        os.unlink(project / path)
    assert agentcheck(project, "unused").returncode == 0


def test_unused_does_not_guess(project: Path) -> None:
    (project / "test_a.py").write_text("import pytest\npytest.skip('not here', allow_module_level=True)\n")
    result = agentcheck(project, "unused")
    assert result.stdout.splitlines() == ["cassettes/test_gone/test_x.yaml"]
    assert "Not checked, because pytest did not read its test module: cassettes/test_a/test_one.yaml" in result.stderr

    (project / "test_a.py").write_text("import something_that_is_not_installed\n")
    result = agentcheck(project, "unused")
    assert (result.returncode, result.stdout) == (1, "")
    assert "something_that_is_not_installed" in result.stderr
    assert "no way to tell" in result.stderr


def test_unused_with_parallel_tests_configured(project: Path) -> None:
    (project / "pyproject.toml").write_text('[tool.pytest.ini_options]\naddopts = "-n 2"\n')
    assert len(agentcheck(project, "unused").stdout.splitlines()) == 3


def test_output_to_a_closed_pipe(project: Path) -> None:
    command = f"'{sys.executable}' -m agentcheck.cli show cassettes/test_a/test_one.yaml | true"
    result = subprocess.run(command, shell=True, cwd=project, capture_output=True, text=True)
    assert result.stderr == ""
