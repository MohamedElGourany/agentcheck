"""The `agentcheck` command: list cassettes, read one, find those no test uses."""

import argparse
import contextlib
import io
import os
import sys
from collections.abc import Generator, Iterator, Sequence
from pathlib import Path

import pytest

from .cassette import Cassette, CassetteError, is_cassette, load
from .plugin import cassette_path, uses_cassette
from .recorder import relative
from .render import count, printable
from .trajectory import Trajectory

SKIP = {"node_modules", "__pycache__", "venv", "build", "dist", "site-packages"}


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agentcheck", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("list", help="list the cassettes in a folder")
    command.add_argument("folder", nargs="?", type=Path, default=Path())
    command = commands.add_parser("show", help="print a cassette as a conversation")
    command.add_argument("cassette", type=Path)
    command = commands.add_parser("unused", help="find cassettes that belong to no test, one path per line")
    command.add_argument("folder", nargs="?", type=Path, default=Path())
    options = parser.parse_args(arguments)
    try:
        if options.command == "show":
            status = show(options.cassette)
        elif not options.folder.is_dir():
            parser.error(f"{options.folder} is not a folder")
        else:
            status = list_all(options.folder) if options.command == "list" else find_unused(options.folder)
        sys.stdout.flush()
        return status
    except CassetteError as error:
        return _complain(str(error))
    except BrokenPipeError:
        # The reader, such as `head`, has seen enough. Without this, Python complains when it closes the output.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 0


def list_all(folder: Path) -> int:
    rows = [["RECORDED", "REQUESTS", "TURNS", "TOKENS", "CASSETTE"]]
    problems = []
    for path in find_cassettes(folder):
        try:
            cassette = load(path)
        except CassetteError as error:
            problems.append(str(error))
            continue
        run = Trajectory(cassette.interactions)
        numbers = (len(cassette.interactions), len(run.turns), run.total_tokens)
        rows.append([printable(cassette.recorded), *(f"{number:,}" for number in numbers), relative(path)])
    if len(rows) == 1 and not problems:
        print(f"No cassettes in {folder.resolve()}.")
        return 0
    widths = [max(len(row[column]) for row in rows) for column in range(4)]
    for row in rows:
        aligned = [cell.rjust(width) for cell, width in zip(row[1:4], widths[1:], strict=True)]
        print("  ".join([row[0].ljust(widths[0]), *aligned, row[4]]))
    for problem in problems:
        _complain(problem)
    return 1 if problems else 0


def show(path: Path) -> int:
    cassette = load(path)
    print(relative(path))
    for label, value in (("test", cassette.test), ("date", cassette.recorded), ("note", cassette.note)):
        if value:
            _print_field(label, value)
    for label, value in _describe_setup(cassette):
        _print_field(label, value)
    print()
    print(Trajectory(cassette.interactions))
    return 0


def _print_field(label: str, value: str) -> None:
    first, *rest = value.split("\n")
    print(f"     {label:<8}{printable(first)}".rstrip())
    for line in rest:
        print(f"{'':13}{printable(line)}".rstrip())


def _describe_setup(cassette: Cassette) -> Iterator[tuple[str, str]]:
    """The model, system prompt and tools, each time they change."""
    before: dict[str, str] = {}
    for interaction in cassette.interactions:
        body = interaction.request.body
        if body is None or body.kind != "json" or not isinstance(body.value, dict) or "messages" not in body.value:
            continue
        system = body.value.get("system") or ""
        if isinstance(system, list):
            system = "\n".join(str(block.get("text", "")) for block in system)
        tools = ", ".join(str(tool.get("name")) for tool in body.value.get("tools") or [])
        now = {"model": str(body.value.get("model", "")), "system": str(system), "tools": tools}
        yield from ((label, value or "none") for label, value in now.items() if before.get(label, "") != value)
        before = now


def find_unused(folder: Path) -> int:
    """Asks pytest which tests there are, and compares the cassettes they would use with those on disk.

    A cassette counts as unused only if pytest has read the module it belongs to, or if that module is gone.
    """
    paths = [path.resolve() for path in find_cassettes(folder)]
    if not paths:
        print(f"No cassettes in {folder.resolve()}.", file=sys.stderr)
        return 0
    # Named one by one, so that the result does not depend on `testpaths`.
    folders = sorted({path.parent.parent.parent for path in paths})
    collector = _Collector()
    output = io.StringIO()
    sys.path.insert(0, str(Path.cwd()))  # As `python -m pytest` does.
    with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
        status = pytest.main(["--collect-only", "-q", *map(str, folders)], plugins=[collector])
    if status not in (pytest.ExitCode.OK, pytest.ExitCode.NO_TESTS_COLLECTED):
        return _complain(f"{output.getvalue()}\nThe tests could not be read, so there is no way to tell.")
    unused = [path for path in paths if path not in collector.used and not _is_unread(path, collector)]
    unread = [path for path in paths if path not in collector.used and _is_unread(path, collector)]
    for path in unused:
        print(relative(path))
    for path in unread:
        _complain(f"Not checked, because pytest did not read its test module: {relative(path)}")
    _complain(f"{count(len(paths), 'cassette')}, {len(unused)} unused")
    return 1 if unused else 0


def _is_unread(cassette: Path, collector: "_Collector") -> bool:
    module = cassette.parent.parent.parent / f"{cassette.parent.name}.py"
    return module.exists() and module not in collector.modules


class _Collector:
    """A pytest plugin that notes the modules that were read and the cassettes their tests use."""

    def __init__(self) -> None:
        self.used: set[Path] = set()
        self.modules: set[Path] = set()

    @pytest.hookimpl(wrapper=True)
    def pytest_make_collect_report(
        self, collector: pytest.Collector
    ) -> Generator[None, pytest.CollectReport, pytest.CollectReport]:
        report = yield
        if isinstance(collector, pytest.Module) and report.passed:
            self.modules.add(collector.path.resolve())
        return report

    @pytest.hookimpl(tryfirst=True)
    def pytest_collection_modifyitems(self, items: list[pytest.Item]) -> None:
        """Comes before any test is deselected by a marker or a name."""
        self.used |= {cassette_path(item).resolve() for item in items if uses_cassette(item)}


def find_cassettes(folder: Path) -> list[Path]:
    found = []
    for root, folders, files in os.walk(folder):
        folders[:] = sorted(name for name in folders if name not in SKIP and not name.startswith("."))
        paths = [Path(root, name) for name in sorted(files) if name.endswith(".yaml") and not name.startswith(".")]
        found += [path for path in paths if is_cassette(path)]
    return found


def _complain(message: str) -> int:
    print(message, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
