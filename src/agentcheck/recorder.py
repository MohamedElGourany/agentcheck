"""Records what an agent sends to its model, or answers from an earlier recording."""

import sys
import sysconfig
import threading
from bisect import bisect
from collections.abc import Mapping
from contextlib import AbstractContextManager
from datetime import date
from itertools import count
from pathlib import Path
from types import TracebackType
from typing import Literal, Self

import httpx2
import pytest

from .body import chunks, decompress, parse
from .cassette import Cassette, Interaction, load
from .diff import changes, explain
from .options import Options
from .request import Reader, Request
from .trajectory import Trajectory
from .transport import Chunks, Pending, intercept

Mode = Literal["replay", "record", "live"]


class UnexpectedRequest(pytest.fail.Exception):  # type: ignore[misc, name-defined]
    """The agent sent a request that the cassette has no answer for.

    pytest's failures are not of type `Exception`. That matters here: API clients catch every `Exception`, try
    again and in the end report a connection error, and agents often catch that one. This one gets through.
    """


class Recorder:
    """Use it as a context manager. While it is open, it handles every request made with HTTPX2.

    replay: answers from the cassette, never from the network
    record: sends requests and keeps the answers. Call `save` to write them to the cassette
    live:   sends requests and keeps nothing on disk
    """

    def __init__(self, path: str | Path, mode: Mode = "replay", options: Options | None = None, test: str = "") -> None:
        self.path = Path(path)
        self.mode = mode
        self.options = options or Options()
        self.test = test
        self.problems: list[str] = []
        """Requests that could not be answered, even if the agent swallowed the error."""
        self._reader = Reader(self.options)
        self._seen: list[Interaction] = []
        self._order: list[int] = []
        self._numbers = count()
        self._lock = threading.Lock()
        self._exists = mode == "replay" and self.path.exists()
        self._tape = load(self.path).interactions if self._exists else []
        self._waiting = list(range(len(self._tape)))
        self._interception: AbstractContextManager[None] | None = None

    def __enter__(self) -> Self:
        self._interception = intercept(self)
        self._interception.__enter__()
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None
    ) -> None:
        if self._interception:
            self._interception.__exit__(kind, error, trace)

    @property
    def trajectory(self) -> Trajectory:
        """What the agent has done so far. It keeps up as the agent goes on."""
        return Trajectory(self._seen)

    @property
    def interactions(self) -> list[Interaction]:
        return list(self._seen)

    def save(self) -> None:
        note = self.options.note
        Cassette(self.interactions, self.test, date.today().isoformat(), note).save(self.path)

    def unplayed(self) -> str:
        """Describes the recorded requests that the agent did not make, or returns an empty string."""
        if not self._waiting:
            return ""
        numbers = ", ".join(str(index + 1) for index in self._waiting)
        return (
            f"The agent made fewer requests than recorded: {len(self._waiting)} of {len(self._tape)} "
            f"were never sent (number {numbers}).\n\n  cassette  {relative(self.path)}\n\n"
            f"{self._how_to_record()}\n"
            "If it varies how many requests are made, mark the test with @pytest.mark.cassette(allow_unplayed=True)."
        )

    # What the transport calls.

    def wants(self, request: httpx2.Request) -> bool:
        return request.url.host not in self.options.passthrough

    def before(self, request: httpx2.Request) -> httpx2.Response | Pending:
        with self._lock:
            sent = self._reader.read(request)
            if self.mode != "replay":
                return _Pending(self, next(self._numbers), sent)
            index = next((index for index in self._waiting if self._tape[index].request.key == sent.key), None)
            if index is None:
                message = self._explain(sent)
                self.problems.append(message)
                raise UnexpectedRequest(message, pytrace=False)
            self._waiting.remove(index)
            interaction = self._tape[index]
            self._seen.append(interaction)
        headers = dict(interaction.headers)
        if interaction.status in (408, 409, 429) or interaction.status >= 500:
            headers["retry-after-ms"] = "1"  # The client will retry. There is nothing to wait for.
        return httpx2.Response(interaction.status, headers=headers, stream=Chunks(list(chunks(interaction.body))))

    def _keep(self, number: int, request: Request, response: httpx2.Response, content: bytes) -> None:
        with self._lock:
            headers = {
                name: self._reader.redactor.text(response.headers[name])
                for name in self._reader_headers()
                if name in response.headers
            }
            encoding = response.headers.get("content-encoding", "")
            plain = decompress(content, encoding) if encoding else content
            if plain is None:
                # Kept as it came, together with the header that says how to read it.
                plain = content
                headers["content-encoding"] = encoding
            body = self._reader.redactor.body(parse(plain, response.headers.get("content-type", "")))
            # Answers can arrive in another order than the requests were sent.
            at = bisect(self._order, number)
            self._order.insert(at, number)
            self._seen.insert(at, Interaction(request, response.status_code, headers, body))

    def _reader_headers(self) -> list[str]:
        return [name.lower() for name in self.options.keep_headers]

    # Messages.

    def _explain(self, sent: Request) -> str:
        details = {"cassette": relative(self.path), "request": f"{sent.method} {sent.url}"}
        if place := _find_caller():
            details["sent from"] = place
        facts = _table(details)
        if not self._exists:
            return f"There is no recording for this test yet.\n\n{facts}\n\n{self._how_to_record('record-new')}"
        if any(interaction.request.key == sent.key for interaction in self._tape):
            problem = "The agent sent the same request more often than it was recorded."
            return f"{problem}\n\n{facts}\n\n{self._how_to_record()}"
        if not self._waiting:
            total = len(self._tape)
            return (
                f"The agent sent another request after all {total} recorded ones were answered.\n\n{facts}\n\n"
                f"Compared with the last recorded request:\n\n{explain(self._tape[-1].request, sent)}\n\n"
                f"{self._how_to_record()}"
            )
        nearest = min(self._waiting, key=lambda index: len(changes(self._tape[index].request, sent)))
        return (
            f"The agent sent a request that differs from the recorded one.\n\n{facts}\n\n"
            f"Compared with request {nearest + 1} of {len(self._tape)} (- recorded, + sent):\n\n"
            f"{explain(self._tape[nearest].request, sent)}\n\n{self._how_to_record()}"
        )

    def _how_to_record(self, mode: str = "rewrite") -> str:
        if not self.test:
            return 'To record it, use the same path with mode="record", and call save() at the end.'
        command = f"pytest '{self.test}' --agentcheck={mode}"
        if mode == "record-new":
            return f"To record it, which sends real requests:\n  {command}"
        return f"If this change is intended, record again, which sends real requests:\n  {command}"


class _Pending:
    def __init__(self, recorder: Recorder, number: int, request: Request) -> None:
        self._recorder = recorder
        self._number = number
        self._request = request

    def finish(self, response: httpx2.Response, content: bytes) -> None:
        self._recorder._keep(self._number, self._request, response, content)


def _table(facts: Mapping[str, str]) -> str:
    return "\n".join(f"  {name:<10}{value}" for name, value in facts.items())


def relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(Path.cwd()))
    except ValueError:
        return str(path)


_LIBRARIES = tuple({sysconfig.get_path(name) for name in ("stdlib", "platstdlib", "purelib", "platlib")})
_HERE = str(Path(__file__).parent)


def _find_caller() -> str:
    """The line in the project's own code that led to the request."""
    frame = sys._getframe(1)
    while frame:
        name = frame.f_code.co_filename
        if not name.startswith((*_LIBRARIES, _HERE, "<")) and "site-packages" not in name:
            return f"{relative(Path(name))}:{frame.f_lineno} in {frame.f_code.co_name}"
        if frame.f_back is None:
            break
        frame = frame.f_back
    return ""
