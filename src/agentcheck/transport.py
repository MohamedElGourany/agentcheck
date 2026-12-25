"""Puts a recorder between HTTPX2 and the network.

Both transport classes are patched, not a client, so an agent needs no change: it can create its own client,
at any time and in any thread, and use the sync or the async one.
"""

import threading
from collections.abc import AsyncIterator, Iterator, Sequence
from contextlib import contextmanager
from typing import Protocol
from unittest.mock import patch

import httpx2

_send = httpx2.HTTPTransport.handle_request
_send_async = httpx2.AsyncHTTPTransport.handle_async_request

_lock = threading.Lock()
_active: "Interceptor | None" = None


class Interceptor(Protocol):
    def wants(self, request: httpx2.Request) -> bool: ...

    def before(self, request: httpx2.Request) -> "httpx2.Response | Pending":
        """Answers the request, or returns where to put the real answer."""


class Pending(Protocol):
    def finish(self, response: httpx2.Response, content: bytes) -> None: ...


class Chunks(httpx2.SyncByteStream, httpx2.AsyncByteStream):
    """A response body that is already here, for sync and async clients."""

    def __init__(self, chunks: Sequence[bytes]) -> None:
        self._chunks = chunks

    def __iter__(self) -> Iterator[bytes]:
        yield from self._chunks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield chunk


@contextmanager
def intercept(interceptor: Interceptor) -> Iterator[None]:
    global _active
    with _lock:
        if _active is not None:
            raise RuntimeError("Only one cassette can be in use at a time. Run tests in parallel with pytest-xdist.")
        _active = interceptor
    try:
        with (
            patch.object(httpx2.HTTPTransport, "handle_request", _handle),
            patch.object(httpx2.AsyncHTTPTransport, "handle_async_request", _handle_async),
        ):
            yield
    finally:
        _active = None


def _handle(transport: httpx2.HTTPTransport, request: httpx2.Request) -> httpx2.Response:
    active = _active
    if active is None or not active.wants(request):
        return _send(transport, request)
    request.read()
    answer = active.before(request)
    if isinstance(answer, httpx2.Response):
        return answer
    response = _send(transport, request)
    # The whole answer is read here, even if the agent will stop halfway, so that a recording is never cut short.
    try:
        content = b"".join(response.iter_raw())
    finally:
        response.close()
    answer.finish(response, content)
    return _with_content(response, content)


async def _handle_async(transport: httpx2.AsyncHTTPTransport, request: httpx2.Request) -> httpx2.Response:
    active = _active
    if active is None or not active.wants(request):
        return await _send_async(transport, request)
    await request.aread()
    answer = active.before(request)
    if isinstance(answer, httpx2.Response):
        return answer
    response = await _send_async(transport, request)
    try:
        content = b"".join([chunk async for chunk in response.aiter_raw()])
    finally:
        await response.aclose()
    answer.finish(response, content)
    return _with_content(response, content)


def _with_content(response: httpx2.Response, content: bytes) -> httpx2.Response:
    return httpx2.Response(
        response.status_code, headers=response.headers, stream=Chunks([content]), extensions=response.extensions
    )
