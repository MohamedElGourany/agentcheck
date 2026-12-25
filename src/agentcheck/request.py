"""The part of a request that decides which recording answers it."""

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

import httpx2

from .body import Body, decompress, parse
from .options import Options
from .redact import MASK, SECRET_URL_NAMES, Redactor

# The order in which keys are written, so that a recording reads well and does not change when a dict is built
# in another order. Keys in neither list go in between, by name.
FIRST_KEYS = ("type", "role", "id", "tool_use_id", "name", "model", "max_tokens", "description", "text")
LAST_KEYS = ("input", "input_schema", "content", "system", "tools", "messages")

URL_SAFE = "[]/:,*"


@dataclass(frozen=True)
class Request:
    method: str
    url: str
    headers: Mapping[str, str]
    body: Body | None

    @property
    def key(self) -> str:
        """Two requests with the same key are the same request."""
        body = self.body and [self.body.kind, self.body.value]
        return canonical([self.method, self.url, dict(self.headers), body])


class Reader:
    """Reads requests as they are sent, and leaves out what differs from run to run or must stay private."""

    def __init__(self, options: Options) -> None:
        self.redactor = Redactor(options.secrets)
        self._headers = [name.lower() for name in options.match_headers]
        self._replace = [(re.compile(pattern), text) for pattern, text in options.replace.items()]
        self._ignore = [path.split(".") for path in options.ignore]

    def read(self, request: httpx2.Request) -> Request:
        """The request's content must have been read already."""
        self.redactor.learn(request.headers)
        content, content_type = request.content, request.headers.get("content-type", "")
        if encoding := request.headers.get("content-encoding"):
            content = decompress(content, encoding) or content
        content = _fix_boundary(content, content_type)
        body = self.redactor.body(parse(content, content_type))
        if body and body.kind == "json":
            value = body.value
            for path in self._ignore:
                value = _without(value, path)
            body = Body("json", in_order(self._replaced(value)))
        elif body and body.kind == "text":
            body = Body("text", self._replaced(body.value))
        headers = {}
        for name in self._headers:
            if name in request.headers:
                values = sorted(part.strip() for part in request.headers[name].split(","))
                headers[name] = self.redactor.text(",".join(values))
        return Request(request.method, self._url(request.url), headers, body)

    def _url(self, url: httpx2.URL) -> str:
        params = sorted(
            (name, MASK if name.lower() in SECRET_URL_NAMES else value) for name, value in url.params.multi_items()
        )
        text = str(url.copy_with(username=None, password=None, query=None, fragment=None))
        if params:
            text += "?" + "&".join(f"{quote(name, URL_SAFE)}={quote(value, URL_SAFE)}" for name, value in params)
        replaced: str = self._replaced(self.redactor.text(text))
        return replaced

    def _replaced(self, value: Any) -> Any:
        if isinstance(value, str):
            for pattern, text in self._replace:
                value = pattern.sub(text, value)
        elif isinstance(value, list):
            return [self._replaced(item) for item in value]
        elif isinstance(value, dict):
            return {name: self._replaced(item) for name, item in value.items()}
        return value


def canonical(value: Any) -> str:
    """The same text for values that mean the same in JSON: key order does not count, nor does 1 against 1.0."""
    return json.dumps(_plain_numbers(value), sort_keys=True, ensure_ascii=False)


def _plain_numbers(value: Any) -> Any:
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, list):
        return [_plain_numbers(item) for item in value]
    if isinstance(value, dict):
        return {name: _plain_numbers(item) for name, item in value.items()}
    return value


def in_order(value: Any) -> Any:
    if isinstance(value, list):
        return [in_order(item) for item in value]
    if isinstance(value, dict):
        return {name: in_order(value[name]) for name in sorted(value, key=_position)}
    return value


def _position(name: str) -> tuple[int, str]:
    if name in FIRST_KEYS:
        return FIRST_KEYS.index(name), ""
    if name in LAST_KEYS:
        return len(FIRST_KEYS) + 1 + LAST_KEYS.index(name), ""
    return len(FIRST_KEYS), name


def _without(value: Any, path: Sequence[str]) -> Any:
    """A copy without the values at a path. `*` stands for every item of a list or dict."""
    if not path:
        return value
    if isinstance(value, dict):
        kept = {name: item for name, item in value.items() if len(path) > 1 or path[0] not in ("*", name)}
        return {
            name: _without(item, path[1:]) if len(path) > 1 and path[0] in ("*", name) else item
            for name, item in kept.items()
        }
    if isinstance(value, list):
        return [
            _without(item, path[1:]) if len(path) > 1 and path[0] in ("*", str(index)) else item
            for index, item in enumerate(value)
            if len(path) > 1 or path[0] not in ("*", str(index))
        ]
    return value


def _fix_boundary(content: bytes, content_type: str) -> bytes:
    """File uploads separate their parts with a random string. Swap it for a fixed one."""
    match = re.search(r'multipart/[^;]+;.*boundary="?([^";]+)"?', content_type)
    return content.replace(match[1].encode(), b"boundary") if match else content
