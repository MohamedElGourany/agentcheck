"""A local HTTP server that gives the answers a test prepared."""

import gzip
import json
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


@dataclass
class Reply:
    body: Any = None
    """A dict is sent as JSON, a list as an event stream, and bytes as they are."""
    status: int = 200
    headers: dict[str, str] = field(default_factory=dict)
    gzip: bool = False


@dataclass
class Server:
    url: str
    replies: list[Reply | Callable[[Any], Reply]] = field(default_factory=list)
    requests: list[Any] = field(default_factory=list)


def text(text: str, **more: Any) -> dict[str, Any]:
    return message([{"type": "text", "text": text}], **more)


def tool(name: str, input: dict[str, Any], id: str = "toolu_1") -> dict[str, Any]:
    return message([{"type": "tool_use", "id": id, "name": name, "input": input}], stop_reason="tool_use")


def message(content: list[dict[str, Any]], stop_reason: str = "end_turn", tokens: int = 10) -> dict[str, Any]:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5-6",
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": tokens, "output_tokens": 5},
    }


def stream(answer: dict[str, Any], size: int = 4) -> list[dict[str, Any]]:
    """The events for a message, with its text and arguments cut into small pieces."""
    events: list[dict[str, Any]] = [
        {"type": "message_start", "message": {**answer, "content": [], "stop_reason": None}}
    ]
    for index, block in enumerate(answer["content"]):
        if block["type"] == "text":
            start, whole, delta = {"type": "text", "text": ""}, block["text"], ("text_delta", "text")
        else:
            start, whole, delta = (
                {**block, "input": {}},
                json.dumps(block["input"]),
                ("input_json_delta", "partial_json"),
            )
        events.append({"type": "content_block_start", "index": index, "content_block": start})
        for at in range(0, len(whole), size):
            piece = {"type": delta[0], delta[1]: whole[at : at + size]}
            events.append({"type": "content_block_delta", "index": index, "delta": piece})
        events.append({"type": "content_block_stop", "index": index})
    end = {"stop_reason": answer["stop_reason"], "stop_sequence": None}
    events.append({"type": "message_delta", "delta": end, "usage": {"output_tokens": 5}})
    return [*events, {"type": "message_stop"}]


@contextmanager
def serve() -> Iterator[Server]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self) -> None:
            content = self.rfile.read(int(self.headers.get("content-length", 0)))
            is_json = "json" in self.headers.get("content-type", "") and not self.headers.get("content-encoding")
            request = json.loads(content) if is_json else content
            server.requests.append(request)
            next_reply = server.replies.pop(0) if len(server.replies) > 1 else server.replies[0]
            reply = next_reply if isinstance(next_reply, Reply) else next_reply(request)
            kind, body = "application/octet-stream", reply.body
            if isinstance(body, dict):
                kind, body = "application/json", json.dumps(body).encode()
            elif isinstance(body, list):
                kind = "text/event-stream; charset=utf-8"
                body = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in body).encode()
            if reply.gzip:
                body = gzip.compress(body)
            self.send_response(reply.status)
            headers = {"content-type": kind, "request-id": "req_1", "x-noise": "1", **reply.headers}
            if reply.gzip:
                headers["content-encoding"] = "gzip"
            for name, value in {**headers, "content-length": str(len(body))}.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        do_GET = do_POST

        def log_message(self, *args: Any) -> None:
            pass

    http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    http.daemon_threads = True
    server = Server(f"http://127.0.0.1:{http.server_port}")
    thread = threading.Thread(target=http.serve_forever, kwargs={"poll_interval": 0.02})
    thread.start()
    try:
        yield server
    finally:
        http.shutdown()
        http.server_close()
        thread.join()
