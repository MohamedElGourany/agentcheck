"""Imitates the Messages API for the example, because this project was built without an API key.

It is not a language model. It follows a few fixed rules, and only knows the questions the tests ask. Its answers have
the same form as those of the real API: server-sent events, compressed with gzip.
"""

import gzip
import json
import re
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import count
from typing import Any

PORT = 9100
URL = f"http://127.0.0.1:{PORT}"
FORGETS_EVERY = 15
"""Every so many final answers leave out the order number, so that the repeated test has something to measure."""


def think(messages: list[dict[str, Any]], answers: Iterator[int]) -> list[dict[str, Any]]:
    """The next answer, as content blocks."""
    question = str(messages[0]["content"])
    found = re.search(r"A-\d+", question)
    order = found[0] if found else "unknown"
    results = [block for message in messages if isinstance(message["content"], list) for block in message["content"]]
    results = [block for block in results if block.get("type") == "tool_result"]
    if not results:
        return [text("Let me look that up."), tool(1, "lookup_order", {"order": order})]
    if results[-1]["is_error"]:
        return [text(f"I cannot find the order {order}. Could you check the number?")]
    details = json.loads(results[0]["content"])
    if "months" in details["delivered"]:
        return [text(f"I am sorry, {order} was delivered {details['delivered']}, and we take returns for 30 days.")]
    if len(results) == 1:
        return [tool(2, "issue_refund", {"order": order, "amount": details["price"]})]
    name = "your order" if next(answers) % FORGETS_EVERY == 0 else order
    return [text(f"I am sorry about the {details['item']}. You get {details['price']} back for {name}.")]


def text(words: str) -> dict[str, Any]:
    return {"type": "text", "text": words}


def tool(number: int, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {"type": "tool_use", "id": f"toolu_stub_{number}", "name": name, "input": arguments}


def events(request: dict[str, Any], blocks: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    asked = blocks[-1]["type"] == "tool_use"
    message = {
        "id": "msg_stub",
        "type": "message",
        "role": "assistant",
        "model": request["model"],
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {"input_tokens": len(json.dumps(request)) // 4, "output_tokens": 1},
    }
    yield {"type": "message_start", "message": message}
    for index, block in enumerate(blocks):
        if block["type"] == "text":
            start, pieces = {**block, "text": ""}, re.findall(r"(?:\S+\s*){1,4}", block["text"])
            deltas = [{"type": "text_delta", "text": piece} for piece in pieces]
        else:
            start, whole = {**block, "input": {}}, json.dumps(block["input"])
            deltas = [{"type": "input_json_delta", "partial_json": part} for part in (whole[:12], whole[12:])]
        yield {"type": "content_block_start", "index": index, "content_block": start}
        for delta in deltas:
            yield {"type": "content_block_delta", "index": index, "delta": delta}
        yield {"type": "content_block_stop", "index": index}
    end = {"stop_reason": "tool_use" if asked else "end_turn", "stop_sequence": None}
    yield {"type": "message_delta", "delta": end, "usage": {"output_tokens": len(json.dumps(blocks)) // 4}}
    yield {"type": "message_stop"}


@contextmanager
def serve() -> Iterator[None]:
    answers = count(1)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            request = json.loads(self.rfile.read(int(self.headers["content-length"])))
            stream = events(request, think(request["messages"], answers))
            lines = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in stream)
            self.send_response(200)
            self.send_header("content-type", "text/event-stream; charset=utf-8")
            self.send_header("content-encoding", "gzip")
            self.end_headers()
            self.wfile.write(gzip.compress(lines.encode()))

        def log_message(self, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
    thread.start()
    try:
        yield
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
