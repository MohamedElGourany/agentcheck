import base64
from pathlib import Path
from typing import Any

import anthropic
import httpx2
import pytest
from server import Reply, Server, message, stream, text

from agentcheck import Options, Recorder
from agentcheck.body import Body
from agentcheck.redact import MASK, Redactor

KEY = "company-gateway-key-42"
GITHUB = "ghp_" + "a1B2" * 9


def record(path: Path, server: Server, options: Options | None = None, **more: Any) -> str:
    client = anthropic.Anthropic(api_key=KEY, base_url=server.url)
    with Recorder(path, "record", options) as recorder:
        settings: dict[str, Any] = {"model": "m", "max_tokens": 9, "messages": [{"role": "user", "content": "Hi"}]}
        client.messages.create(**{**settings, **more})
    recorder.save()
    return path.read_text()


def test_the_key_is_not_written_even_if_the_server_repeats_it(server: Server, tmp_path: Path) -> None:
    server.replies = [Reply(text(f"Your key is {KEY}."), headers={"request-id": KEY, "set-cookie": "session=1"})]
    written = record(tmp_path / "a.yaml", server, system=f"The key is {KEY}")
    assert KEY not in written
    assert "Your key is [secret]." in written
    for name in ("x-api-key", "authorization", "set-cookie", "x-noise", "user-agent"):
        assert name not in written


def test_known_formats_and_own_patterns(server: Server, tmp_path: Path) -> None:
    server.replies = [Reply(text(f"Use {GITHUB} for customer CH-1234."))]
    written = record(tmp_path / "a.yaml", server, Options(secrets=[r"CH-\d+"]), system="Customer CH-1234")
    assert f"Use {MASK} for customer {MASK}." in written
    assert "CH-1234" not in written


def test_a_secret_split_over_a_stream(server: Server, tmp_path: Path) -> None:
    answer = message(
        [
            {"type": "text", "text": f"It is {GITHUB}, and again {GITHUB}."},
            {"type": "tool_use", "id": "t", "name": "login", "input": {"password": "correct horse", "user": "sam"}},
        ]
    )
    server.replies = [Reply(stream(answer, size=3))]
    client = anthropic.Anthropic(api_key=KEY, base_url=server.url)

    def act() -> anthropic.types.Message:
        with client.messages.stream(model="m", max_tokens=9, messages=[]) as events:
            return events.get_final_message()

    with Recorder(tmp_path / "a.yaml", "record") as recorder:
        assert GITHUB in str(act())  # The agent itself still gets the real answer.
    recorder.save()
    with Recorder(tmp_path / "a.yaml"):
        replayed = act()
    assert replayed.content[0].text == f"It is {MASK}, and again {MASK}."
    assert replayed.content[1].input == {"password": MASK, "user": "sam"}
    for piece in ("a1B", "2a1", "ghp", "orr", "t h"):
        assert piece not in (tmp_path / "a.yaml").read_text()


@pytest.mark.parametrize(
    ("value", "masked"),
    [
        ({"password": "hunter2", "max_tokens": 5}, {"password": MASK, "max_tokens": 5}),
        ({"properties": {"password": {"type": "string"}}}, {"properties": {"password": {"type": "string"}}}),
        ({"content": '{"user": "sam", "api_key": "a\\"b"}'}, {"content": f'{{"user": "sam", "api_key": "{MASK}"}}'}),
        (["Bearer eyJhbGciOiJI.eyJzdWIiOiIx.SflKxwRJSMeK"], [f"Bearer {MASK}"]),
        ("-----BEGIN RSA PRIVATE KEY-----\nMII\n-----END RSA PRIVATE KEY-----\n", f"{MASK}\n"),
        ("the task-based skeleton of the disk-usage-report-generator", None),
    ],
)
def test_what_is_masked(value: Any, masked: Any) -> None:
    assert Redactor().body(Body("json", value)) == Body("json", value if masked is None else masked)


def test_form_data_and_files(server: Server, tmp_path: Path) -> None:
    server.replies = [Reply({"access_token": "short", "expires_in": 60})]

    def act() -> None:
        httpx2.post(f"{server.url}/token?api_key=abc", data={"client_secret": "s3cret", "scope": "read"})
        httpx2.post(
            f"{server.url}/files", files={"file": ("a.bin", b"\xff\x00" + KEY.encode())}, headers={"x-api-key": KEY}
        )

    with Recorder(tmp_path / "a.yaml", "record") as recorder:
        act()
    recorder.save()
    written = (tmp_path / "a.yaml").read_text()
    for secret in ("s3cret", "short", "api_key=abc"):
        assert secret not in written
    assert "scope=read" in written
    with Recorder(tmp_path / "a.yaml"):
        act()  # The boundary between the parts of a file upload is different every time.
    file = recorder.interactions[1].request.body
    assert file is not None and file.kind == "base64"
    assert KEY.encode() not in base64.b64decode(file.value)
