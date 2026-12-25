from collections.abc import Iterator

import pytest
import stub_server

from agentcheck import Options


@pytest.fixture(scope="session")
def agentcheck_options() -> Options:
    return Options(note="Recorded against examples/refunds/stub_server.py. No language model wrote these answers.")


@pytest.fixture(scope="session")
def server(request: pytest.FixtureRequest) -> Iterator[None]:
    """Starts the stub, but only to record. In replay mode nothing listens on its port."""
    if request.config.getoption("--agentcheck") == "replay":
        yield
    else:
        with stub_server.serve():
            yield


@pytest.fixture(autouse=True)
def use_the_stub(server: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_BASE_URL", stub_server.URL)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-key")  # A real key must not go to the stub.
    monkeypatch.delenv("AGENT_MODEL", raising=False)
