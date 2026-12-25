from collections.abc import Iterator

import pytest
from server import Server, serve

pytest_plugins = ["pytester"]


@pytest.fixture
def server() -> Iterator[Server]:
    with serve() as server:
        yield server


@pytest.fixture(autouse=True)
def not_in_ci(monkeypatch: pytest.MonkeyPatch) -> None:
    """The tests for recording have to run in CI too."""
    monkeypatch.delenv("CI", raising=False)
