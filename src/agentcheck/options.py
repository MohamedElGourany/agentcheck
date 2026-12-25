"""What a project can change about how cassettes are recorded and compared."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Options:
    """Return one of these from an `agentcheck_options` fixture in `conftest.py`."""

    secrets: Sequence[str] = ()
    """Extra regular expressions for text that must never reach a cassette. Matches become `[secret]`."""

    replace: Mapping[str, str] = field(default_factory=dict)
    """Regular expressions and their replacements, for request text that changes on every run, like a date."""

    ignore: Sequence[str] = ()
    """Parts of the request body to leave out, like `metadata.user_id` or `messages.*.id`."""

    match_headers: Sequence[str] = ("anthropic-version", "anthropic-beta")
    """Request headers that are stored and compared. All others are left out."""

    keep_headers: Sequence[str] = ("content-type", "request-id", "retry-after", "retry-after-ms", "x-should-retry")
    """Response headers that are stored."""

    passthrough: Sequence[str] = ()
    """Hosts to leave alone, like `localhost` when a tool talks to a server the test starts."""

    note: str = ""
    """A sentence to put at the top of every cassette."""
