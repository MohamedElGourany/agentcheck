import math

import pytest

from agentcheck.stats import chance_of, lower_bound, passes_needed, runs_needed


def test_chance_against_the_definition() -> None:
    exact = sum(math.comb(20, k) * 0.7**k * 0.3 ** (20 - k) for k in range(15, 21))
    assert chance_of(15, 20, 0.7) == pytest.approx(exact)
    assert chance_of(0, 20, 0.7) == 1
    assert chance_of(900, 1000, 0.9) == pytest.approx(0.54, abs=0.02)


@pytest.mark.parametrize(
    ("passed", "runs", "bound"),
    # For all runs passed the bound is alpha ** (1 / n). The others are the lower ends of 90% two-sided
    # Clopper-Pearson intervals, as in published tables.
    [(10, 10, 0.05**0.1), (59, 59, 0.05 ** (1 / 59)), (5, 10, 0.2224), (0, 10, 0.0)],
)
def test_lower_bound(passed: int, runs: int, bound: float) -> None:
    assert lower_bound(passed, runs, 0.95) == pytest.approx(bound, abs=1e-4)


@pytest.mark.parametrize("rate", [0.5, 0.8, 0.9, 0.99])
@pytest.mark.parametrize("runs", [1, 10, 30, 100])
def test_an_agent_at_the_required_rate_rarely_passes(rate: float, runs: int) -> None:
    """The promise behind `confidence`: at most 5% of the time by luck. And no stricter than that needs."""
    needed = passes_needed(runs, rate, 0.95)
    if needed is None:
        assert runs < runs_needed(rate, 0.95)
        return
    assert runs >= runs_needed(rate, 0.95)
    assert chance_of(needed, runs, rate) <= 0.05 < chance_of(needed - 1, runs, rate)
    assert lower_bound(needed, runs, 0.95) >= rate > lower_bound(needed - 1, runs, 0.95)


def test_numbers_in_the_documentation() -> None:
    assert chance_of(11, 11, 0.8) == pytest.approx(0.086, abs=0.0005)
    assert runs_needed(0.8, 0.95) == 14
    assert [passes_needed(runs, 0.8, 0.95) for runs in (10, 14, 20, 30, 50)] == [None, 14, 20, 28, 45]
