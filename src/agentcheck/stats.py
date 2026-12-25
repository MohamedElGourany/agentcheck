"""How many runs have to pass before luck is an unlikely explanation.

This is the exact binomial test, which is the same as asking for the lower end of a one-sided Clopper-Pearson
interval. The Wilson interval is better known, but too generous for the high pass rates that tests ask for: after 11
passes in 11 runs it reports at least 80% with 95% confidence, although an agent that is right 80% of the time gets
there in 8.6% of all cases. The exact test asks for 14.
"""

import math


def chance_of(passed: int, runs: int, rate: float) -> float:
    """The chance of at least `passed` passes if each run passes with probability `rate`."""
    if passed <= 0 or rate >= 1:
        return 1.0
    if rate <= 0:
        return 0.0
    ways = math.lgamma(runs + 1)
    return math.fsum(
        math.exp(
            ways - math.lgamma(k + 1) - math.lgamma(runs - k + 1) + k * math.log(rate) + (runs - k) * math.log1p(-rate)
        )
        for k in range(passed, runs + 1)
    )


def passes_needed(runs: int, rate: float, confidence: float) -> int | None:
    """The fewest passes that show a pass rate of at least `rate`, or None if even `runs` passes do not."""
    needed = None
    for passed in range(runs, 0, -1):
        if chance_of(passed, runs, rate) > 1 - confidence:
            break
        needed = passed
    return needed


def runs_needed(rate: float, confidence: float) -> int:
    """The fewest runs that can show a pass rate of at least `rate`, if all of them pass."""
    return math.ceil(math.log(1 - confidence) / math.log(rate))
