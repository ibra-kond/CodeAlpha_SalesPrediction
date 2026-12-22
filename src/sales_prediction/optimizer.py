"""Budget allocation: best predicted sales for a fixed total, within limits per channel."""

from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np
import pandas as pd

from .config import CHANNELS
from .messages import message

Limits = Mapping[str, tuple[float, float]]
TOLERANCE = 1e-9


class BudgetError(ValueError):
    """The request has no feasible allocation inside the observed domain."""


def check_request(total: float, limits: Limits, domain: Limits, lang: str = "en") -> None:
    """Refuse limits outside the observed range and impossible totals."""
    problems = []
    for channel in CHANNELS:
        low, high = limits[channel]
        if low > high:
            problems.append(message("min_max", lang, column=channel, low=low, high=high))
        seen_low, seen_high = domain[channel]
        if low < seen_low - TOLERANCE or high > seen_high + TOLERANCE:
            problems.append(message("domain", lang, column=channel, low=seen_low, high=seen_high))
    if problems:
        raise BudgetError("; ".join(problems))
    lowest = sum(limits[c][0] for c in CHANNELS)
    highest = sum(limits[c][1] for c in CHANNELS)
    if not lowest - TOLERANCE <= total <= highest + TOLERANCE:
        raise BudgetError(message("total", lang, value=total, low=lowest, high=highest))


def optimise(
    predict: Callable[[pd.DataFrame], np.ndarray],
    total: float,
    limits: Limits,
    points: int = 81,
    rounds: int = 5,
) -> dict[str, float]:
    """Search a grid on two channels (the third takes the rest), then zoom on the best point.

    A grid works for any model, including trees, and always respects the total and the limits.
    """
    first, second, last = CHANNELS
    (a_low, a_high), (b_low, b_high), (c_low, c_high) = (limits[c] for c in CHANNELS)
    a_range, b_range = (a_low, a_high), (b_low, b_high)
    best: tuple[float, float, float] | None = None
    best_value = -np.inf
    for _ in range(rounds):
        a, b = np.meshgrid(np.linspace(*a_range, points), np.linspace(*b_range, points))
        a, b = a.ravel(), b.ravel()
        # Points on the edges of the last channel are added so that the optimum is not missed.
        a_all = np.concatenate([a, a, a])
        b_all = np.concatenate([b, total - a - c_low, total - a - c_high])
        c_all = total - a_all - b_all
        valid = (
            (b_all >= b_low - TOLERANCE)
            & (b_all <= b_high + TOLERANCE)
            & (c_all >= c_low - TOLERANCE)
            & (c_all <= c_high + TOLERANCE)
        )
        if valid.any():
            grid = pd.DataFrame(
                {
                    first: a_all[valid],
                    second: np.clip(b_all[valid], b_low, b_high),
                    last: np.clip(c_all[valid], c_low, c_high),
                }
            )
            values = predict(grid)
            i = int(np.argmax(values))
            if values[i] > best_value:
                best_value = float(values[i])
                best = tuple(float(v) for v in grid.iloc[i])
        if best is None:  # very narrow feasible area: refine the grid and try again
            points *= 3
            continue
        a_span = 2 * (a_range[1] - a_range[0]) / (points - 1)
        b_span = 2 * (b_range[1] - b_range[0]) / (points - 1)
        a_range = max(a_low, best[0] - a_span), min(a_high, best[0] + a_span)
        b_range = max(b_low, best[1] - b_span), min(b_high, best[1] + b_span)
    if best is None:
        best = _any_feasible(total, limits)
    return dict(zip(CHANNELS, best, strict=True))


def _any_feasible(total: float, limits: Limits) -> tuple[float, float, float]:
    """Minimum everywhere, then the rest in channel order."""
    rest = total - sum(limits[c][0] for c in CHANNELS)
    out = []
    for channel in CHANNELS:
        low, high = limits[channel]
        extra = min(rest, high - low)
        out.append(low + extra)
        rest -= extra
    return tuple(out)
