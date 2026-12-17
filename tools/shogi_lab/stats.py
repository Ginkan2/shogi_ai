"""Statistical helpers for Shogi AI strength evaluation (win rate, CI, Elo, SPRT)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional


@dataclass
class MatchStats:
    wins: int
    losses: int
    draws: int
    total: int
    score: float
    elo_diff: Optional[float]
    elo_error_95: Optional[float]
    ci_low: float
    ci_high: float


def score_to_elo(score: float) -> Optional[float]:
    if score <= 0.0 or score >= 1.0:
        return None
    return -400.0 * math.log10(1.0 / score - 1.0)


def compute_match_stats(wins: int, losses: int, draws: int) -> MatchStats:
    total = wins + losses + draws
    if total == 0:
        return MatchStats(0, 0, 0, 0, 0.0, None, None, 0.0, 0.0)

    score = (wins + 0.5 * draws) / total

    # Trinomial variance for 95% confidence interval
    p_w = wins / total
    p_d = draws / total
    p_l = losses / total
    var = (
        p_w * (1.0 - score) ** 2
        + p_d * (0.5 - score) ** 2
        + p_l * (0.0 - score) ** 2
    )
    se = math.sqrt(var / total)
    z = 1.959963984540054  # 95% CI
    ci_low = max(0.0, score - z * se)
    ci_high = min(1.0, score + z * se)

    elo_diff = score_to_elo(score)
    elo_err: Optional[float] = None
    if elo_diff is not None and ci_low > 0.0 and ci_high < 1.0:
        e_low = score_to_elo(ci_low)
        e_high = score_to_elo(ci_high)
        if e_low is not None and e_high is not None:
            elo_err = (e_high - e_low) / 2.0

    return MatchStats(
        wins=wins,
        losses=losses,
        draws=draws,
        total=total,
        score=score,
        elo_diff=elo_diff,
        elo_error_95=elo_err,
        ci_low=ci_low,
        ci_high=ci_high,
    )
