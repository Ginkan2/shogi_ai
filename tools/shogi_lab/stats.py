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


@dataclass
class SprtResult:
    llr: float
    lower_bound: float
    upper_bound: float
    elo0: float
    elo1: float
    status: str  # "H1_ACCEPTED", "H0_REJECTED", "CONTINUE"


def score_to_elo(score: float) -> Optional[float]:
    if score <= 0.0 or score >= 1.0:
        return None
    return -400.0 * math.log10(1.0 / score - 1.0)


def elo_to_score(elo: float) -> float:
    return 1.0 / (1.0 + 10.0 ** (-elo / 400.0))


def compute_match_stats(wins: int, losses: int, draws: int) -> MatchStats:
    total = wins + losses + draws
    if total == 0:
        return MatchStats(0, 0, 0, 0, 0.0, None, None, 0.0, 0.0)

    score = (wins + 0.5 * draws) / total

    p_w = wins / total
    p_d = draws / total
    p_l = losses / total
    var = (
        p_w * (1.0 - score) ** 2
        + p_d * (0.5 - score) ** 2
        + p_l * (0.0 - score) ** 2
    )
    se = math.sqrt(var / total)
    z = 1.959963984540054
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


def compute_sprt(
    wins: int,
    losses: int,
    draws: int,
    elo0: float = 0.0,
    elo1: float = 20.0,
    alpha: float = 0.05,
    beta: float = 0.05,
) -> SprtResult:
    """Compute Generalized SPRT log-likelihood ratio (trinomial normal approximation)."""
    lower = math.log(beta / (1.0 - alpha))
    upper = math.log((1.0 - beta) / alpha)

    total = wins + losses + draws
    if total < 2:
        return SprtResult(0.0, lower, upper, elo0, elo1, "CONTINUE")

    # Apply tiny Laplace smoothing to avoid zero variance on small samples
    w = wins + 0.5
    d = draws + 0.5
    l = losses + 0.5
    n = w + d + l

    mean = (w + 0.5 * d) / n
    var = (
        (w / n) * (1.0 - mean) ** 2
        + (d / n) * (0.5 - mean) ** 2
        + (l / n) * (0.0 - mean) ** 2
    )
    var = max(var, 1e-6)

    s0 = elo_to_score(elo0)
    s1 = elo_to_score(elo1)

    # GSPRT LLR = N * (s1 - s0) * (2 * mean - s0 - s1) / (2 * var)
    llr = total * (s1 - s0) * (2.0 * mean - s0 - s1) / (2.0 * var)

    if llr >= upper:
        status = "H1_ACCEPTED"
    elif llr <= lower:
        status = "H0_REJECTED"
    else:
        status = "CONTINUE"

    return SprtResult(
        llr=llr,
        lower_bound=lower,
        upper_bound=upper,
        elo0=elo0,
        elo1=elo1,
        status=status,
    )
