"""Statistical helpers for Shogi AI strength evaluation (pentanomial/trinomial Elo, CI, SPRT)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple


Z_95 = 1.959963984540054
PENTA_SCORES: Tuple[float, float, float, float, float] = (0.0, 0.25, 0.5, 0.75, 1.0)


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
class PentanomialCounts:
    """Color-swapped 2-game opening pair outcomes from Engine A's perspective."""

    ll: int = 0     # 0.0 / 2 (Loss + Loss)
    ld: int = 0     # 0.5 / 2 (Loss + Draw)
    dd_wl: int = 0  # 1.0 / 2 (Draw + Draw or Win + Loss)
    wd: int = 0     # 1.5 / 2 (Win + Draw)
    ww: int = 0     # 2.0 / 2 (Win + Win)

    @property
    def pairs(self) -> int:
        return self.ll + self.ld + self.dd_wl + self.wd + self.ww

    def as_tuple(self) -> Tuple[int, int, int, int, int]:
        return (self.ll, self.ld, self.dd_wl, self.wd, self.ww)

    def add_pair(self, result_g1: str, result_g2: str) -> None:
        """Record a completed pair where each result is 'A', 'B', or 'DRAW'."""
        pts = 0
        for r in (result_g1, result_g2):
            if r == "A":
                pts += 2
            elif r == "DRAW":
                pts += 1
        if pts == 0:
            self.ll += 1
        elif pts == 1:
            self.ld += 1
        elif pts == 2:
            self.dd_wl += 1
        elif pts == 3:
            self.wd += 1
        else:
            self.ww += 1


@dataclass
class PentanomialStats:
    pairs: int
    games: int
    counts: PentanomialCounts
    score: float
    elo_diff: Optional[float]
    elo_error_95: Optional[float]
    ci_low: float
    ci_high: float
    pair_std: float


@dataclass
class SprtResult:
    llr: float
    lower_bound: float
    upper_bound: float
    elo0: float
    elo1: float
    status: str  # "H1_ACCEPTED", "H0_ACCEPTED", "CONTINUE"
    model: str = "trinomial"
    min_pairs: int = 0


def score_to_elo(score: float) -> Optional[float]:
    if score <= 0.0 or score >= 1.0:
        return None
    return -400.0 * math.log10(1.0 / score - 1.0)


def elo_to_score(elo: float) -> float:
    return 1.0 / (1.0 + 10.0 ** (-elo / 400.0))


def compute_match_stats(wins: int, losses: int, draws: int) -> MatchStats:
    """Game-level (trinomial) statistics."""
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
    ci_low = max(0.0, score - Z_95 * se)
    ci_high = min(1.0, score + Z_95 * se)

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


def compute_pentanomial_stats(counts: PentanomialCounts) -> PentanomialStats:
    """Pair-level (pentanomial) statistics that cancel per-opening color/eval bias."""
    n = counts.pairs
    if n == 0:
        return PentanomialStats(0, 0, counts, 0.0, None, None, 0.0, 0.0, 0.0)

    vals = counts.as_tuple()
    score = sum(c * x for c, x in zip(vals, PENTA_SCORES)) / n
    var = sum((c / n) * (x - score) ** 2 for c, x in zip(vals, PENTA_SCORES))
    se = math.sqrt(var / n)

    ci_low = max(0.0, score - Z_95 * se)
    ci_high = min(1.0, score + Z_95 * se)

    elo_diff = score_to_elo(score)
    elo_err: Optional[float] = None
    if elo_diff is not None and ci_low > 0.0 and ci_high < 1.0:
        e_low = score_to_elo(ci_low)
        e_high = score_to_elo(ci_high)
        if e_low is not None and e_high is not None:
            elo_err = (e_high - e_low) / 2.0

    return PentanomialStats(
        pairs=n,
        games=2 * n,
        counts=counts,
        score=score,
        elo_diff=elo_diff,
        elo_error_95=elo_err,
        ci_low=ci_low,
        ci_high=ci_high,
        pair_std=math.sqrt(var),
    )


def compute_pentanomial_sprt(
    counts: PentanomialCounts,
    elo0: float = 0.0,
    elo1: float = 20.0,
    alpha: float = 0.05,
    beta: float = 0.05,
    min_pairs: int = 25,
) -> SprtResult:
    """Generalized SPRT using the pentanomial model over completed opening pairs."""
    lower = math.log(beta / (1.0 - alpha))
    upper = math.log((1.0 - beta) / alpha)

    n_pairs = counts.pairs
    if n_pairs < 2:
        return SprtResult(0.0, lower, upper, elo0, elo1, "CONTINUE", "pentanomial", min_pairs)

    # Small Laplace smoothing across the 5 pair outcomes prevents zero variance on early pairs
    raw = counts.as_tuple()
    smoothed = [c + 0.5 for c in raw]
    n_s = sum(smoothed)

    mean = sum(c * x for c, x in zip(smoothed, PENTA_SCORES)) / n_s
    var = sum((c / n_s) * (x - mean) ** 2 for c, x in zip(smoothed, PENTA_SCORES))
    var = max(var, 1e-6)

    s0 = elo_to_score(elo0)
    s1 = elo_to_score(elo1)

    llr = n_pairs * (s1 - s0) * (2.0 * mean - s0 - s1) / (2.0 * var)

    if n_pairs < min_pairs:
        status = "CONTINUE"
    elif llr >= upper:
        status = "H1_ACCEPTED"
    elif llr <= lower:
        status = "H0_ACCEPTED"
    else:
        status = "CONTINUE"

    return SprtResult(
        llr=llr,
        lower_bound=lower,
        upper_bound=upper,
        elo0=elo0,
        elo1=elo1,
        status=status,
        model="pentanomial",
        min_pairs=min_pairs,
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
    """Compute Generalized SPRT log-likelihood ratio (legacy trinomial normal approximation)."""
    lower = math.log(beta / (1.0 - alpha))
    upper = math.log((1.0 - beta) / alpha)

    total = wins + losses + draws
    if total < 2:
        return SprtResult(0.0, lower, upper, elo0, elo1, "CONTINUE", "trinomial", 0)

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

    llr = total * (s1 - s0) * (2.0 * mean - s0 - s1) / (2.0 * var)

    if llr >= upper:
        status = "H1_ACCEPTED"
    elif llr <= lower:
        status = "H0_ACCEPTED"
    else:
        status = "CONTINUE"

    return SprtResult(
        llr=llr,
        lower_bound=lower,
        upper_bound=upper,
        elo0=elo0,
        elo1=elo1,
        status=status,
        model="trinomial",
        min_pairs=0,
    )
