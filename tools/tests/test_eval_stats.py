"""Unit tests for pentanomial statistics, pentanomial SPRT, and opening extraction."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from shogi_lab.openings import extract_balanced_openings
from shogi_lab.stats import (
    PentanomialCounts,
    compute_match_stats,
    compute_pentanomial_sprt,
    compute_pentanomial_stats,
)


class TestPentanomialStats(unittest.TestCase):
    def test_biased_openings_reduce_variance_vs_trinomial(self) -> None:
        # 50 pairs where every single pair went 1-1 (e.g., strong first-player opening bias).
        # Trinomial sees 50W/50L (high variance); pentanomial sees 50 DD/WL pairs (zero variance).
        counts = PentanomialCounts(ll=0, ld=0, dd_wl=50, wd=0, ww=0)
        pstats = compute_pentanomial_stats(counts)
        tstats = compute_match_stats(50, 50, 0)

        self.assertEqual(pstats.pairs, 50)
        self.assertEqual(pstats.games, 100)
        self.assertAlmostEqual(pstats.score, 0.5, places=6)
        self.assertAlmostEqual(pstats.pair_std, 0.0, places=6)
        self.assertEqual(pstats.ci_low, 0.5)
        self.assertEqual(pstats.ci_high, 0.5)
        self.assertGreater(tstats.ci_high - tstats.ci_low, 0.15)

    def test_add_pair_maps_all_five_buckets(self) -> None:
        c = PentanomialCounts()
        c.add_pair("B", "B")       # LL
        c.add_pair("B", "DRAW")    # LD
        c.add_pair("A", "B")       # DD_WL
        c.add_pair("DRAW", "DRAW") # DD_WL
        c.add_pair("A", "DRAW")    # WD
        c.add_pair("A", "A")       # WW
        self.assertEqual(c.as_tuple(), (1, 1, 2, 1, 1))
        pstats = compute_pentanomial_stats(c)
        self.assertAlmostEqual(pstats.score, 0.5, places=6)

    def test_min_pairs_prevents_premature_sprt_stop(self) -> None:
        # 10 consecutive WW pairs (20-0) must NOT stop early when min_pairs=25
        c_small = PentanomialCounts(ww=10)
        res_small = compute_pentanomial_sprt(c_small, elo0=0.0, elo1=25.0, min_pairs=25)
        self.assertEqual(res_small.model, "pentanomial")
        self.assertEqual(res_small.status, "CONTINUE")

        # Once pairs >= 25 with clear win rate over enough pairs, SPRT accepts H1
        c_big = PentanomialCounts(ll=5, dd_wl=15, ww=40)
        res_big = compute_pentanomial_sprt(c_big, elo0=0.0, elo1=25.0, min_pairs=25)
        self.assertEqual(res_big.status, "H1_ACCEPTED")

        # When candidate clearly fails to beat H0, SPRT accepts H0 (NOT H0_REJECTED!)
        c_lose = PentanomialCounts(ll=40, dd_wl=15, ww=5)
        res_lose = compute_pentanomial_sprt(c_lose, elo0=0.0, elo1=25.0, min_pairs=25)
        self.assertEqual(res_lose.status, "H0_ACCEPTED")

    def test_opening_extractor_filters_deduplicates_and_caps_per_game(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tsv = Path(tmp) / "sample.tsv"
            out = Path(tmp) / "openings.sfen"
            lines = [
                # Game 1: ply 10 (too early), ply 14 & 16 (both valid, must keep <=1 from Game 1), ply 18 (eval too big)
                "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w - 10\t10\t1.0",
                "lnsgkgsnl/1r5b1/pppppp1pp/6p2/9/2P6/PP1PPPPPP/1B5R1/LNSGKGSNL w - 14\t40\t1.0",
                "lnsgkgsnl/1r5b1/p1pppp1pp/1p4p2/9/2P6/PP1PPPPPP/1B5R1/LNSGKGSNL b - 16\t-30\t1.0",
                "lnsgkgsnl/1r5b1/p1pppp1pp/1p4p2/9/2P4P1/PP1PPPP1P/1B5R1/LNSGKGSNL w - 18\t250\t1.0",
                # Game 2 (ply dropped back to 12): duplicate board of Game 1 ply 14, plus a unique ply 20
                "lnsgkgsnl/1r5b1/pppppp1pp/6p2/9/2P6/PP1PPPPPP/1B5R1/LNSGKGSNL w - 12\t20\t0.0",
                "lnsgkgsnl/1r5b1/pp1ppp1pp/2p3p2/9/2P3P2/PP1PPP1PP/1B5R1/LNSGKGSNL b - 20\t-120\t0.0",
                # Game 3: ply 26 (too late)
                "lnsgkgsnl/1r5b1/pp1ppp1pp/2p3p2/9/2P3P2/PP1PPP1PP/1B5R1/LNSGKGSNL w - 26\t0\t0.5",
            ]
            tsv.write_text("\n".join(lines) + "\n", encoding="utf-8")

            stats = extract_balanced_openings(
                tsv_paths=[tsv],
                out_path=out,
                count=100,
                min_ply=12,
                max_ply=24,
                max_abs_eval=150.0,
                seed=42,
                arbiter_path=None,
            )
            self.assertEqual(stats["written"], 2)
            sfens = [ln for ln in out.read_text(encoding="utf-8").splitlines() if ln and not ln.startswith("#")]
            self.assertEqual(len(sfens), 2)
            # All board+turn+hand keys must be unique
            keys = {" ".join(s.split()[:3]) for s in sfens}
            self.assertEqual(len(keys), 2)


if __name__ == "__main__":
    unittest.main()
