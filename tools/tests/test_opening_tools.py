"""Unit tests for CSA parser, opening extraction, and opening evaluation metrics."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from shogi_lab.book_builder import _infer_black_outcome, build_opening_book
from shogi_lab.csa_parser import parse_csa_text
from shogi_lab.opening_eval import _summarize_bucket, compare_opening_reports
from shogi_lab.usi_client import parse_info_line

SAMPLE_CSA = """\
V2.2
N+Suisho5
N-dlshogi
$EVENT:wdoor+floodgate-300-10F+Suisho5+dlshogi+20250101000000
P1-KY-KE-GI-KI-OU-KI-GI-KE-KY
P2 * -HI *  *  *  *  * -KA * 
P3-FU-FU-FU-FU-FU-FU-FU-FU-FU
P4 *  *  *  *  *  *  *  *  * 
P5 *  *  *  *  *  *  *  *  * 
P6 *  *  *  *  *  *  *  *  * 
P7+FU+FU+FU+FU+FU+FU+FU+FU+FU
P8 * +KA *  *  *  *  * +HI * 
P9+KY+KE+GI+KI+OU+KI+GI+KE+KY
+
+7776FU
T1
'* 12 3334FU
-3334FU
T1
'* -15 8822UM
+8822UM
T2
'* 40 3122GI
-3122GI
T1
+0045KA
T3
%TORYO
"""


class TestOpeningTools(unittest.TestCase):
    def test_csa_parser_converts_normal_promotion_and_drops(self) -> None:
        g = parse_csa_text(SAMPLE_CSA, source="sample.csa")
        self.assertTrue(g.is_hirate)
        self.assertEqual(g.sente, "Suisho5")
        self.assertEqual(g.gote, "dlshogi")
        self.assertEqual(g.usi_moves, ["7g7f", "3c3d", "8h2b+", "3a2b", "B*4e"])
        self.assertEqual(g.eval_comments, [12, -15, 40, None, None])
        self.assertEqual(g.termination, "%TORYO")

    def test_csa_parser_already_promoted_move_does_not_add_plus(self) -> None:
        csa = """\
V2.2
PI
+
+7776FU
-3334FU
+8822UM
-8284HI
+2233UM
%TORYO
"""
        g = parse_csa_text(csa)
        self.assertTrue(g.is_hirate)
        # 88->22 promoted KA->UM (+), then 22->33 moved existing UM (no +)
        self.assertEqual(g.usi_moves, ["7g7f", "3c3d", "8h2b+", "8b8d", "2b3c"])

    def test_summarize_bucket_metrics(self) -> None:
        rows = [
            {"exact_hit": True, "corpus_hit": True, "cp_loss": 0, "ref_best": "2g2f", "engine_move": "2g2f"},
            {"exact_hit": False, "corpus_hit": True, "cp_loss": 20, "ref_best": "7g7f", "engine_move": "2g2f"},
            {"exact_hit": False, "corpus_hit": False, "cp_loss": 150, "ref_best": "3c3d", "engine_move": "1c1d"},
            {"exact_hit": False, "corpus_hit": False, "cp_loss": 250, "ref_best": "8c8d", "engine_move": "9a9b"},
        ]
        s = _summarize_bucket(rows)
        self.assertEqual(s["count"], 4)
        self.assertAlmostEqual(s["exact_rate"], 0.25)
        self.assertAlmostEqual(s["corpus_rate"], 0.50)
        self.assertAlmostEqual(s["mean_cp_loss"], 105.0)
        self.assertAlmostEqual(s["median_cp_loss"], 85.0)
        self.assertAlmostEqual(s["blunder_100cp_rate"], 0.50)
        self.assertAlmostEqual(s["blunder_200cp_rate"], 0.25)

    def test_paired_comparison_detects_significant_cp_loss_improvement(self) -> None:
        base_samples = []
        cand_samples = []
        for i in range(40):
            sfen = f"sfen_{i}"
            base_samples.append(
                {
                    "source": f"g{i}.csa",
                    "ply": (i % 30) + 1,
                    "sfen": sfen,
                    "exact_hit": (i % 4 == 0),
                    "cp_loss": 80 + (i % 10) * 5,
                }
            )
            cand_samples.append(
                {
                    "source": f"g{i}.csa",
                    "ply": (i % 30) + 1,
                    "sfen": sfen,
                    "exact_hit": (i % 4 == 0) or (i % 3 == 0),
                    "cp_loss": 35 + (i % 10) * 5 + (i % 3) * 5,
                }
            )
        cmp_res = compare_opening_reports(
            {"label": "Base", "samples": base_samples},
            {"label": "Cand", "samples": cand_samples},
        )
        ov = cmp_res["overall"]
        self.assertEqual(ov["matched"], 40)
        cp = ov["cp_loss"]
        self.assertLess(cp["delta_cp_loss"], -35.0)
        self.assertLess(cp["p_value_ttest"], 0.001)
        self.assertLess(cp["p_value_wilcoxon"], 0.001)
        self.assertEqual(cp["better"], 40)
        self.assertEqual(cp["worse"], 0)
        self.assertGreater(ov["exact_agreement"]["cand_only_hits"], 0)

    def test_parse_info_line_detects_score_bound(self) -> None:
        exact = parse_info_line("info depth 14 score cp 56 nodes 100000 pv 2g2f 8c8d")
        self.assertEqual(exact.score_cp, 56)
        self.assertIsNone(exact.score_bound)
        upper = parse_info_line("info depth 14 score cp 56 upperbound nodes 100000 pv 2g2f")
        self.assertEqual(upper.score_cp, 56)
        self.assertEqual(upper.score_bound, "upperbound")

    def test_book_builder_outcome_and_shogibook_export(self) -> None:
        g = parse_csa_text(SAMPLE_CSA)
        # 5 moves played -> Black played move 5 -> %TORYO means White resigned -> Black win (1.0)
        self.assertEqual(_infer_black_outcome(g), 1.0)

        arbiter = Path("/home/ginka/shogi_ai/build/shogi_engine")
        if arbiter.exists():
            with tempfile.TemporaryDirectory() as tmp:
                tmp_p = Path(tmp)
                for i in range(4):
                    (tmp_p / f"g{i}.csa").write_text(SAMPLE_CSA, encoding="utf-8")
                out_book = tmp_p / "book.txt"
                res = build_opening_book(
                    [tmp_p],
                    out_book,
                    arbiter,
                    max_ply=4,
                    min_count=3,
                    min_game_plies=4,
                )
                self.assertEqual(res["valid_games"], 4)
                self.assertGreaterEqual(res["positions"], 2)
                txt = out_book.read_text(encoding="utf-8")
                self.assertIn("# SHOGIBOOK1", txt)
                self.assertIn("7g7f ", txt)


if __name__ == "__main__":
    unittest.main()
