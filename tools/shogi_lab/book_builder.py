"""Build a compact SHOGIBOOK1 opening book from real Floodgate CSA game records."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from shogi_lab.arbiter import ShogiArbiter
from shogi_lab.csa_parser import CsaGame, load_csa_games


@dataclass
class MoveAgg:
    count: int = 0
    wins: int = 0
    draws: int = 0
    losses: int = 0
    eval_sum: int = 0
    eval_cnt: int = 0

    def bayesian_win_rate(self, prior: float = 4.0) -> float:
        return (self.wins + 0.5 * self.draws + 0.5 * prior) / (self.count + prior)

    def avg_eval(self) -> int:
        return int(round(self.eval_sum / self.eval_cnt)) if self.eval_cnt > 0 else 0


def _infer_black_outcome(game: CsaGame) -> Optional[float]:
    """Infer Black's score (1.0=Black win, 0.0=White win, 0.5=Draw) from CSA termination & move parity."""
    term = game.termination.upper()
    if not game.usi_moves:
        return None
    if "SENNICHITE" in term or "JISHOGI" in term or "MAX_MOVES" in term:
        return 0.5
    if "TORYO" in term or "TSUMI" in term or "TIME_UP" in term or "KACHI" in term:
        # In CSA, %TORYO / %TIME_UP means the side whose turn it is next resigned/flagged;
        # i.e. the player who made the LAST move won.
        # Odd number of moves -> Black made the last move -> Black won (1.0)
        if "KACHI" in term:
            return 1.0 if (len(game.usi_moves) % 2 == 0) else 0.0
        return 1.0 if (len(game.usi_moves) % 2 == 1) else 0.0
    return None


def build_opening_book(
    csa_paths: Sequence[Path],
    out_path: Path,
    arbiter_path: Path,
    *,
    max_ply: int = 24,
    min_count: int = 3,
    min_win_rate: float = 0.42,
    min_avg_eval: int = -120,
    min_game_plies: int = 50,
    max_moves_per_pos: int = 4,
) -> Dict[str, int]:
    """Aggregate high-frequency, high-win-rate Floodgate moves into SHOGIBOOK1 text format."""
    games = load_csa_games(csa_paths, min_plies=min_game_plies)
    stats: Dict[str, Dict[str, MoveAgg]] = defaultdict(dict)

    valid_games = 0
    with ShogiArbiter(arbiter_path) as arbiter:
        for game in games:
            black_res = _infer_black_outcome(game)
            if black_res is None:
                continue
            arbiter.reset_startpos()
            limit = min(max_ply, len(game.usi_moves))
            ok = True
            steps: List[Tuple[str, str, int, Optional[int]]] = []
            for idx in range(limit):
                sfen_key = " ".join(arbiter.sfen().split()[:3])
                mv = game.usi_moves[idx]
                ev = game.eval_comments[idx] if idx < len(game.eval_comments) else None
                is_legal, _ = arbiter.play(mv)
                if not is_legal:
                    ok = False
                    break
                steps.append((sfen_key, mv, idx, ev))
            if not ok:
                continue
            valid_games += 1
            for sfen_key, mv, idx, ev in steps:
                stm_is_black = (idx % 2 == 0)
                stm_res = black_res if stm_is_black else (1.0 - black_res)
                agg = stats[sfen_key].get(mv)
                if agg is None:
                    agg = MoveAgg()
                    stats[sfen_key][mv] = agg
                agg.count += 1
                if stm_res > 0.75:
                    agg.wins += 1
                elif stm_res < 0.25:
                    agg.losses += 1
                else:
                    agg.draws += 1
                if ev is not None:
                    # CSA '* <cp>' in Floodgate is typically from Black's perspective
                    stm_ev = ev if stm_is_black else -ev
                    if abs(stm_ev) <= 2000:
                        agg.eval_sum += stm_ev
                        agg.eval_cnt += 1

    lines: List[str] = [
        "# SHOGIBOOK1",
        f"# Built from {valid_games} Floodgate CSA games | max_ply={max_ply} | min_count={min_count}",
        "# Format: sfen <board> <stm> <hands> followed by '<usi_move> <weight> <count> <avg_eval_cp>'",
    ]

    kept_positions = 0
    kept_moves = 0

    for sfen_key in sorted(stats.keys()):
        move_map = stats[sfen_key]
        scored: List[Tuple[int, str, MoveAgg]] = []
        for mv, agg in move_map.items():
            if agg.count < min_count:
                continue
            wr = agg.bayesian_win_rate(prior=4.0)
            avg_ev = agg.avg_eval()
            if wr < min_win_rate:
                continue
            if agg.eval_cnt >= 2 and avg_ev < min_avg_eval:
                continue
            # Combined quality weight: favors both proven frequency and high Bayesian win rate
            # (win_rate^2 gives clear preference to winning lines while log/sqrt prevents 1 rare fluke)
            quality = agg.count * (wr ** 2) * (1.0 + max(-0.25, min(0.25, avg_ev / 400.0)))
            weight = max(1, int(round(quality * 100.0)))
            scored.append((weight, mv, agg))

        if not scored:
            continue
        scored.sort(key=lambda x: (-x[0], -x[2].count, x[1]))
        top_w = scored[0][0]
        filtered = [x for x in scored[:max_moves_per_pos] if x[0] >= top_w * 0.25]
        if not filtered:
            continue

        lines.append(f"sfen {sfen_key}")
        for weight, mv, agg in filtered:
            lines.append(f"{mv} {weight} {agg.count} {agg.avg_eval()}")
            kept_moves += 1
        kept_positions += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "loaded_games": len(games),
        "valid_games": valid_games,
        "positions": kept_positions,
        "moves": kept_moves,
    }
