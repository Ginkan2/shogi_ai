"""Build a compact SHOGIBOOK1 opening book from real Floodgate CSA game records (multi-process)."""

from __future__ import annotations

import concurrent.futures
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from shogi_lab.arbiter import ShogiArbiter
from shogi_lab.csa_parser import CsaGame, load_csa_file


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

    def merge(self, other: "MoveAgg") -> None:
        self.count += other.count
        self.wins += other.wins
        self.draws += other.draws
        self.losses += other.losses
        self.eval_sum += other.eval_sum
        self.eval_cnt += other.eval_cnt


def _infer_black_outcome(game: CsaGame) -> Optional[float]:
    """Infer Black's score (1.0=Black win, 0.0=White win, 0.5=Draw) from CSA termination & move parity."""
    term = game.termination.upper()
    if not game.usi_moves:
        return None
    if "SENNICHITE" in term or "JISHOGI" in term or "MAX_MOVES" in term:
        return 0.5
    if "TORYO" in term or "TSUMI" in term or "TIME_UP" in term or "KACHI" in term:
        if "KACHI" in term:
            return 1.0 if (len(game.usi_moves) % 2 == 0) else 0.0
        return 1.0 if (len(game.usi_moves) % 2 == 1) else 0.0
    return None


def _process_csa_shard(
    files: List[Path],
    arbiter_path: Path,
    max_ply: int,
    min_game_plies: int,
) -> Tuple[int, int, Dict[str, Dict[str, MoveAgg]]]:
    local_stats: Dict[str, Dict[str, MoveAgg]] = defaultdict(dict)
    loaded = 0
    valid = 0
    with ShogiArbiter(arbiter_path) as arbiter:
        for f in files:
            try:
                game = load_csa_file(f)
            except Exception:
                continue
            if not game.is_hirate or len(game.usi_moves) < min_game_plies or "ILLEGAL" in game.termination:
                continue
            loaded += 1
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
            valid += 1
            for sfen_key, mv, idx, ev in steps:
                stm_is_black = (idx % 2 == 0)
                stm_res = black_res if stm_is_black else (1.0 - black_res)
                pos_map = local_stats[sfen_key]
                agg = pos_map.get(mv)
                if agg is None:
                    agg = MoveAgg()
                    pos_map[mv] = agg
                agg.count += 1
                if stm_res > 0.75:
                    agg.wins += 1
                elif stm_res < 0.25:
                    agg.losses += 1
                else:
                    agg.draws += 1
                if ev is not None:
                    stm_ev = ev if stm_is_black else -ev
                    if abs(stm_ev) <= 2000:
                        agg.eval_sum += stm_ev
                        agg.eval_cnt += 1
    return loaded, valid, dict(local_stats)


def build_opening_book(
    csa_paths: Sequence[Path],
    out_path: Path,
    arbiter_path: Path,
    *,
    max_ply: int = 30,
    min_count: int = 3,
    min_win_rate: float = 0.44,
    min_avg_eval: int = -100,
    min_game_plies: int = 50,
    max_moves_per_pos: int = 4,
    concurrency: int = 16,
) -> Dict[str, int]:
    """Aggregate high-frequency, high-win-rate Floodgate moves into SHOGIBOOK1 text format."""
    files: List[Path] = []
    for p in csa_paths:
        if p.is_dir():
            files.extend(sorted(p.rglob("*.csa")))
        elif p.is_file():
            files.append(p)

    stats: Dict[str, Dict[str, MoveAgg]] = defaultdict(dict)
    loaded_games = 0
    valid_games = 0

    workers = max(1, min(concurrency, len(files)))
    if workers <= 1 or len(files) < 64:
        l_cnt, v_cnt, local_stats = _process_csa_shard(files, arbiter_path, max_ply, min_game_plies)
        loaded_games += l_cnt
        valid_games += v_cnt
        stats.update(local_stats)
    else:
        shards: List[List[Path]] = [[] for _ in range(workers)]
        for i, f in enumerate(files):
            shards[i % workers].append(f)
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [
                ex.submit(_process_csa_shard, shard, arbiter_path, max_ply, min_game_plies)
                for shard in shards
                if shard
            ]
            for fut in concurrent.futures.as_completed(futs):
                l_cnt, v_cnt, local_stats = fut.result()
                loaded_games += l_cnt
                valid_games += v_cnt
                for sfen_key, move_map in local_stats.items():
                    dst = stats[sfen_key]
                    for mv, agg in move_map.items():
                        cur = dst.get(mv)
                        if cur is None:
                            dst[mv] = agg
                        else:
                            cur.merge(agg)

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
        "loaded_games": loaded_games,
        "valid_games": valid_games,
        "positions": kept_positions,
        "moves": kept_moves,
    }
