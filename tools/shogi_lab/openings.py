"""Balanced opening-book extraction from self-play datasets."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from shogi_lab.arbiter import ShogiArbiter


def _canonical_pos_key(sfen: str) -> Optional[Tuple[str, int]]:
    """Return (board_turn_hand_key, ply) from a 4-field SFEN, or None if malformed."""
    parts = sfen.strip().split()
    if len(parts) != 4:
        return None
    try:
        ply = int(parts[3])
    except ValueError:
        return None
    return (f"{parts[0]} {parts[1]} {parts[2]}", ply)


def extract_balanced_openings(
    tsv_paths: Sequence[Path],
    out_path: Path,
    count: int = 500,
    min_ply: int = 12,
    max_ply: int = 24,
    max_abs_eval: float = 150.0,
    seed: int = 20261218,
    arbiter_path: Optional[Path] = None,
) -> Dict[str, int]:
    """Extract unique, balanced openings (min_ply..max_ply, |score_cp| < max_abs_eval).

    Enforces:
      - At most 1 position per contiguous self-play game (eliminates same-game correlation)
      - Strict deduplication on (board, side-to-move, hands) ignoring move counter
      - Optional ShogiArbiter validation ensuring every opening is legal and ongoing
    """
    rng = random.Random(seed)
    seen_keys: Set[str] = set()
    game_candidates: List[str] = []
    pool: List[str] = []

    total_lines = 0
    total_games = 0

    def flush_game() -> None:
        nonlocal game_candidates, total_games
        if not game_candidates:
            return
        total_games += 1
        # Shuffle within the game so ply distribution across [min_ply, max_ply] is uniform
        rng.shuffle(game_candidates)
        for sfen in game_candidates:
            parsed = _canonical_pos_key(sfen)
            if parsed is None:
                continue
            key, _ = parsed
            if key not in seen_keys:
                seen_keys.add(key)
                pool.append(sfen)
                break
        game_candidates = []

    for tsv_path in tsv_paths:
        prev_ply = -1
        with tsv_path.open("r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                total_lines += 1
                parts = line.split("\t")
                if len(parts) < 2:
                    continue
                sfen = parts[0]
                parsed = _canonical_pos_key(sfen)
                if parsed is None:
                    continue
                _, ply = parsed
                try:
                    score_cp = float(parts[1])
                except ValueError:
                    continue

                if prev_ply >= 0 and ply <= prev_ply:
                    flush_game()
                prev_ply = ply

                if min_ply <= ply <= max_ply and abs(score_cp) < max_abs_eval:
                    game_candidates.append(sfen)
        flush_game()

    rng.shuffle(pool)

    selected: List[str] = []
    if arbiter_path is not None and arbiter_path.exists():
        with ShogiArbiter(arbiter_path) as arbiter:
            for sfen in pool:
                if len(selected) >= count:
                    break
                try:
                    arbiter.reset_sfen(sfen)
                    status, _, in_check = arbiter.status()
                    if status == "ONGOING" and not in_check:
                        selected.append(sfen)
                except Exception:
                    continue
    else:
        selected = pool[:count]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = [
        f"# Balanced deduplicated Shogi opening suite ({len(selected)} positions)",
        f"# Filter: ply in [{min_ply}, {max_ply}], |eval_cp| < {max_abs_eval:g}, <=1 pos/game, unique (board+turn+hand)",
        f"# Seed: {seed} | Sources: {', '.join(p.name for p in tsv_paths)}",
    ]
    out_path.write_text("\n".join(header + selected) + "\n", encoding="utf-8")

    return {
        "scanned_lines": total_lines,
        "qualifying_games": total_games,
        "unique_pool": len(pool),
        "written": len(selected),
    }
