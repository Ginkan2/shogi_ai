"""Pure-Python CSA v2.2 parser and real-game opening extractor (Floodgate compatible)."""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

from shogi_lab.arbiter import ShogiArbiter

CSA_TO_USI_DROP: Dict[str, str] = {
    "FU": "P",
    "KY": "L",
    "KE": "N",
    "GI": "S",
    "KI": "G",
    "KA": "B",
    "HI": "R",
}

CSA_PROMOTED: Set[str] = {"TO", "NY", "NK", "NG", "UM", "RY"}
CSA_UNPROMOTED: Set[str] = {"FU", "KY", "KE", "GI", "KI", "KA", "HI", "OU"}

# Standard hirate initial board: board[(file, rank)] = (side, piece)
# file in 1..9, rank in 1..9 (1 = top/a, 9 = bottom/i)
HIRATE_P_LINES: List[str] = [
    "P1-KY-KE-GI-KI-OU-KI-GI-KE-KY",
    "P2 * -HI *  *  *  *  * -KA * ",
    "P3-FU-FU-FU-FU-FU-FU-FU-FU-FU",
    "P4 *  *  *  *  *  *  *  *  * ",
    "P5 *  *  *  *  *  *  *  *  * ",
    "P6 *  *  *  *  *  *  *  *  * ",
    "P7+FU+FU+FU+FU+FU+FU+FU+FU+FU",
    "P8 * +KA *  *  *  *  * +HI * ",
    "P9+KY+KE+GI+KI+OU+KI+GI+KE+KY",
]

_MOVE_RE = re.compile(r"^([+-])([0-9])([0-9])([1-9])([1-9])([A-Z]{2})$")
_EVAL_COMMENT_RE = re.compile(r"^'\*+\s*([+-]?\d+)")


@dataclass
class CsaGame:
    source: str
    sente: str = ""
    gote: str = ""
    event: str = ""
    start_time: str = ""
    termination: str = ""
    is_hirate: bool = True
    usi_moves: List[str] = field(default_factory=list)
    eval_comments: List[Optional[int]] = field(default_factory=list)


def _rank_to_usi(rank: int) -> str:
    return chr(ord("a") + rank - 1)


def _init_hirate_board() -> Dict[Tuple[int, int], Tuple[str, str]]:
    board: Dict[Tuple[int, int], Tuple[str, str]] = {}
    for rank, line in enumerate(HIRATE_P_LINES, start=1):
        body = line[2:]
        for idx in range(9):
            file_num = 9 - idx
            cell = body[idx * 3 : idx * 3 + 3]
            if len(cell) == 3 and cell[0] in ("+", "-"):
                board[(file_num, rank)] = (cell[0], cell[1:3])
    return board


def parse_csa_text(text: str, source: str = "<memory>") -> CsaGame:
    """Parse a single CSA v2.2 game into USI moves + Floodgate evaluation comments."""
    game = CsaGame(source=source)
    p_lines: Dict[int, str] = {}
    saw_pi = False
    saw_hand = False
    saw_non_hirate = False

    lines = text.splitlines()
    board = _init_hirate_board()
    board_ready = False

    def finalize_board() -> None:
        nonlocal board, board_ready, saw_non_hirate
        if board_ready:
            return
        board_ready = True
        if saw_hand:
            saw_non_hirate = True
        if p_lines:
            parsed: Dict[Tuple[int, int], Tuple[str, str]] = {}
            for rank in range(1, 10):
                line = p_lines.get(rank)
                if not line or len(line) < 29:
                    saw_non_hirate = True
                    continue
                body = line[2:]
                for idx in range(9):
                    file_num = 9 - idx
                    cell = body[idx * 3 : idx * 3 + 3]
                    if len(cell) == 3 and cell[0] in ("+", "-"):
                        parsed[(file_num, rank)] = (cell[0], cell[1:3])
            board = parsed
            if board != _init_hirate_board():
                saw_non_hirate = True
        elif not saw_pi:
            # No explicit board header defaults to hirate in many archives
            board = _init_hirate_board()
        game.is_hirate = not saw_non_hirate

    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if line.startswith("N+"):
            game.sente = line[2:].strip()
            continue
        if line.startswith("N-"):
            game.gote = line[2:].strip()
            continue
        if line.startswith("$EVENT:"):
            game.event = line[len("$EVENT:") :].strip()
            continue
        if line.startswith("$START_TIME:"):
            game.start_time = line[len("$START_TIME:") :].strip()
            continue
        if line == "PI":
            saw_pi = True
            continue
        if line.startswith("PI") and len(line) > 2:
            # Handicap (pieces removed from startpos)
            saw_non_hirate = True
            continue
        if len(line) >= 2 and line[0] == "P" and line[1] in "123456789":
            p_lines[int(line[1])] = raw.rstrip("\r\n")
            continue
        if line.startswith("P+") or line.startswith("P-"):
            if len(line) > 2:
                saw_hand = True
            continue
        if line in ("+", "-"):
            if line == "-":
                saw_non_hirate = True
            finalize_board()
            continue
        if line.startswith("%"):
            game.termination = line
            break
        if line.startswith("'"):
            # Floodgate engine eval comment immediately following a move: "'* 120 7g7f ..."
            if game.usi_moves and game.eval_comments and game.eval_comments[-1] is None:
                m_eval = _EVAL_COMMENT_RE.match(line)
                if m_eval:
                    try:
                        game.eval_comments[-1] = int(m_eval.group(1))
                    except ValueError:
                        pass
            continue
        if line.startswith("T"):
            # Elapsed time token (e.g. T12)
            continue

        # Handle comma-separated moves on a single line if present
        for token in line.split(","):
            tok = token.strip()
            if not tok or tok.startswith("T"):
                continue
            if tok.startswith("%"):
                game.termination = tok
                break
            m = _MOVE_RE.match(tok)
            if not m:
                continue
            finalize_board()
            side = m.group(1)
            ff, fr = int(m.group(2)), int(m.group(3))
            tf, tr = int(m.group(4)), int(m.group(5))
            piece = m.group(6)

            if ff == 0 and fr == 0:
                usi_piece = CSA_TO_USI_DROP.get(piece)
                if not usi_piece:
                    return game
                usi = f"{usi_piece}*{tf}{_rank_to_usi(tr)}"
                board[(tf, tr)] = (side, piece)
            else:
                prev = board.pop((ff, fr), None)
                promoted = False
                if prev is not None:
                    _, prev_piece = prev
                    if prev_piece in CSA_UNPROMOTED and piece in CSA_PROMOTED:
                        promoted = True
                board[(tf, tr)] = (side, piece)
                usi = f"{ff}{_rank_to_usi(fr)}{tf}{_rank_to_usi(tr)}" + ("+" if promoted else "")

            game.usi_moves.append(usi)
            game.eval_comments.append(None)

    finalize_board()
    return game


def load_csa_file(path: Path) -> CsaGame:
    raw_bytes = path.read_bytes()
    for enc in ("utf-8", "cp932", "euc-jp", "latin-1"):
        try:
            text = raw_bytes.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        text = raw_bytes.decode("latin-1", errors="replace")
    return parse_csa_text(text, source=path.name)


def load_csa_games(paths: Sequence[Path], min_plies: int = 40) -> List[CsaGame]:
    """Load all valid Hirate CSA games from files and/or directories."""
    files: List[Path] = []
    for p in paths:
        if p.is_dir():
            files.extend(sorted(p.rglob("*.csa")))
        elif p.is_file():
            files.append(p)

    games: List[CsaGame] = []
    for f in files:
        g = load_csa_file(f)
        if not g.is_hirate:
            continue
        if len(g.usi_moves) < min_plies:
            continue
        if "ILLEGAL" in g.termination:
            continue
        games.append(g)
    return games


def _canonical_key(sfen: str) -> str:
    parts = sfen.split()
    return " ".join(parts[:3]) if len(parts) >= 3 else sfen


def extract_csa_openings(
    csa_paths: Sequence[Path],
    out_path: Path,
    *,
    count: int = 500,
    min_ply: int = 8,
    max_ply: int = 24,
    max_abs_eval: Optional[float] = 200.0,
    min_game_plies: int = 60,
    seed: int = 20261218,
    arbiter_path: Path,
) -> Dict[str, int]:
    """Extract unique, arbiter-verified openings from real CSA games (<=1 per game)."""
    games = load_csa_games(csa_paths, min_plies=min_game_plies)
    rng = random.Random(seed)
    rng.shuffle(games)

    seen_keys: Set[str] = set()
    selected: List[str] = []
    scanned_games = 0
    valid_games = 0

    with ShogiArbiter(arbiter_path) as arbiter:
        for game in games:
            if len(selected) >= count:
                break
            scanned_games += 1
            arbiter.reset_startpos()
            candidates: List[str] = []
            ok = True
            limit_ply = min(max_ply, len(game.usi_moves))
            for ply_idx in range(limit_ply):
                mv = game.usi_moves[ply_idx]
                is_legal, status = arbiter.play(mv)
                if not is_legal:
                    ok = False
                    break
                cur_ply = ply_idx + 1
                if min_ply <= cur_ply <= max_ply and status == "ONGOING":
                    ev = game.eval_comments[ply_idx]
                    if max_abs_eval is not None and ev is not None and abs(ev) > max_abs_eval:
                        continue
                    st, _, in_check = arbiter.status()
                    if st == "ONGOING" and not in_check:
                        candidates.append(arbiter.sfen())
            if not ok or not candidates:
                continue
            valid_games += 1
            rng.shuffle(candidates)
            for sfen in candidates:
                key = _canonical_key(sfen)
                if key not in seen_keys:
                    seen_keys.add(key)
                    selected.append(sfen)
                    break

    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = [
        f"# Real-game deduplicated Shogi opening suite ({len(selected)} positions)",
        f"# Source: CSA games (min_game_plies={min_game_plies}) | ply in [{min_ply}, {max_ply}] | <=1 pos/game",
        f"# Seed: {seed}",
    ]
    out_path.write_text("\n".join(header + selected) + "\n", encoding="utf-8")
    return {
        "loaded_games": len(games),
        "scanned_games": scanned_games,
        "valid_games": valid_games,
        "written": len(selected),
    }


def export_opening_eval_suite(
    csa_paths: Sequence[Path],
    out_json: Path,
    *,
    max_games: int = 200,
    max_ply: int = 30,
    min_game_plies: int = 60,
    seed: int = 20261218,
    arbiter_path: Path,
) -> Dict[str, int]:
    """Validate CSA games with ShogiArbiter and export compact opening suite JSON (plies 1..max_ply)."""
    games = load_csa_games(csa_paths, min_plies=min_game_plies)
    rng = random.Random(seed)
    rng.shuffle(games)

    exported: List[Dict[str, object]] = []
    with ShogiArbiter(arbiter_path) as arbiter:
        for game in games:
            if len(exported) >= max_games:
                break
            arbiter.reset_startpos()
            prefix_moves = game.usi_moves[:max_ply]
            prefix_evals = game.eval_comments[:max_ply]
            ok = True
            for mv in prefix_moves:
                is_legal, _ = arbiter.play(mv)
                if not is_legal:
                    ok = False
                    break
            if not ok or len(prefix_moves) < max_ply:
                continue
            exported.append(
                {
                    "source": game.source,
                    "sente": game.sente,
                    "gote": game.gote,
                    "event": game.event,
                    "moves": prefix_moves,
                    "eval_comments": prefix_evals,
                }
            )

    payload = {
        "description": "Curated real-game Floodgate CSA opening evaluation suite (plies 1..30)",
        "max_ply": max_ply,
        "min_game_plies": min_game_plies,
        "seed": seed,
        "num_games": len(exported),
        "games": exported,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"loaded_games": len(games), "exported_games": len(exported)}
