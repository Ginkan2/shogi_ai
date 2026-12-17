"""Automated USI-vs-USI match runner with paired openings, SPRT, and KIF/SFEN logging."""

from __future__ import annotations

import concurrent.futures
import datetime as dt
import json
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from shogi_lab.arbiter import ShogiArbiter
from shogi_lab.kifu import STARTPOS_SFEN, export_kif
from shogi_lab.stats import compute_match_stats, compute_sprt
from shogi_lab.usi_client import UsiEngineClient


@dataclass
class EngineSpec:
    name: str
    path: Path
    options: Dict[str, str] = field(default_factory=dict)


@dataclass
class TimeControl:
    depth: Optional[int] = None
    nodes: Optional[int] = None
    movetime_ms: Optional[int] = None
    byoyomi_ms: Optional[int] = None


@dataclass
class GameRecord:
    game_id: int
    black: str
    white: str
    winner: str  # "A", "B", or "DRAW"
    reason: str
    plies: int
    start_sfen: str
    moves: List[str]
    final_sfen: str


def _git_commit(repo_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        dirty = subprocess.check_output(
            ["git", "-C", str(repo_root), "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return f"{out}-dirty" if dirty else out
    except Exception:
        return "unknown"


def load_openings(path: Path) -> List[str]:
    openings: List[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        openings.append(line)
    return openings


def play_single_game(
    game_id: int,
    spec_a: EngineSpec,
    spec_b: EngineSpec,
    arbiter_path: Path,
    tc: TimeControl,
    max_plies: int = 256,
    start_sfen: Optional[str] = None,
) -> GameRecord:
    """Play a single game between spec_a and spec_b (alternating colors by game_id)."""
    a_is_black = (game_id % 2 == 0)
    black_spec, black_tag = (spec_a, "A") if a_is_black else (spec_b, "B")
    white_spec, white_tag = (spec_b, "B") if a_is_black else (spec_a, "A")

    moves: List[str] = []
    winner = "DRAW"
    reason = "max_plies"

    with (
        UsiEngineClient(black_spec.path, black_spec.options) as eng_b,
        UsiEngineClient(white_spec.path, white_spec.options) as eng_w,
        ShogiArbiter(arbiter_path) as arbiter,
    ):
        eng_b.new_game()
        eng_w.new_game()

        if start_sfen:
            arbiter.reset_sfen(start_sfen)
        else:
            arbiter.reset_startpos()
        initial_sfen = arbiter.sfen()

        for _ in range(max_plies):
            _, turn, _ = arbiter.status()
            cur_eng = eng_b if turn == "b" else eng_w
            cur_tag = black_tag if turn == "b" else white_tag
            opp_tag = white_tag if turn == "b" else black_tag

            cur_eng.set_position(sfen=start_sfen, moves=moves)
            go_res = cur_eng.go(
                depth=tc.depth,
                nodes=tc.nodes,
                movetime_ms=tc.movetime_ms,
                byoyomi_ms=tc.byoyomi_ms,
            )

            move_str = go_res.bestmove
            if move_str in ("resign", "win"):
                winner = opp_tag if move_str == "resign" else cur_tag
                reason = move_str
                break

            is_legal, status = arbiter.play(move_str)
            if not is_legal:
                winner = opp_tag
                reason = f"illegal:{move_str}"
                break

            moves.append(move_str)

            if status == "CHECKMATE":
                winner = cur_tag
                reason = "checkmate"
                break
            if status == "REPETITION_DRAW":
                winner = "DRAW"
                reason = "repetition_draw"
                break
            if status == "REPETITION_WIN":
                winner = opp_tag
                reason = "perpetual_check"
                break
            if status == "REPETITION_LOSE":
                winner = cur_tag
                reason = "perpetual_check"
                break

        final_sfen = arbiter.sfen()

    return GameRecord(
        game_id=game_id,
        black=black_spec.name,
        white=white_spec.name,
        winner=winner,
        reason=reason,
        plies=len(moves),
        start_sfen=initial_sfen,
        moves=moves,
        final_sfen=final_sfen,
    )


def run_match(
    spec_a: EngineSpec,
    spec_b: EngineSpec,
    arbiter_path: Path,
    tc: TimeControl,
    num_games: int = 10,
    max_plies: int = 256,
    concurrency: int = 4,
    openings: Optional[List[str]] = None,
    use_sprt: bool = False,
    sprt_elo0: float = 0.0,
    sprt_elo1: float = 20.0,
    save_kif: bool = True,
    out_dir: Optional[Path] = None,
    repo_root: Optional[Path] = None,
    verbose: bool = True,
) -> Dict[str, object]:
    """Run an N-game match (with optional paired openings and SPRT early stopping)."""
    records: List[GameRecord] = []
    wins_a = 0
    losses_a = 0
    draws = 0
    reasons: Dict[str, int] = {}
    sprt_final = None

    workers = max(1, min(concurrency, num_games))

    def opening_for_game(gid: int) -> Optional[str]:
        if not openings:
            return None
        # Paired color-swapped openings: games (0,1) use opening 0, (2,3) use opening 1, etc.
        return openings[(gid // 2) % len(openings)]

    next_gid = 0
    stop_scheduling = False

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        in_flight: Dict[concurrent.futures.Future[GameRecord], int] = {}

        while next_gid < num_games and len(in_flight) < workers:
            fut = pool.submit(
                play_single_game,
                next_gid,
                spec_a,
                spec_b,
                arbiter_path,
                tc,
                max_plies,
                opening_for_game(next_gid),
            )
            in_flight[fut] = next_gid
            next_gid += 1

        while in_flight:
            done, _ = concurrent.futures.wait(
                in_flight.keys(), return_when=concurrent.futures.FIRST_COMPLETED
            )
            for fut in done:
                in_flight.pop(fut)
                rec = fut.result()
                records.append(rec)
                if rec.winner == "A":
                    wins_a += 1
                elif rec.winner == "B":
                    losses_a += 1
                else:
                    draws += 1
                reasons[rec.reason] = reasons.get(rec.reason, 0) + 1

                sprt_note = ""
                if use_sprt:
                    sprt_final = compute_sprt(wins_a, losses_a, draws, sprt_elo0, sprt_elo1)
                    sprt_note = (
                        f" | LLR={sprt_final.llr:+.2f} "
                        f"[{sprt_final.lower_bound:.2f}, {sprt_final.upper_bound:.2f}]"
                    )
                    if sprt_final.status != "CONTINUE":
                        stop_scheduling = True

                if verbose:
                    w_label = (
                        spec_a.name
                        if rec.winner == "A"
                        else (spec_b.name if rec.winner == "B" else "DRAW")
                    )
                    print(
                        f"[Game {len(records):>3}/{num_games}] "
                        f"B={rec.black} vs W={rec.white} -> {w_label} "
                        f"({rec.reason}, {rec.plies} plies){sprt_note}",
                        flush=True,
                    )

                if not stop_scheduling and next_gid < num_games:
                    nfut = pool.submit(
                        play_single_game,
                        next_gid,
                        spec_a,
                        spec_b,
                        arbiter_path,
                        tc,
                        max_plies,
                        opening_for_game(next_gid),
                    )
                    in_flight[nfut] = next_gid
                    next_gid += 1

    records.sort(key=lambda r: r.game_id)
    stats = compute_match_stats(wins_a, losses_a, draws)
    if use_sprt:
        sprt_final = compute_sprt(wins_a, losses_a, draws, sprt_elo0, sprt_elo1)
    avg_plies = sum(r.plies for r in records) / len(records) if records else 0.0

    summary: Dict[str, object] = {
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "git_commit": _git_commit(repo_root) if repo_root else "unknown",
        "engine_a": {"name": spec_a.name, "path": str(spec_a.path), "options": spec_a.options},
        "engine_b": {"name": spec_b.name, "path": str(spec_b.path), "options": spec_b.options},
        "time_control": asdict(tc),
        "max_plies": max_plies,
        "paired_openings": len(openings) if openings else 0,
        "games": stats.total,
        "wins_a": stats.wins,
        "losses_a": stats.losses,
        "draws": stats.draws,
        "score_a": round(stats.score, 4),
        "ci_95": [round(stats.ci_low, 4), round(stats.ci_high, 4)],
        "elo_diff_a": round(stats.elo_diff, 1) if stats.elo_diff is not None else None,
        "elo_error_95": round(stats.elo_error_95, 1) if stats.elo_error_95 is not None else None,
        "sprt": asdict(sprt_final) if sprt_final is not None else None,
        "avg_plies": round(avg_plies, 1),
        "reasons": reasons,
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        with (out_dir / "games.jsonl").open("w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")
        with (out_dir / "games.sfen").open("w", encoding="utf-8") as f:
            for r in records:
                prefix = "startpos" if r.start_sfen == STARTPOS_SFEN else f"sfen {r.start_sfen}"
                line = f"{prefix} moves {' '.join(r.moves)}" if r.moves else prefix
                f.write(line + "\n")
        if save_kif:
            kif_dir = out_dir / "kif"
            kif_dir.mkdir(exist_ok=True)
            for r in records:
                a_is_black = (r.game_id % 2 == 0)
                if r.winner == "A":
                    win_side = "b" if a_is_black else "w"
                elif r.winner == "B":
                    win_side = "w" if a_is_black else "b"
                else:
                    win_side = None
                kif_text = export_kif(
                    r.moves,
                    black_name=r.black,
                    white_name=r.white,
                    start_sfen=r.start_sfen,
                    result_reason=r.reason,
                    winner_side=win_side,
                )
                (kif_dir / f"game_{r.game_id + 1:04d}.kif").write_text(kif_text, encoding="utf-8")

    if verbose:
        elo_str = (
            f"{stats.elo_diff:+.1f}" + (f" +/- {stats.elo_error_95:.1f}" if stats.elo_error_95 else "")
            if stats.elo_diff is not None
            else ("+inf" if stats.score >= 1.0 else "-inf")
        )
        print("\n=== Match Summary ===")
        print(f"Engine A: {spec_a.name} ({spec_a.options})")
        print(f"Engine B: {spec_b.name} ({spec_b.options})")
        print(
            f"Result (A): +{stats.wins} -{stats.losses} ={stats.draws} "
            f"| Score: {stats.score * 100:.1f}% (95% CI: {stats.ci_low * 100:.1f}%..{stats.ci_high * 100:.1f}%) "
            f"| Elo: {elo_str}"
        )
        if sprt_final is not None:
            print(
                f"SPRT [{sprt_final.elo0:.1f}, {sprt_final.elo1:.1f}]: "
                f"LLR={sprt_final.llr:+.2f} "
                f"({sprt_final.lower_bound:.2f} .. {sprt_final.upper_bound:.2f}) -> {sprt_final.status}"
            )
        print(f"Avg plies: {avg_plies:.1f} | Reasons: {reasons}")
        if out_dir is not None:
            print(f"Saved logs (JSON/SFEN/KIF) to: {out_dir}")

    return summary
