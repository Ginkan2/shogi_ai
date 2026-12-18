"""Opening quality evaluator: real-game move agreement rate & external referee cp-loss."""

from __future__ import annotations

import concurrent.futures
import datetime as dt
import json
import statistics
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

from shogi_lab.arbiter import ShogiArbiter
from shogi_lab.csa_parser import load_csa_games
from shogi_lab.usi_client import UsiEngineClient, UsiInfo

MATE_CP_CAP = 1000


@dataclass(frozen=True)
class OpeningSample:
    game_idx: int
    source: str
    ply: int  # 1-based ply of the move to predict
    sfen: str
    moves_prefix: Tuple[str, ...]
    master_move: str
    corpus_moves: Tuple[str, ...]  # All master moves observed at this exact SFEN


CLASSIC_SANITY_LINES: List[Tuple[str, List[str]]] = [
    ("Startpos (1手目)", []),
    ("▲7六歩 (2手目)", ["7g7f"]),
    ("▲2六歩 (2手目)", ["2g2f"]),
    ("▲7六歩△3四歩 (3手目)", ["7g7f", "3c3d"]),
    ("▲2六歩△8四歩 (3手目)", ["2g2f", "8c8d"]),
    ("▲2六歩△3四歩▲7六歩 (4手目)", ["2g2f", "3c3d", "7g7f"]),
    ("▲7六歩△8四歩▲2六歩△8五歩 (5手目)", ["7g7f", "8c8d", "2g2f", "8d8e"]),
    ("角換わり基本 ▲7六歩△8四歩▲2六歩△3二金▲7八金△8五歩▲7七角 (8手目)",
     ["7g7f", "8c8d", "2g2f", "4a3b", "6i7h", "8d8e", "8h7g"]),
]


def _git_commit(repo_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _info_to_cp(info: Optional[UsiInfo]) -> Optional[int]:
    if info is None:
        return None
    if info.score_mate is not None:
        return MATE_CP_CAP if info.score_mate > 0 else -MATE_CP_CAP
    if info.score_cp is not None:
        return max(-MATE_CP_CAP, min(MATE_CP_CAP, info.score_cp))
    return None


def _load_games_from_suite_or_csa(
    suite_path: Path,
    min_game_plies: int = 40,
) -> List[Dict[str, object]]:
    if suite_path.is_file() and suite_path.suffix == ".json":
        raw = json.loads(suite_path.read_text(encoding="utf-8"))
        return list(raw.get("games", []))

    csa_games = load_csa_games([suite_path], min_plies=min_game_plies)
    return [
        {
            "source": g.source,
            "sente": g.sente,
            "gote": g.gote,
            "event": g.event,
            "moves": g.usi_moves,
            "eval_comments": g.eval_comments,
        }
        for g in csa_games
    ]


def build_opening_samples(
    suite_path: Path,
    arbiter_path: Path,
    *,
    min_ply: int = 1,
    max_ply: int = 30,
    max_games: int = 100,
    max_positions: int = 1000,
) -> List[OpeningSample]:
    """Expand CSA/JSON opening games into (sfen, prefix, master_move, corpus_moves) samples."""
    games = _load_games_from_suite_or_csa(suite_path, min_game_plies=max_ply)
    games = games[:max_games]

    raw_rows: List[Tuple[int, str, int, str, Tuple[str, ...], str]] = []
    corpus_by_sfen: Dict[str, Counter[str]] = defaultdict(Counter)

    with ShogiArbiter(arbiter_path) as arbiter:
        for gi, g in enumerate(games):
            moves: List[str] = list(g.get("moves", []))
            if len(moves) < min_ply:
                continue
            arbiter.reset_startpos()
            limit = min(max_ply, len(moves))
            ok = True
            game_rows: List[Tuple[int, str, int, str, Tuple[str, ...], str]] = []
            for idx in range(limit):
                ply = idx + 1
                mv = moves[idx]
                if ply >= min_ply:
                    sfen = arbiter.sfen()
                    game_rows.append((gi, str(g.get("source", f"g{gi}")), ply, sfen, tuple(moves[:idx]), mv))
                is_legal, _ = arbiter.play(mv)
                if not is_legal:
                    ok = False
                    break
            if not ok:
                continue
            for row in game_rows:
                _, _, _, sfen, _, mv = row
                key = " ".join(sfen.split()[:3])
                corpus_by_sfen[key][mv] += 1
                raw_rows.append(row)

    # Deduplicate early repeated positions lightly: keep at most 1 copy per (sfen_key, master_move)
    # while still keeping full game-weighted evaluation when requested? Actually, keeping all rows
    # up to max_positions sampled evenly across games preserves the true ply 1..30 game distribution.
    if len(raw_rows) > max_positions:
        step = len(raw_rows) / max_positions
        raw_rows = [raw_rows[int(i * step)] for i in range(max_positions)]

    samples: List[OpeningSample] = []
    for gi, src, ply, sfen, prefix, mv in raw_rows:
        key = " ".join(sfen.split()[:3])
        all_master = tuple(m for m, _ in corpus_by_sfen[key].most_common())
        samples.append(
            OpeningSample(
                game_idx=gi,
                source=src,
                ply=ply,
                sfen=sfen,
                moves_prefix=prefix,
                master_move=mv,
                corpus_moves=all_master,
            )
        )
    return samples


def _eval_worker(
    samples: List[OpeningSample],
    engine_path: Path,
    engine_options: Dict[str, str],
    nodes: Optional[int],
    movetime_ms: Optional[int],
    depth: Optional[int],
    referee_path: Optional[Path],
    referee_options: Dict[str, str],
    referee_nodes: Optional[int],
    referee_movetime_ms: Optional[int],
    referee_depth: Optional[int],
) -> List[Dict[str, object]]:
    results: List[Dict[str, object]] = []
    eng = UsiEngineClient(engine_path, engine_options)
    ref = UsiEngineClient(referee_path, referee_options) if referee_path else None
    eng.start()
    if ref:
        ref.start()
    try:
        for s in samples:
            eng.new_game()
            eng.set_position(moves=list(s.moves_prefix) if s.moves_prefix else None)
            go_res = eng.go(depth=depth, nodes=nodes, movetime_ms=movetime_ms)
            chosen = go_res.bestmove
            exact_hit = chosen == s.master_move
            corpus_hit = chosen in s.corpus_moves

            cp_loss: Optional[int] = None
            ref_best: Optional[str] = None
            ref_best_cp: Optional[int] = None
            ref_chosen_cp: Optional[int] = None

            if ref is not None:
                ref.new_game()
                ref.set_position(moves=list(s.moves_prefix) if s.moves_prefix else None)
                r_best = ref.go(depth=referee_depth, nodes=referee_nodes, movetime_ms=referee_movetime_ms)
                ref_best = r_best.bestmove
                ref_best_cp = _info_to_cp(r_best.last_info)
                if chosen == ref_best:
                    cp_loss = 0
                    ref_chosen_cp = ref_best_cp
                elif chosen not in ("resign", "win", "none"):
                    ref.new_game()
                    ref.set_position(moves=list(s.moves_prefix) + [chosen])
                    r_after = ref.go(depth=referee_depth, nodes=referee_nodes, movetime_ms=referee_movetime_ms)
                    opp_cp = _info_to_cp(r_after.last_info)
                    if ref_best_cp is not None and opp_cp is not None:
                        ref_chosen_cp = -opp_cp
                        cp_loss = max(0, ref_best_cp - ref_chosen_cp)

            results.append(
                {
                    "source": s.source,
                    "ply": s.ply,
                    "sfen": s.sfen,
                    "master_move": s.master_move,
                    "corpus_moves": list(s.corpus_moves),
                    "engine_move": chosen,
                    "engine_cp": _info_to_cp(go_res.last_info),
                    "exact_hit": exact_hit,
                    "corpus_hit": corpus_hit,
                    "ref_best": ref_best,
                    "ref_best_cp": ref_best_cp,
                    "ref_chosen_cp": ref_chosen_cp,
                    "cp_loss": cp_loss,
                }
            )
    finally:
        eng.close()
        if ref:
            ref.close()
    return results


def _run_sanity_lines(
    engine_path: Path,
    engine_options: Dict[str, str],
    nodes: Optional[int],
    movetime_ms: Optional[int],
    depth: Optional[int],
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    with UsiEngineClient(engine_path, engine_options) as eng:
        for label, moves in CLASSIC_SANITY_LINES:
            eng.new_game()
            eng.set_position(moves=moves if moves else None)
            res = eng.go(depth=depth, nodes=nodes, movetime_ms=movetime_ms)
            rows.append(
                {
                    "label": label,
                    "moves": moves,
                    "bestmove": res.bestmove,
                    "score_cp": _info_to_cp(res.last_info),
                    "depth": res.last_info.depth if res.last_info else 0,
                }
            )
    return rows


def _summarize_bucket(rows: List[Dict[str, object]]) -> Dict[str, object]:
    n = len(rows)
    if n == 0:
        return {"count": 0}
    exact = sum(1 for r in rows if r["exact_hit"])
    corpus = sum(1 for r in rows if r["corpus_hit"])
    summary: Dict[str, object] = {
        "count": n,
        "exact_hits": exact,
        "exact_rate": round(exact / n, 4),
        "corpus_hits": corpus,
        "corpus_rate": round(corpus / n, 4),
    }
    losses = [int(r["cp_loss"]) for r in rows if r["cp_loss"] is not None]
    if losses:
        summary["referee_evaluated"] = len(losses)
        summary["mean_cp_loss"] = round(sum(losses) / len(losses), 2)
        summary["median_cp_loss"] = round(float(statistics.median(losses)), 2)
        summary["blunder_100cp_rate"] = round(sum(1 for x in losses if x >= 100) / len(losses), 4)
        summary["blunder_200cp_rate"] = round(sum(1 for x in losses if x >= 200) / len(losses), 4)
        summary["ref_exact_rate"] = round(
            sum(1 for r in rows if r["ref_best"] and r["engine_move"] == r["ref_best"]) / len(losses),
            4,
        )
    return summary


def evaluate_opening_quality(
    *,
    suite_path: Path,
    engine_path: Path,
    arbiter_path: Path,
    label: str = "Candidate",
    engine_options: Optional[Dict[str, str]] = None,
    min_ply: int = 1,
    max_ply: int = 30,
    max_games: int = 100,
    max_positions: int = 1000,
    nodes: Optional[int] = 10000,
    movetime_ms: Optional[int] = None,
    depth: Optional[int] = None,
    concurrency: int = 12,
    referee_path: Optional[Path] = None,
    referee_options: Optional[Dict[str, str]] = None,
    referee_nodes: Optional[int] = None,
    referee_movetime_ms: Optional[int] = 100,
    referee_depth: Optional[int] = None,
    out_json: Optional[Path] = None,
) -> Dict[str, object]:
    """Evaluate engine opening move agreement (and optional referee cp-loss) on real games."""
    opts = dict(engine_options or {})
    ref_opts = dict(referee_options or {})
    if nodes is None and movetime_ms is None and depth is None:
        nodes = 10000

    samples = build_opening_samples(
        suite_path,
        arbiter_path,
        min_ply=min_ply,
        max_ply=max_ply,
        max_games=max_games,
        max_positions=max_positions,
    )
    if not samples:
        raise ValueError(f"No valid opening samples found in {suite_path}")

    workers = max(1, min(concurrency, len(samples)))
    shards: List[List[OpeningSample]] = [[] for _ in range(workers)]
    for i, s in enumerate(samples):
        shards[i % workers].append(s)

    all_rows: List[Dict[str, object]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [
            ex.submit(
                _eval_worker,
                shard,
                engine_path,
                opts,
                nodes,
                movetime_ms,
                depth,
                referee_path,
                ref_opts,
                referee_nodes,
                referee_movetime_ms,
                referee_depth,
            )
            for shard in shards
            if shard
        ]
        for fut in concurrent.futures.as_completed(futs):
            all_rows.extend(fut.result())

    all_rows.sort(key=lambda r: (str(r["source"]), int(r["ply"])))

    buckets = {
        "overall": _summarize_bucket(all_rows),
        "ply_01_10": _summarize_bucket([r for r in all_rows if 1 <= int(r["ply"]) <= 10]),
        "ply_11_20": _summarize_bucket([r for r in all_rows if 11 <= int(r["ply"]) <= 20]),
        "ply_21_30": _summarize_bucket([r for r in all_rows if 21 <= int(r["ply"]) <= 30]),
    }

    sanity = _run_sanity_lines(engine_path, opts, nodes, movetime_ms, depth)

    repo_root = Path(__file__).resolve().parents[2]
    report: Dict[str, object] = {
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "git_commit": _git_commit(repo_root),
        "label": label,
        "engine": str(engine_path),
        "options": opts,
        "suite": str(suite_path),
        "limits": {"depth": depth, "nodes": nodes, "movetime_ms": movetime_ms},
        "referee": str(referee_path) if referee_path else None,
        "referee_options": ref_opts if referee_path else {},
        "ply_range": [min_ply, max_ply],
        "summary": buckets,
        "sanity_lines": sanity,
        "samples": all_rows[:200],  # Keep JSON compact while preserving diagnostics
    }

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Pretty console summary
    ov = buckets["overall"]
    print(f"\n=== Opening Evaluation Report: {label} ===")
    print(f"Suite: {suite_path.name} | Positions: {ov['count']} (plies {min_ply}..{max_ply}) | Limits: {report['limits']}")
    for bname in ("overall", "ply_01_10", "ply_11_20", "ply_21_30"):
        b = buckets[bname]
        if b.get("count", 0) == 0:
            continue
        line = (
            f"  {bname:10s} | n={b['count']:4d} | "
            f"Exact Top-1: {b['exact_rate']*100:5.1f}% ({b['exact_hits']:3d}/{b['count']:<3d}) | "
            f"Master-Set: {b['corpus_rate']*100:5.1f}%"
        )
        if "mean_cp_loss" in b:
            line += (
                f" | Mean Loss: {b['mean_cp_loss']:5.1f} cp (med {b['median_cp_loss']:.0f}) "
                f"| Blunder>=100cp: {b['blunder_100cp_rate']*100:4.1f}%"
            )
        print(line)

    print("  --- Classic Opening Sanity Check ---")
    for row in sanity:
        sc = f"{row['score_cp']:+d} cp" if row["score_cp"] is not None else "n/a"
        print(f"    {row['label']:<42s} -> {row['bestmove']:<6s} ({sc}, d={row['depth']})")
    if out_json is not None:
        print(f"Saved opening report to: {out_json}")

    return report
