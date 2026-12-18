"""Opening quality evaluator: external referee cp-loss, move agreement, full-sample logging, and paired statistical tests."""

from __future__ import annotations

import concurrent.futures
import datetime as dt
import json
import math
import statistics
import threading
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from shogi_lab.arbiter import ShogiArbiter
from shogi_lab.csa_parser import load_csa_games
from shogi_lab.match_runner import _git_commit
from shogi_lab.usi_client import UsiEngineClient, UsiInfo

MATE_CP_CAP = 1000
Z_95 = 1.959963984540054


@dataclass(frozen=True)
class OpeningSample:
    game_idx: int
    source: str
    ply: int  # 1-based ply of the move to predict
    sfen: str
    moves_prefix: Tuple[str, ...]
    master_move: str
    corpus_moves: Tuple[str, ...]


CLASSIC_SANITY_LINES: List[Tuple[str, List[str]]] = [
    ("Startpos (1手目)", []),
    ("▲7六歩 (2手目)", ["7g7f"]),
    ("▲2六歩 (2手目)", ["2g2f"]),
    ("▲7六歩△3四歩 (3手目)", ["7g7f", "3c3d"]),
    ("▲2六歩△8四歩 (3手目)", ["2g2f", "8c8d"]),
    ("▲2六歩△3四歩▲7六歩 (4手目)", ["2g2f", "3c3d", "7g7f"]),
    ("▲7六歩△8四歩▲2六歩△8五歩 (5手目)", ["7g7f", "8c8d", "2g2f", "8d8e"]),
    (
        "角換わり基本 ▲7六歩△8四歩▲2六歩△3二金▲7八金△8五歩▲7七角 (8手目)",
        ["7g7f", "8c8d", "2g2f", "4a3b", "6i7h", "8d8e", "8h7g"],
    ),
]


def _info_to_cp(info: Optional[UsiInfo]) -> Optional[int]:
    if info is None:
        return None
    if info.score_mate is not None:
        return MATE_CP_CAP if info.score_mate > 0 else -MATE_CP_CAP
    if info.score_cp is not None:
        return max(-MATE_CP_CAP, min(MATE_CP_CAP, info.score_cp))
    return None


def _two_sided_normal_p(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


def _paired_cp_loss_stats(base_losses: Sequence[int], cand_losses: Sequence[int]) -> Dict[str, object]:
    """Paired t-test + Wilcoxon signed-rank test on (cand_loss - base_loss). Negative delta = improvement."""
    n = len(base_losses)
    if n == 0:
        return {"n": 0}
    diffs = [c - b for b, c in zip(base_losses, cand_losses)]
    mean_base = sum(base_losses) / n
    mean_cand = sum(cand_losses) / n
    mean_diff = sum(diffs) / n

    if n > 1:
        var = sum((d - mean_diff) ** 2 for d in diffs) / (n - 1)
        se = math.sqrt(var / n)
    else:
        se = 0.0

    if se > 1e-12:
        t_stat = mean_diff / se
        p_ttest = _two_sided_normal_p(t_stat)
    elif abs(mean_diff) > 1e-12:
        t_stat = math.copysign(99.0, mean_diff)
        p_ttest = 0.0
    else:
        t_stat = 0.0
        p_ttest = 1.0

    # Wilcoxon signed-rank test (excluding zero differences, average ranks for ties)
    nz = [(abs(d), 1 if d > 0 else -1) for d in diffs if d != 0]
    m = len(nz)
    better = sum(1 for d in diffs if d < 0)
    worse = sum(1 for d in diffs if d > 0)
    ties = n - better - worse
    if m >= 5:
        nz.sort(key=lambda x: x[0])
        w_pos = 0.0
        w_neg = 0.0
        tie_corr = 0.0
        i = 0
        while i < m:
            j = i + 1
            while j < m and nz[j][0] == nz[i][0]:
                j += 1
            avg_rank = 0.5 * (i + 1 + j)
            t_len = j - i
            if t_len > 1:
                tie_corr += t_len * (t_len * t_len - 1)
            for k in range(i, j):
                if nz[k][1] > 0:
                    w_pos += avg_rank
                else:
                    w_neg += avg_rank
            i = j
        mu = m * (m + 1) / 4.0
        var_w = (m * (m + 1) * (2 * m + 1) - 0.5 * tie_corr) / 24.0
        z_wilcox = ((w_pos - mu) / math.sqrt(var_w)) if var_w > 1e-12 else 0.0
        p_wilcox = _two_sided_normal_p(z_wilcox)
    else:
        z_wilcox = 0.0
        p_wilcox = 1.0

    return {
        "n": n,
        "base_mean_cp_loss": round(mean_base, 2),
        "cand_mean_cp_loss": round(mean_cand, 2),
        "delta_cp_loss": round(mean_diff, 2),
        "ci_95_half": round(Z_95 * se, 2),
        "t_stat": round(t_stat, 3),
        "p_value_ttest": round(p_ttest, 6),
        "wilcoxon_z": round(z_wilcox, 3),
        "p_value_wilcoxon": round(p_wilcox, 6),
        "better": better,
        "ties": ties,
        "worse": worse,
    }


def _paired_mcnemar(base_hits: Sequence[bool], cand_hits: Sequence[bool]) -> Dict[str, object]:
    """McNemar's paired test on exact move agreement."""
    n = len(base_hits)
    b = sum(1 for bh, ch in zip(base_hits, cand_hits) if (not bh) and ch)  # cand gained
    c = sum(1 for bh, ch in zip(base_hits, cand_hits) if bh and (not ch))  # cand lost
    bc = b + c
    if bc == 0:
        p = 1.0
        chi2 = 0.0
    else:
        chi2 = (max(0.0, abs(b - c) - 1.0) ** 2) / bc
        p = _two_sided_normal_p(math.sqrt(chi2))
    return {
        "n": n,
        "base_rate": round(sum(1 for x in base_hits if x) / n, 4) if n else 0.0,
        "cand_rate": round(sum(1 for x in cand_hits if x) / n, 4) if n else 0.0,
        "delta_rate": round((b - c) / n, 4) if n else 0.0,
        "cand_only_hits": b,
        "base_only_hits": c,
        "chi2": round(chi2, 3),
        "p_value": round(p, 6),
    }


def _ply_bucket_specs(min_ply: int, max_ply: int) -> List[Tuple[str, int, int]]:
    if max_ply <= 30:
        return [("ply_01_10", 1, 10), ("ply_11_20", 11, 20), ("ply_21_30", 21, 30)]
    if min_ply >= 35 and max_ply <= 120:
        return [("ply_41_60", 41, 60), ("ply_61_85", 61, 85), ("ply_86_110", 86, 110)]
    span = max(1, max_ply - min_ply + 1)
    c1 = min_ply + span // 3 - 1
    c2 = min_ply + (2 * span) // 3 - 1
    return [
        (f"ply_{min_ply:02d}_{c1:02d}", min_ply, c1),
        (f"ply_{c1 + 1:02d}_{c2:02d}", c1 + 1, c2),
        (f"ply_{c2 + 1:02d}_{max_ply:02d}", c2 + 1, max_ply),
    ]


def compare_opening_reports(
    base_report: Dict[str, object],
    cand_report: Dict[str, object],
) -> Dict[str, object]:
    """Run paired significance tests over all exact matched positions between two opening eval JSONs."""
    base_rows = list(base_report.get("samples", []))
    cand_rows = list(cand_report.get("samples", []))
    base_map = {(str(r["source"]), int(r["ply"]), str(r["sfen"])): r for r in base_rows}

    matched: List[Tuple[Dict[str, object], Dict[str, object]]] = []
    for cr in cand_rows:
        key = (str(cr["source"]), int(cr["ply"]), str(cr["sfen"]))
        br = base_map.get(key)
        if br is not None:
            matched.append((br, cr))

    def bucket_compare(pairs: List[Tuple[Dict[str, object], Dict[str, object]]]) -> Dict[str, object]:
        out: Dict[str, object] = {
            "matched": len(pairs),
            "exact_agreement": _paired_mcnemar(
                [bool(b["exact_hit"]) for b, _ in pairs],
                [bool(c["exact_hit"]) for _, c in pairs],
            ),
        }
        cp_pairs = [
            (int(b["cp_loss"]), int(c["cp_loss"]))
            for b, c in pairs
            if b.get("cp_loss") is not None and c.get("cp_loss") is not None
        ]
        if cp_pairs:
            out["cp_loss"] = _paired_cp_loss_stats(
                [x[0] for x in cp_pairs],
                [x[1] for x in cp_pairs],
            )
        return out

    ply_range = cand_report.get("ply_range") or base_report.get("ply_range") or [1, 30]
    specs = _ply_bucket_specs(int(ply_range[0]), int(ply_range[1]))
    res: Dict[str, object] = {
        "base_label": base_report.get("label", "base"),
        "cand_label": cand_report.get("label", "cand"),
        "overall": bucket_compare(matched),
    }
    for bname, lo, hi in specs:
        res[bname] = bucket_compare([(b, c) for b, c in matched if lo <= int(b["ply"]) <= hi])
    return res


def print_opening_comparison(cmp_res: Dict[str, object]) -> None:
    print(f"\n=== Paired Comparison: {cmp_res['cand_label']} vs {cmp_res['base_label']} ===")
    bucket_keys = [k for k in cmp_res.keys() if k not in ("base_label", "cand_label")]
    for bname in bucket_keys:
        b = cmp_res[bname]  # type: ignore[index]
        m = b["matched"]
        if m == 0:
            continue
        ag = b["exact_agreement"]
        line = (
            f"  {bname:10s} (n={m:4d}) | "
            f"Exact: {ag['base_rate']*100:4.1f}% -> {ag['cand_rate']*100:4.1f}% "
            f"({ag['delta_rate']*100:+4.1f}pp, McNemar p={ag['p_value']:.4f})"
        )
        if "cp_loss" in b:
            cp = b["cp_loss"]
            line += (
                f" | cpLoss: {cp['base_mean_cp_loss']:5.1f} -> {cp['cand_mean_cp_loss']:5.1f} "
                f"(Δ={cp['delta_cp_loss']:+5.1f} ± {cp['ci_95_half']:4.1f} cp, "
                f"t-p={cp['p_value_ttest']:.4f}, W-p={cp['p_value_wilcoxon']:.4f}, "
                f"B/T/W={cp['better']}/{cp['ties']}/{cp['worse']})"
            )
        print(line)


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
    max_games: int = 120,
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


class _RefereeCache:
    """Thread-safe persistent cache for deterministic fixed-node referee evaluations."""

    def __init__(self, path: Optional[Path], signature: str) -> None:
        self.path = path
        self.signature = signature
        self._lock = threading.Lock()
        self.best_map: Dict[str, Tuple[str, Optional[int]]] = {}
        self.after_map: Dict[str, Optional[int]] = {}
        self._dirty = False

        if path is not None and path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if data.get("signature") == signature:
                    for k, v in data.get("best_map", {}).items():
                        self.best_map[k] = (str(v[0]), v[1])
                    for k, v in data.get("after_map", {}).items():
                        self.after_map[k] = v
            except Exception:
                pass

    def get_best(self, pos_key: str) -> Optional[Tuple[str, Optional[int]]]:
        with self._lock:
            return self.best_map.get(pos_key)

    def put_best(self, pos_key: str, best_move: str, best_cp: Optional[int]) -> None:
        with self._lock:
            self.best_map[pos_key] = (best_move, best_cp)
            self._dirty = True

    def get_after(self, move_key: str) -> Tuple[bool, Optional[int]]:
        with self._lock:
            if move_key in self.after_map:
                return True, self.after_map[move_key]
            return False, None

    def put_after(self, move_key: str, opp_cp: Optional[int]) -> None:
        with self._lock:
            self.after_map[move_key] = opp_cp
            self._dirty = True

    def save(self) -> None:
        if self.path is None or not self._dirty:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "signature": self.signature,
            "best_map": {k: [v[0], v[1]] for k, v in self.best_map.items()},
            "after_map": self.after_map,
        }
        self.path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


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
    ref_cache: Optional[_RefereeCache],
) -> List[Dict[str, object]]:
    results: List[Dict[str, object]] = []
    eng = UsiEngineClient(engine_path, engine_options)
    ref: Optional[UsiEngineClient] = None
    eng.start()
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

            if referee_path is not None:
                pos_key = " ".join(s.sfen.split()[:3])
                cached_best = ref_cache.get_best(pos_key) if ref_cache else None
                if cached_best is not None:
                    ref_best, ref_best_cp = cached_best
                else:
                    if ref is None:
                        ref = UsiEngineClient(referee_path, referee_options)
                        ref.start()
                    ref.new_game()
                    ref.set_position(moves=list(s.moves_prefix) if s.moves_prefix else None)
                    r_best = ref.go(
                        depth=referee_depth,
                        nodes=referee_nodes,
                        movetime_ms=referee_movetime_ms,
                    )
                    ref_best = r_best.bestmove
                    ref_best_cp = _info_to_cp(r_best.last_info)
                    if ref_cache:
                        ref_cache.put_best(pos_key, ref_best, ref_best_cp)

                if chosen == ref_best:
                    cp_loss = 0
                    ref_chosen_cp = ref_best_cp
                elif chosen not in ("resign", "win", "none"):
                    mv_key = f"{pos_key}|{chosen}"
                    hit, opp_cp = ref_cache.get_after(mv_key) if ref_cache else (False, None)
                    if not hit:
                        if ref is None:
                            ref = UsiEngineClient(referee_path, referee_options)
                            ref.start()
                        ref.new_game()
                        ref.set_position(moves=list(s.moves_prefix) + [chosen])
                        r_after = ref.go(
                            depth=referee_depth,
                            nodes=referee_nodes,
                            movetime_ms=referee_movetime_ms,
                        )
                        opp_cp = _info_to_cp(r_after.last_info)
                        if ref_cache:
                            ref_cache.put_after(mv_key, opp_cp)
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
        mean_l = sum(losses) / len(losses)
        se_l = (
            math.sqrt(sum((x - mean_l) ** 2 for x in losses) / (len(losses) - 1) / len(losses))
            if len(losses) > 1
            else 0.0
        )
        summary["referee_evaluated"] = len(losses)
        summary["mean_cp_loss"] = round(mean_l, 2)
        summary["ci_95_cp_loss"] = round(Z_95 * se_l, 2)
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
    max_games: int = 120,
    max_positions: int = 1000,
    nodes: Optional[int] = 15000,
    movetime_ms: Optional[int] = None,
    depth: Optional[int] = None,
    concurrency: int = 12,
    referee_path: Optional[Path] = None,
    referee_options: Optional[Dict[str, str]] = None,
    referee_nodes: Optional[int] = None,
    referee_movetime_ms: Optional[int] = None,
    referee_depth: Optional[int] = None,
    referee_cache_path: Optional[Path] = None,
    compare_path: Optional[Path] = None,
    out_json: Optional[Path] = None,
) -> Dict[str, object]:
    """Evaluate engine opening cp-loss (via external referee) and move agreement on all positions."""
    opts = dict(engine_options or {})
    ref_opts = dict(referee_options or {})
    if nodes is None and movetime_ms is None and depth is None:
        nodes = 15000

    if referee_path is not None and referee_nodes is None and referee_movetime_ms is None and referee_depth is None:
        referee_nodes = 100000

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

    ref_cache: Optional[_RefereeCache] = None
    if referee_path is not None and referee_cache_path is not None:
        sig = json.dumps(
            {
                "referee": str(referee_path.resolve()),
                "opts": sorted(ref_opts.items()),
                "nodes": referee_nodes,
                "movetime_ms": referee_movetime_ms,
                "depth": referee_depth,
            },
            sort_keys=True,
        )
        ref_cache = _RefereeCache(referee_cache_path, sig)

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
                ref_cache,
            )
            for shard in shards
            if shard
        ]
        for fut in concurrent.futures.as_completed(futs):
            all_rows.extend(fut.result())

    if ref_cache is not None:
        ref_cache.save()

    all_rows.sort(key=lambda r: (str(r["source"]), int(r["ply"])))

    specs = _ply_bucket_specs(min_ply, max_ply)
    buckets: Dict[str, Dict[str, object]] = {
        "overall": _summarize_bucket(all_rows),
    }
    for bname, lo, hi in specs:
        buckets[bname] = _summarize_bucket([r for r in all_rows if lo <= int(r["ply"]) <= hi])

    sanity = _run_sanity_lines(engine_path, opts, nodes, movetime_ms, depth) if min_ply <= 10 else []

    repo_root = Path(__file__).resolve().parents[2]
    git_rev = _git_commit(repo_root)
    if git_rev.endswith("-dirty"):
        print(
            f"[WARN] Running eval-opening on dirty git working tree ({git_rev}). "
            f"Commit changes before recording official benchmark results.",
            flush=True,
        )

    report: Dict[str, object] = {
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "git_commit": git_rev,
        "label": label,
        "engine": str(engine_path),
        "options": opts,
        "suite": str(suite_path),
        "limits": {"depth": depth, "nodes": nodes, "movetime_ms": movetime_ms},
        "referee": str(referee_path) if referee_path else None,
        "referee_options": ref_opts if referee_path else {},
        "referee_limits": (
            {"depth": referee_depth, "nodes": referee_nodes, "movetime_ms": referee_movetime_ms}
            if referee_path
            else None
        ),
        "ply_range": [min_ply, max_ply],
        "summary": buckets,
        "sanity_lines": sanity,
        # Save ALL evaluated positions (never truncate) so exact paired tests work on 100% of samples
        "samples": all_rows,
    }

    cmp_res: Optional[Dict[str, object]] = None
    if compare_path is not None and compare_path.exists():
        base_report = json.loads(compare_path.read_text(encoding="utf-8"))
        cmp_res = compare_opening_reports(base_report, report)
        report["paired_comparison"] = cmp_res

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Pretty console summary
    ov = buckets["overall"]
    print(f"\n=== Opening Evaluation Report: {label} (git={git_rev}) ===")
    print(
        f"Suite: {suite_path.name} | Positions: {ov['count']} (plies {min_ply}..{max_ply}) "
        f"| Limits: {report['limits']} | Referee: {referee_path.name if referee_path else 'None'}"
    )
    for bname in buckets.keys():
        b = buckets[bname]
        if b.get("count", 0) == 0:
            continue
        line = (
            f"  {bname:10s} | n={b['count']:4d} | "
            f"Exact Top-1: {b['exact_rate']*100:5.1f}% ({b['exact_hits']:3d}/{b['count']:<4d}) | "
            f"Master-Set: {b['corpus_rate']*100:5.1f}%"
        )
        if "mean_cp_loss" in b:
            line += (
                f" | Mean Loss: {b['mean_cp_loss']:5.1f} ± {b['ci_95_cp_loss']:4.1f} cp "
                f"(med {b['median_cp_loss']:.0f}) | RefTop1: {b['ref_exact_rate']*100:4.1f}% "
                f"| >=100cp: {b['blunder_100cp_rate']*100:4.1f}%"
            )
        print(line)

    if cmp_res is not None:
        print_opening_comparison(cmp_res)

    if sanity:
        print("  --- Classic Opening Sanity Check ---")
        for row in sanity:
            sc = f"{row['score_cp']:+d} cp" if row["score_cp"] is not None else "n/a"
            print(f"    {row['label']:<42s} -> {row['bestmove']:<6s} ({sc}, d={row['depth']})")
    if out_json is not None:
        print(f"Saved opening report ({len(all_rows)} samples) to: {out_json}")

    return report
