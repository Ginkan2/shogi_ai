"""Search & tactical benchmark suite runner (NPS, depth, seldepth, solve rate, diff comparison)."""

from __future__ import annotations

import datetime as dt
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from shogi_lab.usi_client import UsiEngineClient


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


def run_benchmark(
    engine_path: Path,
    suite_path: Path,
    *,
    options: Optional[Dict[str, str]] = None,
    depth: Optional[int] = None,
    movetime_ms: Optional[int] = None,
    out_path: Optional[Path] = None,
    compare_path: Optional[Path] = None,
    repo_root: Optional[Path] = None,
) -> Dict[str, Any]:
    suite = json.loads(suite_path.read_text(encoding="utf-8"))
    positions: List[Dict[str, Any]] = suite["positions"]

    if depth is None and movetime_ms is None:
        movetime_ms = 500

    results: List[Dict[str, Any]] = []
    total_nodes = 0
    total_time_ms = 0
    sum_depth = 0
    sum_seldepth = 0
    tactical_total = 0
    tactical_solved = 0

    with UsiEngineClient(engine_path, options) as engine:
        for item in positions:
            engine.new_game()
            engine.set_position(sfen=item["sfen"])

            t0 = time.perf_counter()
            go_res = engine.go(depth=depth, movetime_ms=movetime_ms)
            wall_ms = int((time.perf_counter() - t0) * 1000)

            info = go_res.last_info
            nodes = info.nodes if info else 0
            d = info.depth if info else 0
            sd = info.seldepth if info else 0
            t_ms = max(1, info.time_ms if (info and info.time_ms > 0) else wall_ms)
            nps = int(nodes * 1000 / t_ms)

            total_nodes += nodes
            total_time_ms += t_ms
            sum_depth += d
            sum_seldepth += sd

            expected = item.get("best_moves")
            avoid = item.get("avoid_moves")
            solved: Optional[bool] = None
            if expected or avoid:
                tactical_total += 1
                ok = True
                if expected and go_res.bestmove not in expected:
                    ok = False
                if avoid and go_res.bestmove in avoid:
                    ok = False
                solved = ok
                if ok:
                    tactical_solved += 1

            results.append(
                {
                    "id": item["id"],
                    "category": item.get("category", "general"),
                    "bestmove": go_res.bestmove,
                    "depth": d,
                    "seldepth": sd,
                    "nodes": nodes,
                    "time_ms": t_ms,
                    "nps": nps,
                    "score_cp": info.score_cp if info else None,
                    "score_mate": info.score_mate if info else None,
                    "solved": solved,
                }
            )

    n = max(1, len(results))
    agg_nps = int(total_nodes * 1000 / max(1, total_time_ms))
    avg_depth = sum_depth / n
    avg_seldepth = sum_seldepth / n

    report: Dict[str, Any] = {
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "git_commit": _git_commit(repo_root) if repo_root else "unknown",
        "engine": str(engine_path),
        "options": dict(options or {}),
        "suite": str(suite_path),
        "limit": {"depth": depth, "movetime_ms": movetime_ms},
        "summary": {
            "positions": len(results),
            "total_nodes": total_nodes,
            "total_time_ms": total_time_ms,
            "aggregate_nps": agg_nps,
            "avg_depth": round(avg_depth, 2),
            "avg_seldepth": round(avg_seldepth, 2),
            "tactical_solved": tactical_solved,
            "tactical_total": tactical_total,
            "tactical_rate": round(tactical_solved / tactical_total, 4) if tactical_total else None,
        },
        "results": results,
    }

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Print formatted benchmark table
    print(f"\n=== Benchmark Report ({engine_path.name}, options={options or {}}) ===")
    print(f"{'ID':<24} {'Cat':<10} {'Best':<7} {'D/SD':<7} {'Nodes':>10} {'NPS':>10} {'Time':>7} {'Check'}")
    print("-" * 88)
    for r in results:
        chk = "-" if r["solved"] is None else ("PASS" if r["solved"] else "FAIL")
        print(
            f"{r['id']:<24} {r['category']:<10} {r['bestmove']:<7} "
            f"{r['depth']:>2}/{r['seldepth']:<4} {r['nodes']:>10,} {r['nps']:>10,} "
            f"{r['time_ms']:>5}ms {chk}"
        )
    print("-" * 88)
    tac_str = (
        f"{tactical_solved}/{tactical_total} ({100.0 * tactical_solved / tactical_total:.1f}%)"
        if tactical_total
        else "n/a"
    )
    print(
        f"Aggregate: nodes={total_nodes:,} | time={total_time_ms}ms | NPS={agg_nps:,} | "
        f"avg_depth={avg_depth:.2f} (sel={avg_seldepth:.2f}) | tactical={tac_str}"
    )

    if compare_path is not None and compare_path.exists():
        base = json.loads(compare_path.read_text(encoding="utf-8"))["summary"]
        cur = report["summary"]
        nps_pct = ((cur["aggregate_nps"] - base["aggregate_nps"]) / max(1, base["aggregate_nps"])) * 100.0
        nodes_pct = ((cur["total_nodes"] - base["total_nodes"]) / max(1, base["total_nodes"])) * 100.0
        d_diff = cur["avg_depth"] - base["avg_depth"]
        print(f"\n=== Diff vs {compare_path.name} ===")
        print(
            f"NPS: {base['aggregate_nps']:,} -> {cur['aggregate_nps']:,} ({nps_pct:+.1f}%) | "
            f"Nodes: {base['total_nodes']:,} -> {cur['total_nodes']:,} ({nodes_pct:+.1f}%) | "
            f"AvgDepth: {base['avg_depth']:.2f} -> {cur['avg_depth']:.2f} ({d_diff:+.2f})"
        )

    if out_path is not None:
        print(f"Saved report to: {out_path}")

    return report
