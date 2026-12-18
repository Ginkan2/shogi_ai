"""Fixed-anchor gauntlet runner for reproducible, non-chained Elo measurement."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from shogi_lab.match_runner import EngineSpec, TimeControl, _git_commit, load_openings, run_match


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _resolve_option_paths(options: Dict[str, str], repo_root: Path) -> Dict[str, str]:
    resolved: Dict[str, str] = {}
    for k, v in options.items():
        if k in ("EvalFile", "BookFile") and v:
            p = Path(v)
            if not p.is_absolute():
                p = (repo_root / p).resolve()
            resolved[k] = str(p)
        else:
            resolved[k] = v
    return resolved


def load_anchors(anchors_path: Path, repo_root: Path, fallback_engine: Path) -> List[Dict[str, object]]:
    raw = json.loads(anchors_path.read_text(encoding="utf-8"))
    default_anchor_eng_raw = raw.get("anchor_engine")
    default_anchor_eng: Optional[Path] = None
    if default_anchor_eng_raw:
        p = Path(default_anchor_eng_raw)
        if not p.is_absolute():
            p = (repo_root / p).resolve()
        if p.exists():
            default_anchor_eng = p
        else:
            print(
                f"[WARN] Frozen anchor_engine not found at {p}; falling back to {fallback_engine}",
                flush=True,
            )

    out: List[Dict[str, object]] = []
    for item in raw.get("anchors", []):
        opts = _resolve_option_paths(dict(item.get("options", {})), repo_root)
        eng_path = default_anchor_eng or fallback_engine
        if item.get("engine"):
            ep = Path(item["engine"])
            if not ep.is_absolute():
                ep = (repo_root / ep).resolve()
            if ep.exists():
                eng_path = ep
        out.append(
            {
                "id": item["id"],
                "name": item["name"],
                "description": item.get("description", ""),
                "frozen": eng_path.resolve() != fallback_engine.resolve(),
                "spec": EngineSpec(name=item["name"], path=eng_path, options=opts),
            }
        )
    return out


def run_gauntlet(
    candidate: EngineSpec,
    anchors_path: Path,
    openings_path: Path,
    arbiter_path: Path,
    tc: TimeControl,
    repo_root: Path,
    games_per_anchor: int = 200,
    max_plies: int = 256,
    concurrency: int = 12,
    anchor_ids: Optional[Sequence[str]] = None,
    shared_options: Optional[Dict[str, str]] = None,
    save_kif: bool = False,
    out_dir: Optional[Path] = None,
) -> Dict[str, object]:
    """Play `candidate` against every fixed anchor and persist full pentanomial logs."""
    anchors = load_anchors(anchors_path, repo_root, candidate.path)
    if anchor_ids:
        wanted = {a.strip().lower() for a in anchor_ids}
        anchors = [a for a in anchors if str(a["id"]).lower() in wanted]

    if not anchors:
        raise ValueError(f"No matching anchors found in {anchors_path} for filter={anchor_ids}")

    openings = load_openings(openings_path)
    if not openings:
        raise ValueError(f"No openings found in {openings_path}")

    if out_dir is None:
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = repo_root / "experiments" / f"gauntlet_{stamp}_{candidate.name}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Normalize candidate EvalFile to absolute path for reproducibility
    cand_opts = _resolve_option_paths(dict(candidate.options), repo_root)
    if shared_options:
        for k, v in shared_options.items():
            cand_opts.setdefault(k, v)
    cand_spec = EngineSpec(name=candidate.name, path=candidate.path, options=cand_opts)

    results: List[Dict[str, object]] = []
    for item in anchors:
        aid = str(item["id"])
        base_spec: EngineSpec = item["spec"]  # type: ignore[assignment]
        anchor_opts = dict(base_spec.options)
        if shared_options:
            for k, v in shared_options.items():
                anchor_opts.setdefault(k, v)
        anchor_spec = EngineSpec(name=base_spec.name, path=base_spec.path, options=anchor_opts)

        print(f"\n================ Gauntlet: {cand_spec.name} vs {anchor_spec.name} ================", flush=True)
        match_dir = out_dir / f"vs_{aid}"
        summary = run_match(
            spec_a=cand_spec,
            spec_b=anchor_spec,
            arbiter_path=arbiter_path,
            tc=tc,
            num_games=games_per_anchor,
            max_plies=max_plies,
            concurrency=concurrency,
            openings=openings,
            openings_path=openings_path,
            use_sprt=False,
            save_kif=save_kif,
            out_dir=match_dir,
            repo_root=repo_root,
            verbose=True,
        )
        results.append(
            {
                "anchor_id": aid,
                "anchor_name": anchor_spec.name,
                "match_dir": str(match_dir.relative_to(repo_root))
                if match_dir.is_relative_to(repo_root)
                else str(match_dir),
                "pairs": summary["pairs"],
                "games": summary["games"],
                "unique_openings_used": summary["unique_openings_used"],
                "wins_a": summary["wins_a"],
                "losses_a": summary["losses_a"],
                "draws": summary["draws"],
                "pentanomial": summary["pentanomial"],
                "score_a": summary["score_a"],
                "ci_95": summary["ci_95"],
                "elo_diff_a": summary["elo_diff_a"],
                "elo_error_95": summary["elo_error_95"],
            }
        )

    git_rev = _git_commit(repo_root)
    if git_rev.endswith("-dirty"):
        print(
            f"[WARN] Running gauntlet on dirty git working tree ({git_rev}). "
            f"Commit changes before recording official benchmark results.",
            flush=True,
        )

    gauntlet_summary: Dict[str, object] = {
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "git_commit": git_rev,
        "candidate": {
            "name": cand_spec.name,
            "path": str(cand_spec.path),
            "sha256": _file_sha256(cand_spec.path) if cand_spec.path.exists() else None,
            "options": cand_spec.options,
        },
        "anchors_file": str(anchors_path),
        "anchor_engines": {
            str(item["id"]): {
                "path": str(item["spec"].path),  # type: ignore[union-attr]
                "sha256": _file_sha256(item["spec"].path) if item["spec"].path.exists() else None,  # type: ignore[union-attr]
                "frozen": bool(item.get("frozen", False)),
            }
            for item in anchors
        },
        "openings_file": str(openings_path),
        "openings_pool": len(openings),
        "games_per_anchor": games_per_anchor,
        "time_control": {
            "depth": tc.depth,
            "nodes": tc.nodes,
            "movetime_ms": tc.movetime_ms,
            "byoyomi_ms": tc.byoyomi_ms,
        },
        "results": results,
    }
    (out_dir / "gauntlet_summary.json").write_text(
        json.dumps(gauntlet_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print("\n================ Gauntlet Summary ================")
    print(f"Candidate: {cand_spec.name} | Openings: {openings_path.name} ({len(openings)} pool)")
    for r in results:
        p = r["pentanomial"]  # type: ignore[index]
        elo = r["elo_diff_a"]
        err = r["elo_error_95"]
        elo_s = f"{elo:+.1f} +/- {err:.1f}" if (elo is not None and err is not None) else str(elo)
        print(
            f"  vs {r['anchor_name']:<12} | {r['pairs']} pairs ({r['games']}g) "
            f"| Penta=[{p['LL']},{p['LD']},{p['DD_WL']},{p['WD']},{p['WW']}] "
            f"| Score={float(r['score_a']) * 100:5.1f}% | Elo={elo_s}"
        )
    print(f"Saved gauntlet report to: {out_dir}")
    return gauntlet_summary
