"""Unified CLI entrypoint for shogi_lab."""

from __future__ import annotations

import argparse
import datetime as dt
import subprocess
from pathlib import Path
from typing import Dict, List, Optional

from shogi_lab.benchmark import run_benchmark
from shogi_lab.cui_play import play_cui
from shogi_lab.gauntlet import run_gauntlet
from shogi_lab.match_runner import EngineSpec, TimeControl, load_openings, run_match
from shogi_lab.openings import extract_balanced_openings
from shogi_lab.train_nnue_torch import train_nnue_torch


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _default_engine_path() -> Path:
    return _default_repo_root() / "build" / "shogi_engine"


def _parse_options(pairs: Optional[List[str]]) -> Dict[str, str]:
    opts: Dict[str, str] = {}
    for item in pairs or []:
        if "=" not in item:
            raise argparse.ArgumentTypeError(f"Option must be Key=Value, got: {item}")
        k, v = item.split("=", 1)
        opts[k.strip()] = v.strip()
    return opts


def main(argv: Optional[List[str]] = None) -> int:
    repo_root = _default_repo_root()
    parser = argparse.ArgumentParser(prog="shogi-lab", description="shogi_ai research & play CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    # --- match subcommand ---
    p_match = sub.add_parser("match", help="Run automated USI-vs-USI match")
    p_match.add_argument("--engine-a", type=Path, default=_default_engine_path())
    p_match.add_argument("--engine-b", type=Path, default=_default_engine_path())
    p_match.add_argument("--name-a", type=str, default="EngineA")
    p_match.add_argument("--name-b", type=str, default="EngineB")
    p_match.add_argument("--opt-a", action="append", help="USI option for A (Key=Value)")
    p_match.add_argument("--opt-b", action="append", help="USI option for B (Key=Value)")
    p_match.add_argument("--arbiter", type=Path, default=_default_engine_path())
    p_match.add_argument("--openings", type=Path, default=None, help="SFEN opening book for paired games")
    p_match.add_argument("--games", type=int, default=20)
    p_match.add_argument("--depth", type=int, default=None)
    p_match.add_argument("--nodes", type=int, default=None)
    p_match.add_argument("--movetime", type=int, default=None, help="Move time in ms")
    p_match.add_argument("--byoyomi", type=int, default=None, help="Byoyomi in ms")
    p_match.add_argument("--max-plies", type=int, default=256)
    p_match.add_argument("--concurrency", type=int, default=4)
    p_match.add_argument("--sprt", action="store_true", help="Enable pentanomial SPRT early stopping")
    p_match.add_argument("--elo0", type=float, default=0.0)
    p_match.add_argument("--elo1", type=float, default=20.0)
    p_match.add_argument("--min-pairs", type=int, default=25, help="Minimum opening pairs before SPRT can stop")
    p_match.add_argument("--no-kif", action="store_true", help="Skip exporting per-game KIF files")
    p_match.add_argument("--out-dir", type=Path, default=None)
    p_match.add_argument("--no-save", action="store_true")

    # --- gauntlet subcommand ---
    p_gauntlet = sub.add_parser("gauntlet", help="Evaluate a candidate against fixed anchor opponents")
    p_gauntlet.add_argument("--engine", type=Path, default=_default_engine_path())
    p_gauntlet.add_argument("--name", type=str, required=True, help="Candidate label")
    p_gauntlet.add_argument("--opt", action="append", help="USI option for candidate (Key=Value)")
    p_gauntlet.add_argument("--shared-opt", action="append", help="USI option applied to both sides (Key=Value)")
    p_gauntlet.add_argument("--anchors-file", type=Path, default=repo_root / "data" / "anchors.json")
    p_gauntlet.add_argument("--anchors", type=str, default=None, help="Comma-separated anchor IDs (e.g. pst,gen2,gen4)")
    p_gauntlet.add_argument("--openings", type=Path, default=repo_root / "data" / "openings" / "balanced_500.sfen")
    p_gauntlet.add_argument("--arbiter", type=Path, default=_default_engine_path())
    p_gauntlet.add_argument("--games", type=int, default=200, help="Games per anchor (even; 200 = 100 pairs)")
    p_gauntlet.add_argument("--depth", type=int, default=None)
    p_gauntlet.add_argument("--nodes", type=int, default=None)
    p_gauntlet.add_argument("--movetime", type=int, default=100, help="Move time in ms")
    p_gauntlet.add_argument("--byoyomi", type=int, default=None)
    p_gauntlet.add_argument("--max-plies", type=int, default=256)
    p_gauntlet.add_argument("--concurrency", type=int, default=12)
    p_gauntlet.add_argument("--save-kif", action="store_true", help="Also export per-game KIF files")
    p_gauntlet.add_argument("--out-dir", type=Path, default=None)

    # --- extract-openings subcommand ---
    p_open = sub.add_parser("extract-openings", help="Extract balanced deduplicated openings from self-play TSVs")
    p_open.add_argument("--data", type=Path, nargs="+", required=True, help="Input self-play .tsv file(s)")
    p_open.add_argument("--out", type=Path, default=repo_root / "data" / "openings" / "balanced_500.sfen")
    p_open.add_argument("--count", type=int, default=500)
    p_open.add_argument("--min-ply", type=int, default=12)
    p_open.add_argument("--max-ply", type=int, default=24)
    p_open.add_argument("--max-abs-eval", type=float, default=150.0)
    p_open.add_argument("--seed", type=int, default=20261218)
    p_open.add_argument("--arbiter", type=Path, default=_default_engine_path())

    # --- bench subcommand ---
    p_bench = sub.add_parser("bench", help="Run NPS, depth, and tactical benchmark suite")
    p_bench.add_argument("--engine", type=Path, default=_default_engine_path())
    p_bench.add_argument(
        "--suite",
        type=Path,
        default=repo_root / "data" / "suites" / "bench_positions.json",
    )
    p_bench.add_argument("--opt", action="append", help="USI option (Key=Value)")
    p_bench.add_argument("--depth", type=int, default=None)
    p_bench.add_argument("--movetime", type=int, default=None, help="Move time per position in ms")
    p_bench.add_argument("--compare", type=Path, default=None, help="Baseline benchmark JSON to compare")
    p_bench.add_argument("--out", type=Path, default=None)
    p_bench.add_argument("--no-save", action="store_true")

    # --- play subcommand ---
    p_play = sub.add_parser("play", help="Play Human vs AI in CUI")
    p_play.add_argument("--engine", type=Path, default=_default_engine_path())
    p_play.add_argument("--arbiter", type=Path, default=_default_engine_path())
    p_play.add_argument("--side", choices=["b", "w"], default="b", help="Human side (b=Sente, w=Gote)")
    p_play.add_argument("--opt", action="append", help="USI option (Key=Value)")
    p_play.add_argument("--depth", type=int, default=None)
    p_play.add_argument("--movetime", type=int, default=1000, help="AI think time in ms")

    # --- selfplay subcommand ---
    p_sp = sub.add_parser("selfplay", help="Generate labeled self-play dataset (.tsv) via C++ engine")
    p_sp.add_argument("--engine", type=Path, default=_default_engine_path())
    p_sp.add_argument("--games", type=int, default=400)
    p_sp.add_argument("--threads", type=int, default=16)
    p_sp.add_argument("--depth", type=int, default=0)
    p_sp.add_argument("--nodes", type=int, default=2000)
    p_sp.add_argument("--random-plies", type=int, default=8)
    p_sp.add_argument("--max-plies", type=int, default=220)
    p_sp.add_argument("--evaluator", type=str, default="pst")
    p_sp.add_argument("--eval-file", type=str, default="")
    p_sp.add_argument("--out", type=Path, default=repo_root / "experiments" / "selfplay.tsv")
    p_sp.add_argument("--seed", type=int, default=20261218)

    # --- train-nnue subcommand ---
    p_tr = sub.add_parser("train-nnue", help="Train and export quantized .nnue weights")
    p_tr.add_argument("--backend", choices=["cpp", "torch"], default="cpp")
    p_tr.add_argument("--engine", type=Path, default=_default_engine_path())
    p_tr.add_argument("--data", type=Path, required=True)
    p_tr.add_argument("--out", type=Path, default=repo_root / "data" / "weights" / "shogi_v1.nnue")
    p_tr.add_argument("--epochs", type=int, default=20)
    p_tr.add_argument("--batch-size", type=int, default=1024)
    p_tr.add_argument("--threads", type=int, default=16)
    p_tr.add_argument("--lr", type=float, default=0.004)
    p_tr.add_argument("--wd", type=float, default=1e-4)
    p_tr.add_argument("--lambda", dest="result_lambda", type=float, default=0.35)
    p_tr.add_argument("--seed", type=int, default=42)

    args = parser.parse_args(argv)

    if args.command == "match":
        spec_a = EngineSpec(args.name_a, args.engine_a, _parse_options(args.opt_a))
        spec_b = EngineSpec(args.name_b, args.engine_b, _parse_options(args.opt_b))
        tc = TimeControl(
            depth=args.depth,
            nodes=args.nodes,
            movetime_ms=args.movetime,
            byoyomi_ms=args.byoyomi,
        )
        if tc.depth is None and tc.nodes is None and tc.movetime_ms is None and tc.byoyomi_ms is None:
            tc.movetime_ms = 200

        openings = load_openings(args.openings) if args.openings else None

        out_dir: Optional[Path] = None
        if not args.no_save:
            if args.out_dir is not None:
                out_dir = args.out_dir
            else:
                stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
                out_dir = repo_root / "experiments" / f"match_{stamp}_{args.name_a}_vs_{args.name_b}"

        run_match(
            spec_a=spec_a,
            spec_b=spec_b,
            arbiter_path=args.arbiter,
            tc=tc,
            num_games=args.games,
            max_plies=args.max_plies,
            concurrency=args.concurrency,
            openings=openings,
            openings_path=args.openings,
            use_sprt=args.sprt,
            sprt_elo0=args.elo0,
            sprt_elo1=args.elo1,
            min_pairs=args.min_pairs,
            save_kif=not args.no_kif,
            out_dir=out_dir,
            repo_root=repo_root,
        )
        return 0

    if args.command == "gauntlet":
        cand = EngineSpec(args.name, args.engine, _parse_options(args.opt))
        tc = TimeControl(
            depth=args.depth,
            nodes=args.nodes,
            movetime_ms=None if (args.depth or args.nodes or args.byoyomi) else args.movetime,
            byoyomi_ms=args.byoyomi,
        )
        anchor_ids = [s.strip() for s in args.anchors.split(",") if s.strip()] if args.anchors else None
        run_gauntlet(
            candidate=cand,
            anchors_path=args.anchors_file,
            openings_path=args.openings,
            arbiter_path=args.arbiter,
            tc=tc,
            repo_root=repo_root,
            games_per_anchor=args.games,
            max_plies=args.max_plies,
            concurrency=args.concurrency,
            anchor_ids=anchor_ids,
            shared_options=_parse_options(args.shared_opt),
            save_kif=args.save_kif,
            out_dir=args.out_dir,
        )
        return 0

    if args.command == "extract-openings":
        res = extract_balanced_openings(
            tsv_paths=args.data,
            out_path=args.out,
            count=args.count,
            min_ply=args.min_ply,
            max_ply=args.max_ply,
            max_abs_eval=args.max_abs_eval,
            seed=args.seed,
            arbiter_path=args.arbiter,
        )
        print(
            f"[Openings] Scanned {res['scanned_lines']} rows across {res['qualifying_games']} games "
            f"-> {res['unique_pool']} unique candidates -> wrote {res['written']} verified openings to {args.out}"
        )
        return 0

    if args.command == "bench":
        out_path: Optional[Path] = None
        if not args.no_save:
            if args.out is not None:
                out_path = args.out
            else:
                stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
                out_path = repo_root / "experiments" / f"bench_{stamp}.json"

        run_benchmark(
            engine_path=args.engine,
            suite_path=args.suite,
            options=_parse_options(args.opt),
            depth=args.depth,
            movetime_ms=args.movetime,
            out_path=out_path,
            compare_path=args.compare,
            repo_root=repo_root,
        )
        return 0

    if args.command == "play":
        play_cui(
            engine_path=args.engine,
            arbiter_path=args.arbiter,
            human_side=args.side,
            options=_parse_options(args.opt),
            depth=args.depth,
            movetime_ms=args.movetime if args.depth is None else None,
        )
        return 0

    if args.command == "selfplay":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(args.engine),
            "selfplay",
            "--games", str(args.games),
            "--threads", str(args.threads),
            "--depth", str(args.depth),
            "--nodes", str(args.nodes),
            "--random-plies", str(args.random_plies),
            "--max-plies", str(args.max_plies),
            "--evaluator", args.evaluator,
            "--out", str(args.out),
            "--seed", str(args.seed),
        ]
        if args.eval_file:
            cmd += ["--eval-file", args.eval_file]
        return subprocess.call(cmd)

    if args.command == "train-nnue":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        if args.backend == "torch":
            train_nnue_torch(
                data_path=args.data,
                output_path=args.out,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                weight_decay=args.wd,
                result_lambda=args.result_lambda,
                seed=args.seed,
            )
            return 0
        cmd = [
            str(args.engine),
            "train-nnue",
            "--data", str(args.data),
            "--out", str(args.out),
            "--epochs", str(args.epochs),
            "--batch-size", str(args.batch_size),
            "--threads", str(args.threads),
            "--lr", str(args.lr),
            "--wd", str(args.wd),
            "--lambda", str(args.result_lambda),
            "--seed", str(args.seed),
        ]
        return subprocess.call(cmd)

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
