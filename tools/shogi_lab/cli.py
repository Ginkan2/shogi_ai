"""Unified CLI entrypoint for shogi_lab."""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path
from typing import Dict, List, Optional

from shogi_lab.benchmark import run_benchmark
from shogi_lab.cui_play import play_cui
from shogi_lab.match_runner import EngineSpec, TimeControl, load_openings, run_match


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
    p_match.add_argument("--sprt", action="store_true", help="Enable SPRT early stopping")
    p_match.add_argument("--elo0", type=float, default=0.0)
    p_match.add_argument("--elo1", type=float, default=20.0)
    p_match.add_argument("--no-kif", action="store_true", help="Skip exporting per-game KIF files")
    p_match.add_argument("--out-dir", type=Path, default=None)
    p_match.add_argument("--no-save", action="store_true")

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
            use_sprt=args.sprt,
            sprt_elo0=args.elo0,
            sprt_elo1=args.elo1,
            save_kif=not args.no_kif,
            out_dir=out_dir,
            repo_root=repo_root,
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

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
