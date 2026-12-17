"""Interactive CUI Human-vs-AI Shogi play interface."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

from shogi_lab.arbiter import ShogiArbiter
from shogi_lab.usi_client import UsiEngineClient, UsiInfo


def _format_score(info: Optional[UsiInfo]) -> str:
    if info is None:
        return "n/a"
    if info.score_mate is not None:
        return f"mate {info.score_mate:+d}"
    if info.score_cp is not None:
        return f"{info.score_cp:+d} cp"
    return "n/a"


def play_cui(
    engine_path: Path,
    arbiter_path: Path,
    human_side: str = "b",
    options: Optional[Dict[str, str]] = None,
    depth: Optional[int] = None,
    movetime_ms: Optional[int] = 1000,
) -> None:
    """Launch an interactive terminal game against a USI engine."""
    moves: List[str] = []

    print("=== shogi_ai CUI 対局モード ===")
    print(f"あなた: {'先手 (Black / 大文字)' if human_side == 'b' else '後手 (White / 小文字)'}")
    print("指し手入力例: 7g7f, 2b8h+, P*5e | コマンド: legal, sfen, resign, quit\n")

    with (
        UsiEngineClient(engine_path, options) as engine,
        ShogiArbiter(arbiter_path) as arbiter,
    ):
        engine.new_game()
        arbiter.reset_startpos()

        while True:
            print(arbiter.pretty())
            status, turn, in_check = arbiter.status()
            if status != "ONGOING":
                print(f"対局終了: {status}")
                break

            turn_label = "先手 (b)" if turn == "b" else "後手 (w)"
            check_note = " [王手!]" if in_check else ""

            if turn == human_side:
                while True:
                    try:
                        raw = input(f"手番 {turn_label}{check_note} > ").strip()
                    except (EOFError, KeyboardInterrupt):
                        print("\n終了します。")
                        return

                    if not raw:
                        continue
                    if raw in ("quit", "exit"):
                        print("終了します。")
                        return
                    if raw == "resign":
                        print("投了しました。AIの勝ちです。")
                        return
                    if raw == "legal":
                        legal = arbiter.legal_moves()
                        print(f"合法手 ({len(legal)}手): {' '.join(legal)}")
                        continue
                    if raw == "sfen":
                        print(arbiter.sfen())
                        continue

                    ok, new_status = arbiter.play(raw)
                    if not ok:
                        print(f"非合法手または形式エラー: {raw} ('legal' で合法手一覧を表示)")
                        continue
                    moves.append(raw)
                    if new_status != "ONGOING":
                        print(arbiter.pretty())
                        print(f"対局終了: {new_status}")
                        return
                    break
            else:
                print(f"AI ({turn_label}) 思考中...", flush=True)
                engine.set_position(moves=moves)
                res = engine.go(depth=depth, movetime_ms=movetime_ms)
                if res.bestmove == "resign":
                    print("AIが投了しました。あなたの勝ちです！")
                    break

                ok, new_status = arbiter.play(res.bestmove)
                if not ok:
                    print(f"AIが非合法手 {res.bestmove} を返しました。あなたの勝ちです。")
                    break

                moves.append(res.bestmove)
                info = res.last_info
                pv_str = " ".join(info.pv[:6]) if info and info.pv else ""
                print(
                    f"AI の指し手: {res.bestmove} "
                    f"(評価: {_format_score(info)}, depth={info.depth if info else 0}, "
                    f"nps={info.nps if info else 0}, pv={pv_str})\n"
                )
                if new_status != "ONGOING":
                    print(arbiter.pretty())
                    print(f"対局終了: {new_status}")
                    break
