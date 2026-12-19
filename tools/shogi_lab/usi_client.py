"""USI protocol subprocess client for communicating with any USI Shogi engine."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class UsiInfo:
    depth: int = 0
    seldepth: int = 0
    score_cp: Optional[int] = None
    score_mate: Optional[int] = None
    score_bound: Optional[str] = None  # "lowerbound" | "upperbound" | None
    nodes: int = 0
    time_ms: int = 0
    nps: int = 0
    pv: List[str] = field(default_factory=list)
    raw: str = ""


@dataclass
class GoResult:
    bestmove: str
    ponder: Optional[str] = None
    last_info: Optional[UsiInfo] = None


def parse_info_line(line: str) -> UsiInfo:
    tokens = line.split()
    info = UsiInfo(raw=line)
    i = 1
    while i < len(tokens):
        tok = tokens[i]
        if tok == "depth" and i + 1 < len(tokens):
            info.depth = int(tokens[i + 1])
            i += 2
        elif tok == "seldepth" and i + 1 < len(tokens):
            info.seldepth = int(tokens[i + 1])
            i += 2
        elif tok == "nodes" and i + 1 < len(tokens):
            info.nodes = int(tokens[i + 1])
            i += 2
        elif tok == "time" and i + 1 < len(tokens):
            info.time_ms = int(tokens[i + 1])
            i += 2
        elif tok == "nps" and i + 1 < len(tokens):
            info.nps = int(tokens[i + 1])
            i += 2
        elif tok == "score" and i + 2 < len(tokens):
            kind = tokens[i + 1]
            val = tokens[i + 2]
            if kind == "cp":
                info.score_cp = int(val)
            elif kind == "mate":
                if val not in ("+", "-"):
                    info.score_mate = int(val)
            i += 3
            if i < len(tokens) and tokens[i] in ("lowerbound", "upperbound"):
                info.score_bound = tokens[i]
                i += 1
        elif tok == "pv":
            info.pv = tokens[i + 1 :]
            break
        elif tok == "string":
            break
        else:
            i += 1
    return info


class UsiEngineClient:
    """Manages a single USI engine subprocess."""

    def __init__(
        self,
        engine_path: str | Path,
        options: Optional[Dict[str, str]] = None,
        cwd: Optional[str | Path] = None,
    ) -> None:
        self.engine_path = str(engine_path)
        self.options = dict(options or {})
        self.cwd = str(cwd) if cwd is not None else str(Path(self.engine_path).resolve().parent)
        self.engine_name: str = Path(self.engine_path).name
        self.proc: Optional[subprocess.Popen[str]] = None

    def start(self) -> None:
        self.proc = subprocess.Popen(
            [self.engine_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            cwd=self.cwd,
            text=True,
            bufsize=1,
        )
        self._send("usi")
        while True:
            line = self._readline()
            if line.startswith("id name "):
                self.engine_name = line[len("id name ") :].strip()
            elif line == "usiok":
                break

        for name, val in self.options.items():
            send_val = val
            if name in ("EvalFile", "BookFile") and val and val not in ("<empty>", "no_book"):
                p = Path(val)
                if not p.is_absolute() and p.exists():
                    send_val = str(p.resolve())
            self._send(f"setoption name {name} value {send_val}")

        self.isready()

    def isready(self) -> None:
        self._send("isready")
        while True:
            line = self._readline()
            if line == "readyok":
                break

    def new_game(self) -> None:
        self._send("usinewgame")
        self.isready()

    def set_position(self, sfen: Optional[str] = None, moves: Optional[List[str]] = None) -> None:
        cmd = f"position sfen {sfen}" if sfen else "position startpos"
        if moves:
            cmd += " moves " + " ".join(moves)
        self._send(cmd)

    def go(
        self,
        *,
        depth: Optional[int] = None,
        nodes: Optional[int] = None,
        movetime_ms: Optional[int] = None,
        byoyomi_ms: Optional[int] = None,
        btime_ms: Optional[int] = None,
        wtime_ms: Optional[int] = None,
        binc_ms: Optional[int] = None,
        winc_ms: Optional[int] = None,
    ) -> GoResult:
        parts = ["go"]
        if btime_ms is not None:
            parts += ["btime", str(btime_ms)]
        if wtime_ms is not None:
            parts += ["wtime", str(wtime_ms)]
        if binc_ms is not None:
            parts += ["binc", str(binc_ms)]
        if winc_ms is not None:
            parts += ["winc", str(winc_ms)]
        if byoyomi_ms is not None:
            parts += ["byoyomi", str(byoyomi_ms)]
        if movetime_ms is not None:
            parts += ["movetime", str(movetime_ms)]
        if depth is not None:
            parts += ["depth", str(depth)]
        if nodes is not None:
            parts += ["nodes", str(nodes)]

        self._send(" ".join(parts))

        last_info: Optional[UsiInfo] = None
        last_exact_info: Optional[UsiInfo] = None
        while True:
            line = self._readline()
            if line.startswith("info ") and not line.startswith("info string"):
                parsed = parse_info_line(line)
                if parsed.score_cp is not None or parsed.score_mate is not None:
                    last_info = parsed
                    if parsed.score_bound is None:
                        last_exact_info = parsed
                elif last_info is None:
                    last_info = parsed
            elif line.startswith("bestmove "):
                toks = line.split()
                bestmove = toks[1] if len(toks) >= 2 else "resign"
                ponder = toks[3] if len(toks) >= 4 and toks[2] == "ponder" else None
                return GoResult(bestmove=bestmove, ponder=ponder, last_info=last_exact_info or last_info)

    def close(self) -> None:
        if self.proc is not None:
            try:
                if self.proc.poll() is None:
                    self._send("quit")
                    self.proc.wait(timeout=2.0)
            except Exception:
                self.proc.kill()
            finally:
                self.proc = None

    def _send(self, cmd: str) -> None:
        assert self.proc is not None and self.proc.stdin is not None
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()

    def _readline(self) -> str:
        assert self.proc is not None and self.proc.stdout is not None
        line = self.proc.stdout.readline()
        if line == "":
            raise RuntimeError(f"Engine process terminated unexpectedly: {self.engine_path}")
        return line.strip()

    def __enter__(self) -> "UsiEngineClient":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
