"""Shogi rules arbiter backed by the C++ shogi_engine arbiter mode."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import List, Optional, Tuple


class ShogiArbiter:
    """Validates moves and tracks exact Shogi rules (checkmate, nifu, uchifuzume, sennichite)."""

    def __init__(self, engine_path: str | Path) -> None:
        self.engine_path = str(engine_path)
        self.proc: Optional[subprocess.Popen[str]] = None

    def start(self) -> None:
        self.proc = subprocess.Popen(
            [self.engine_path, "arbiter"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )

    def reset_startpos(self) -> str:
        resp = self._cmd("startpos")
        return resp.split()[1]

    def reset_sfen(self, sfen: str) -> str:
        resp = self._cmd(f"sfen {sfen}")
        parts = resp.split()
        if parts[0] != "OK":
            raise ValueError(f"Invalid SFEN: {sfen}")
        return parts[1]

    def play(self, usi_move: str) -> Tuple[bool, str]:
        """Play a USI move. Returns (is_legal, status)."""
        resp = self._cmd(f"play {usi_move}")
        parts = resp.split()
        if parts[0] == "OK":
            return True, parts[1]
        return False, parts[0]

    def legal_moves(self) -> List[str]:
        resp = self._cmd("legal")
        parts = resp.split()
        return parts[1:] if len(parts) > 1 else []

    def status(self) -> Tuple[str, str, bool]:
        """Returns (status, turn 'b'|'w', in_check)."""
        resp = self._cmd("status")
        parts = resp.split()
        return parts[1], parts[2], (parts[3] == "check")

    def sfen(self) -> str:
        resp = self._cmd("info")
        return resp[len("SFEN ") :]

    def pretty(self) -> str:
        self._send("pretty")
        lines: List[str] = []
        while True:
            line = self._readline()
            if line == "END":
                break
            lines.append(line)
        return "\n".join(lines)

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

    def _cmd(self, cmd: str) -> str:
        self._send(cmd)
        return self._readline()

    def _send(self, cmd: str) -> None:
        assert self.proc is not None and self.proc.stdin is not None
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()

    def _readline(self) -> str:
        assert self.proc is not None and self.proc.stdout is not None
        line = self.proc.stdout.readline()
        if line == "":
            raise RuntimeError("Arbiter process terminated unexpectedly")
        return line.rstrip("\r\n")

    def __enter__(self) -> "ShogiArbiter":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
