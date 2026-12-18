"""Polite fetcher for public Floodgate (wdoor) CSA game records."""

from __future__ import annotations

import datetime as dt
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_CSA_LINK_RE = re.compile(r'href="([^"]+\.csa)"')
BASE_URL = "http://wdoor.c.u-tokyo.ac.jp/shogi/x"


def _http_get_text(url: str, timeout: float = 15.0) -> Optional[str]:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "shogi_ai-research-bot/0.4 (+https://github.com/Ginkan2/shogi_ai)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            return raw.decode("utf-8", errors="replace")
    except (urllib.error.URLError, TimeoutError, OSError):
        return None


def _http_get_bytes(url: str, timeout: float = 15.0) -> Optional[bytes]:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "shogi_ai-research-bot/0.4 (+https://github.com/Ginkan2/shogi_ai)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except (urllib.error.URLError, TimeoutError, OSError):
        return None


def fetch_floodgate_csa(
    out_dir: Path,
    *,
    target_games: int = 300,
    start_date: Optional[str] = None,
    max_days: int = 30,
    min_bytes: int = 1800,
    delay_sec: float = 0.05,
) -> Dict[str, int]:
    """Download standard Floodgate CSA games from wdoor date directories.

    Filters for standard timed Floodgate games (e.g. floodgate-300-10F, floodgate-600-0)
    and skips short/corrupt games under min_bytes.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    if start_date:
        cur = dt.date.fromisoformat(start_date)
    else:
        # Default to recent stable archive dates (today - 2 days, fallback if clock differs)
        cur = dt.date.today() - dt.timedelta(days=2)

    existing = {p.name for p in out_dir.glob("*.csa")}
    downloaded = 0
    skipped = 0
    days_checked = 0

    for offset in range(max_days):
        if len(existing) >= target_games:
            break
        d = cur - dt.timedelta(days=offset)
        dir_url = f"{BASE_URL}/{d.year:04d}/{d.month:02d}/{d.day:02d}/"
        html = _http_get_text(dir_url)
        days_checked += 1
        if not html:
            continue

        links = _CSA_LINK_RE.findall(html)
        # Prefer standard floodgate games (300-10F / 600-0 / 900-0)
        std_links = [
            href for href in links if "floodgate-300-10" in href or "floodgate-600-0" in href
        ]
        if not std_links:
            std_links = [href for href in links if "floodgate" in href]

        for href in std_links:
            if len(existing) >= target_games:
                break
            fname = Path(href).name
            if fname in existing:
                continue
            file_url = href if href.startswith("http") else (dir_url + fname)
            data = _http_get_bytes(file_url)
            if delay_sec > 0:
                time.sleep(delay_sec)
            if not data or len(data) < min_bytes:
                skipped += 1
                continue
            (out_dir / fname).write_bytes(data)
            existing.add(fname)
            downloaded += 1

    return {
        "days_checked": days_checked,
        "downloaded": downloaded,
        "skipped": skipped,
        "total_in_dir": len(existing),
    }
