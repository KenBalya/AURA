from __future__ import annotations

import re

def seconds_to_timestamp(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    total_ms = int(round(seconds * 1000))

    h = total_ms // 3_600_000
    rem = total_ms % 3_600_000
    m = rem // 60_000
    rem %= 60_000
    s = rem // 1000
    ms = rem % 1000

    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"

def timestamp_to_seconds(ts: str) -> float:
    ts = str(ts).strip()

    if not re.match(r"^\d{2}:\d{2}:\d{2}\.\d{3}$", ts):
        raise ValueError(f"Invalid timestamp format: {ts}")

    h, m, rest = ts.split(":")
    s, ms = rest.split(".")
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0
