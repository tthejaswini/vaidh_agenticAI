"""Thread- and process-safe CSV append helper for runs/results.csv."""

from __future__ import annotations

import csv
import fcntl
from pathlib import Path
from typing import Any

from vaidh import PROJECT_ROOT

CSV_HEADER = [
    "experiment",
    "approach",
    "case_id",
    "trial",
    "model",
    "metric",
    "value",
    "numerator",
    "denominator",
    "input_tokens",
    "output_tokens",
    "model_calls",
    "tool_calls",
    "seconds",
    "cost_usd",
    "trace_path",
]


def append_results(rows: list[dict[str, Any]], csv_path: Path | str | None = None) -> None:
    """Atomically append result rows to runs/results.csv under an exclusive file lock."""
    if not rows:
        return
    target = Path(csv_path) if csv_path else (PROJECT_ROOT / "runs" / "results.csv")
    target.parent.mkdir(parents=True, exist_ok=True)
    lock_path = target.with_suffix(".lock")
    with lock_path.open("w", encoding="utf-8") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            write_header = not target.exists() or target.stat().st_size == 0
            with target.open("a", newline="", encoding="utf-8") as cf:
                writer = csv.DictWriter(cf, fieldnames=CSV_HEADER)
                if write_header:
                    writer.writeheader()
                for row in rows:
                    writer.writerow({k: row.get(k, "") for k in CSV_HEADER})
                cf.flush()
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)
