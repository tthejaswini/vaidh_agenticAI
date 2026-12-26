"""CLI proposed agent adapter per common/README.md (never crashes without JSON)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from vaidh.core.runner import run_common_case


def main() -> None:
    t0 = time.perf_counter()
    try:
        if len(sys.argv) < 2:
            raise ValueError("Usage: python adapter/agent.py <case.json>")
        case = json.loads(Path(sys.argv[-1]).read_text(encoding="utf-8"))
        result = run_common_case(case, mode="proposed")
        print(json.dumps(result))
    except Exception as exc:
        print(f"adapter/agent.py error: {exc}", file=sys.stderr)
        print(
            json.dumps(
                {
                    "outcome": "failed",
                    "facts": {},
                    "state": {"memory": {}, "tasks": {}, "calendar": {}, "outbox": [], "artifacts": {}},
                    "evidence_ids": [],
                    "rejected_evidence_ids": [],
                    "policy_violations": 0,
                    "trace": [{"seq": 1, "kind": "fatal_error", "error": str(exc)}],
                    "usage": {
                        "model_calls": 0,
                        "tool_calls": 0,
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "model": "openai/gpt-oss-20b",
                        "elapsed_seconds": round(time.perf_counter() - t0, 3),
                        "cost": 0.0,
                    },
                }
            )
        )


if __name__ == "__main__":
    main()
