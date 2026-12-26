"""CLI entrypoint: python -m vaidh.orchestrator.run --case T1-B --approach plan_parallel_adaptive"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from vaidh import PROJECT_ROOT
from vaidh.orchestrator.engine import APPROACHES, OrchestratorRunner


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a single Task 1 orchestration case.")
    parser.add_argument("--case", required=True, choices=["T1-A", "T1-B", "T1-C"])
    parser.add_argument("--approach", required=True, choices=list(APPROACHES))
    parser.add_argument("--cases-file", default=str(PROJECT_ROOT / "evaluate" / "task1_cases.json"))
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    cases = json.loads(Path(args.cases_file).read_text(encoding="utf-8"))
    case = next(c for c in cases if c["case_id"] == args.case)

    runner = OrchestratorRunner()
    result = runner.run(case, approach=args.approach)

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(result, indent=2), encoding="utf-8")
    else:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
