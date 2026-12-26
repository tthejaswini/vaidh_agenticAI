"""Post-fix rerun of the 6 Task 1 planner cells (plan_sequential, plan_parallel_adaptive x T1-A/B/C) into runs/task1_v3_postfix/."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from vaidh import DEFAULT_DATA_DIR, PROJECT_ROOT
from vaidh.llm import LLM, LLMConfig
from vaidh.orchestrator.engine import OrchestratorRunner
from evaluate.task1_scoring import load_valid_court_ids, score_task1_run

PLANNER_APPROACHES = ("plan_sequential", "plan_parallel_adaptive")


def run_planner_postfix(model: str = "gemini-3.1-flash-lite") -> dict[str, Any]:
    cases = json.loads((PROJECT_ROOT / "evaluate" / "task1_cases.json").read_text(encoding="utf-8"))
    valid_court_ids = load_valid_court_ids(DEFAULT_DATA_DIR)
    out_base = PROJECT_ROOT / "runs" / "task1_v3_postfix"

    results: list[dict[str, Any]] = []
    for approach in PLANNER_APPROACHES:
        for case in cases:
            cid = case["case_id"]
            trace_dir = out_base / approach / cid
            trace_dir.mkdir(parents=True, exist_ok=True)
            trace_file = trace_dir / "trial1.json"

            llm = LLM(
                LLMConfig(
                    name=f"task1_postfix_{approach}",
                    provider="gemini",
                    model=model,
                    temperature=0.0,
                    max_output_tokens=1200,
                    max_retries=2,
                    use_cache=False,
                )
            )
            runner = OrchestratorRunner(data_dir=DEFAULT_DATA_DIR, llm=llm)
            try:
                res = runner.run(case, approach=approach)
                scores = score_task1_run(res, case, valid_court_ids=valid_court_ids)
                res["scores"] = scores
                res["infrastructure_failure"] = False
            except Exception as exc:
                res = {
                    "case_id": cid,
                    "approach": approach,
                    "actor_id": case.get("actor_id", "arjun"),
                    "model": model,
                    "infrastructure_failure": True,
                    "brief": f"ERROR: {exc}",
                    "ask_user": [],
                    "plan": [],
                    "replan_log": [],
                    "task_intervals": [],
                    "tool_history": [],
                    "seen_court_doc_ids": [],
                    "execution_errors": 1,
                    "final_available_docs": [],
                    "usage": {**runner.llm.usage.to_dict(), "tool_calls": 0},
                    "scores": {"task_success": None},
                }

            res["status"] = "post_fix_rerun"
            trace_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
            sc = res["scores"]
            print(
                f"[post_fix] {approach} {cid}: success={sc.get('task_success')} "
                f"infra={res.get('infrastructure_failure')} calls={res['usage'].get('model_calls', 0)}",
                flush=True,
            )
            results.append(
                {
                    "approach": approach,
                    "case_id": cid,
                    "task_success": sc.get("task_success"),
                    "infrastructure_failure": res.get("infrastructure_failure"),
                    "model_calls": res["usage"].get("model_calls", 0),
                }
            )
            time.sleep(1.0)
    return {"total_cells": len(results), "cells": results}


if __name__ == "__main__":
    print(json.dumps(run_planner_postfix(), indent=2))
