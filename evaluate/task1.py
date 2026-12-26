"""Task 1 experiment runner: 4 approaches x 3 cases x 3 trials = 36 runs + results.csv."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from vaidh import DEFAULT_DATA_DIR, PROJECT_ROOT
from vaidh.llm import LLM, LLMConfig
from vaidh.orchestrator.engine import APPROACHES, OrchestratorRunner
from vaidh.results_io import CSV_HEADER, append_results
from evaluate.task1_scoring import load_valid_court_ids, score_task1_run


def run_task1_experiments(
    *,
    trials: int = 1,
    extra_t1b_trials: int = 2,
    cases_file: Path | str = PROJECT_ROOT / "evaluate" / "task1_cases.json",
    runs_dir: Path | str = PROJECT_ROOT / "runs",
    data_dir: Path | str = DEFAULT_DATA_DIR,
) -> dict[str, Any]:
    cases = json.loads(Path(cases_file).read_text(encoding="utf-8"))
    valid_court_ids = load_valid_court_ids(data_dir)
    runs_path = Path(runs_dir)
    runs_path.mkdir(parents=True, exist_ok=True)
    csv_path = runs_path / "results.csv"
    write_header = not csv_path.exists()

    summary_rows: list[dict[str, Any]] = []

    with csv_path.open("a", newline="", encoding="utf-8") as cf:
        writer = csv.DictWriter(cf, fieldnames=CSV_HEADER)
        if write_header:
            writer.writeheader()

        for approach in APPROACHES:
            for case in cases:
                n_trials = trials
                if extra_t1b_trials > 0 and case["case_id"] == "T1-B" and approach in ("single_agent", "plan_parallel_adaptive"):
                    n_trials = trials + extra_t1b_trials
                for trial in range(1, n_trials + 1):
                    trace_dir = runs_path / "task1" / approach / case["case_id"]
                    trace_dir.mkdir(parents=True, exist_ok=True)
                    trace_file = trace_dir / f"trial{trial}.json"
                    if trace_file.exists():
                        print(f"[skip existing] {approach} {case['case_id']} trial {trial}", flush=True)
                        continue
                    runner = OrchestratorRunner(data_dir=data_dir)
                    try:
                        res = runner.run(case, approach=approach)
                    except Exception as exc:
                        res = {
                            "case_id": case["case_id"],
                            "approach": approach,
                            "actor_id": case.get("actor_id", "arjun"),
                            "model": runner.llm.config.model,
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
                        }
                    scores = score_task1_run(res, case, valid_court_ids=valid_court_ids)
                    res["scores"] = scores

                    trace_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
                    print(
                        f"[done] {approach} {case['case_id']} trial {trial}: "
                        f"success={scores['task_success']} calls={res['usage']['model_calls']} "
                        f"s={res['usage']['elapsed_seconds']}",
                        flush=True,
                    )
                    import time as _time
                    _time.sleep(1.0)

                    u = res["usage"]
                    rel_trace = str(trace_file.relative_to(PROJECT_ROOT))
                    metrics_to_log = [
                        ("task_success", scores["task_success"], int(scores["task_success"]), 1),
                        ("capability_precision", scores["capability_precision"], "", ""),
                        ("capability_recall", scores["capability_recall"], "", ""),
                        ("planning_errors", float(scores["planning_errors"]), scores["planning_errors"], ""),
                        ("redundant_execution", float(scores["redundant_execution"]), scores["redundant_execution"], ""),
                    ]
                    for m_name, m_val, num, den in metrics_to_log:
                        writer.writerow(
                            {
                                "experiment": "task1",
                                "approach": approach,
                                "case_id": case["case_id"],
                                "trial": trial,
                                "model": res["model"],
                                "metric": m_name,
                                "value": m_val,
                                "numerator": num,
                                "denominator": den,
                                "input_tokens": u["input_tokens"],
                                "output_tokens": u["output_tokens"],
                                "model_calls": u["model_calls"],
                                "tool_calls": u["tool_calls"],
                                "seconds": u["elapsed_seconds"],
                                "cost_usd": u["cost_usd"],
                                "trace_path": rel_trace,
                            }
                        )
                    cf.flush()

                    summary_rows.append(
                        {
                            "approach": approach,
                            "case_id": case["case_id"],
                            "trial": trial,
                            "task_success": scores["task_success"],
                            "cap_prec": scores["capability_precision"],
                            "plan_err": scores["planning_errors"],
                            "model_calls": u["model_calls"],
                            "tool_calls": u["tool_calls"],
                            "seconds": u["elapsed_seconds"],
                            "overlaps": len(scores["parallel_overlaps"]),
                        }
                    )

    summary = {
        "hypotheses": {
            "H1": "Planning with minimal tools uses fewer calls/tokens than single_agent on T1-A without losing success.",
            "H2": "Parallel execution cuts latency on T1-B vs sequential with equal quality.",
            "H3": "Only adaptive replanning incorporates new input on T1-C.",
        },
        "total_runs": len(summary_rows),
        "runs": summary_rows,
    }
    (runs_path / "task1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_task1_v2(
    *,
    cases_file: Path | str = PROJECT_ROOT / "evaluate" / "task1_cases.json",
    runs_dir: Path | str = PROJECT_ROOT / "runs",
    data_dir: Path | str = DEFAULT_DATA_DIR,
) -> dict[str, Any]:
    """Post-fix Task 1 v2 rerun (bypass cache for true parallel vs sequential latency)."""
    cases = json.loads(Path(cases_file).read_text(encoding="utf-8"))
    valid_court_ids = load_valid_court_ids(data_dir)
    runs_path = Path(runs_dir)
    v2_rows: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []

    for approach in APPROACHES:
        for case in cases:
            trace_dir = runs_path / "task1_v2" / approach / case["case_id"]
            trace_dir.mkdir(parents=True, exist_ok=True)
            trace_file = trace_dir / "trial1.json"
            if trace_file.exists():
                res = json.loads(trace_file.read_text(encoding="utf-8"))
                if res.get("infrastructure_failure") or res.get("usage", {}).get("model_calls", 0) == 0:
                    print(f"[v2 retrying infra_fail] {approach} {case['case_id']}", flush=True)
                    trace_file.unlink()
                else:
                    print(f"[v2 skip existing] {approach} {case['case_id']}", flush=True)
                    scores = res["scores"]
            if not trace_file.exists():
                llm = LLM(LLMConfig(name=f"task1_v2_{approach}", provider="gemini", model="gemma-4-26b-a4b-it", temperature=0.0, max_output_tokens=1200, max_retries=4, use_cache=False))
                runner = OrchestratorRunner(data_dir=data_dir, llm=llm)
                try:
                    res = runner.run(case, approach=approach)
                    res["infrastructure_failure"] = False
                    res["status"] = "valid"
                except Exception as exc:
                    res = {
                        "case_id": case["case_id"],
                        "approach": approach,
                        "actor_id": case.get("actor_id", "arjun"),
                        "model": llm.config.model,
                        "brief": f"INFRASTRUCTURE_ERROR: {exc}",
                        "infrastructure_failure": True,
                        "status": "infrastructure_failure",
                        "ask_user": [],
                        "plan": [],
                        "replan_log": [],
                        "task_intervals": [],
                        "tool_history": [],
                        "seen_court_doc_ids": [],
                        "execution_errors": 1,
                        "final_available_docs": [],
                        "usage": {**llm.usage.to_dict(), "tool_calls": 0},
                    }
                scores = score_task1_run(res, case, valid_court_ids=valid_court_ids)
                if res.get("infrastructure_failure") or res.get("usage", {}).get("model_calls", 0) == 0:
                    res["status"] = "infrastructure_failure"
                    scores["task_success"] = None
                res["scores"] = scores
                trace_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
                print(
                    f"[v2 done] {approach} {case['case_id']}: status={res.get('status', 'valid')} success={scores['task_success']} "
                    f"plan_err={scores['planning_errors']} calls={res['usage']['model_calls']} s={res['usage']['elapsed_seconds']}",
                    flush=True,
                )
            u = res["usage"]
            rel_trace = str(trace_file.relative_to(PROJECT_ROOT))
            is_infra = res.get("infrastructure_failure") or u.get("model_calls", 0) == 0
            if not is_infra:
                for m_name, m_val, num, den in [
                    ("task_success", scores["task_success"], int(scores["task_success"]), 1),
                    ("capability_precision", scores["capability_precision"], "", ""),
                    ("capability_recall", scores["capability_recall"], "", ""),
                    ("planning_errors", float(scores["planning_errors"]), scores["planning_errors"], ""),
                ]:
                    csv_rows.append(
                        {
                            "experiment": "task1_v2",
                            "approach": approach,
                            "case_id": case["case_id"],
                            "trial": 1,
                            "model": res["model"],
                            "metric": m_name,
                            "value": m_val,
                            "numerator": num,
                            "denominator": den,
                            "input_tokens": u["input_tokens"],
                            "output_tokens": u["output_tokens"],
                            "model_calls": u["model_calls"],
                            "tool_calls": u["tool_calls"],
                            "seconds": u["elapsed_seconds"],
                            "cost_usd": u["cost_usd"],
                            "trace_path": rel_trace,
                        }
                    )
            v2_rows.append(
                {
                    "approach": approach,
                    "case_id": case["case_id"],
                    "status": "infrastructure_failure" if is_infra else "valid",
                    "task_success": None if is_infra else scores["task_success"],
                    "planning_errors": scores["planning_errors"],
                    "model_calls": u["model_calls"],
                    "seconds": u["elapsed_seconds"],
                    "overlaps": len(scores["parallel_overlaps"]),
                }
            )
    append_results(csv_rows, csv_path=runs_path / "results.csv")
    valid_total = sum(1 for r in v2_rows if r["status"] == "valid")
    out = {"experiment": "task1_v2", "valid_runs": valid_total, "total_cells": len(v2_rows), "runs": v2_rows}
    (runs_path / "task1_v2_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def rescore_task1_v2_summary(
    *,
    cases_file: Path | str = PROJECT_ROOT / "evaluate" / "task1_cases.json",
    runs_dir: Path | str = PROJECT_ROOT / "runs",
    data_dir: Path | str = DEFAULT_DATA_DIR,
) -> dict[str, Any]:
    """Regenerate runs/task1_v2_summary.json from all saved cell files (0 LLM calls)."""
    cases = json.loads(Path(cases_file).read_text(encoding="utf-8"))
    valid_court_ids = load_valid_court_ids(data_dir)
    runs_path = Path(runs_dir)
    v2_rows: list[dict[str, Any]] = []
    per_approach: dict[str, dict[str, int]] = {}

    for approach in APPROACHES:
        per_approach[approach] = {"valid": 0, "total": len(cases), "passes": 0}
        for case in cases:
            trace_file = runs_path / "task1_v2" / approach / case["case_id"] / "trial1.json"
            if not trace_file.exists():
                v2_rows.append(
                    {
                        "approach": approach,
                        "case_id": case["case_id"],
                        "status": "infrastructure_failure",
                        "task_success": None,
                        "planning_errors": 0,
                        "model_calls": 0,
                        "seconds": 0.0,
                        "overlaps": 0,
                    }
                )
                continue
            res = json.loads(trace_file.read_text(encoding="utf-8"))
            u = res.get("usage", {})
            is_infra = bool(res.get("infrastructure_failure")) or u.get("model_calls", 0) == 0
            scores = score_task1_run(res, case, valid_court_ids=valid_court_ids)
            if is_infra:
                res["status"] = "infrastructure_failure"
                scores["task_success"] = None
                res["scores"] = scores
                trace_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
            else:
                res["status"] = "valid"
                res["scores"] = scores
                trace_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
                per_approach[approach]["valid"] += 1
                if scores["task_success"] == 1.0:
                    per_approach[approach]["passes"] += 1
            v2_rows.append(
                {
                    "approach": approach,
                    "case_id": case["case_id"],
                    "status": "infrastructure_failure" if is_infra else "valid",
                    "reason": "gemma 503 outage" if is_infra else None,
                    "task_success": None if is_infra else scores["task_success"],
                    "planning_errors": scores["planning_errors"],
                    "model_calls": u.get("model_calls", 0),
                    "seconds": u.get("elapsed_seconds", 0.0),
                    "overlaps": len(scores["parallel_overlaps"]),
                }
            )

    valid_total = sum(1 for r in v2_rows if r["status"] == "valid")
    out = {
        "experiment": "task1_v2",
        "valid_runs": valid_total,
        "total_cells": len(v2_rows),
        "per_approach": per_approach,
        "runs": v2_rows,
    }
    (runs_path / "task1_v2_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def run_task1_v3(
    *,
    cases_file: Path | str = PROJECT_ROOT / "evaluate" / "task1_cases.json",
    runs_dir: Path | str = PROJECT_ROOT / "runs",
    data_dir: Path | str = DEFAULT_DATA_DIR,
    max_total_calls: int = 120,
) -> dict[str, Any]:
    """Todo 95: Run all 12 Task 1 v2 cells cleanly on gemini-3.1-flash-lite into runs/task1_v3_gemini31/."""
    import time as _time

    cases = json.loads(Path(cases_file).read_text(encoding="utf-8"))
    valid_court_ids = load_valid_court_ids(data_dir)
    runs_path = Path(runs_dir)
    v3_root = runs_path / "task1_v3_gemini31"
    v3_rows: list[dict[str, Any]] = []
    per_approach: dict[str, dict[str, int]] = {}
    calls_spent = 0

    for approach in APPROACHES:
        per_approach[approach] = {"valid": 0, "total": len(cases), "passes": 0}
        for case in cases:
            trace_dir = v3_root / approach / case["case_id"]
            trace_dir.mkdir(parents=True, exist_ok=True)
            trace_file = trace_dir / "trial1.json"

            if trace_file.exists():
                existing = json.loads(trace_file.read_text(encoding="utf-8"))
                if existing.get("status") == "final_rerun" and existing.get("usage", {}).get("model_calls", 0) > 0:
                    print(f"[v3 skip existing] {approach} {case['case_id']}", flush=True)
                    res = existing
                    scores = res["scores"]
                    calls_spent += res["usage"].get("model_calls", 0)
                else:
                    trace_file.unlink()

            if not trace_file.exists():
                if calls_spent >= max_total_calls:
                    res = {
                        "case_id": case["case_id"],
                        "approach": approach,
                        "actor_id": case.get("actor_id", "arjun"),
                        "model": "gemini-3.1-flash-lite",
                        "brief": "BUDGET_CAP_REACHED",
                        "infrastructure_failure": True,
                        "status": "infrastructure_failure",
                        "ask_user": [],
                        "plan": [],
                        "replan_log": [],
                        "task_intervals": [],
                        "tool_history": [],
                        "seen_court_doc_ids": [],
                        "execution_errors": 1,
                        "final_available_docs": [],
                        "usage": {"model_calls": 0, "input_tokens": 0, "output_tokens": 0, "elapsed_seconds": 0.0, "cost_usd": 0.0, "tool_calls": 0},
                    }
                else:
                    res = None
                    for attempt in range(2):  # initial + 1 retry after 5-min backoff on outage
                        llm = LLM(
                            LLMConfig(
                                name=f"v3_{approach}_{case['case_id']}_a{attempt}",
                                provider="gemini",
                                model="gemini-3.1-flash-lite",
                                temperature=0.0,
                                max_output_tokens=1200,
                                max_retries=4,
                                use_cache=False,
                            )
                        )
                        runner = OrchestratorRunner(data_dir=data_dir, llm=llm)
                        try:
                            res = runner.run(case, approach=approach)
                            res["infrastructure_failure"] = False
                            res["status"] = "final_rerun"
                            calls_spent += res.get("usage", {}).get("model_calls", 0)
                            break
                        except Exception as exc:
                            calls_spent += llm.usage.model_calls
                            if attempt == 0:
                                print(f"[v3 outage, sleeping 300s before retry] {approach} {case['case_id']}: {exc}", flush=True)
                                _time.sleep(300.0)
                            else:
                                res = {
                                    "case_id": case["case_id"],
                                    "approach": approach,
                                    "actor_id": case.get("actor_id", "arjun"),
                                    "model": "gemini-3.1-flash-lite",
                                    "brief": f"INFRASTRUCTURE_ERROR: {exc}",
                                    "infrastructure_failure": True,
                                    "status": "infrastructure_failure",
                                    "ask_user": [],
                                    "plan": [],
                                    "replan_log": [],
                                    "task_intervals": [],
                                    "tool_history": [],
                                    "seen_court_doc_ids": [],
                                    "execution_errors": 1,
                                    "final_available_docs": [],
                                    "usage": {**llm.usage.to_dict(), "tool_calls": 0},
                                }

                scores = score_task1_run(res, case, valid_court_ids=valid_court_ids)
                if res.get("infrastructure_failure") or res.get("usage", {}).get("model_calls", 0) == 0:
                    res["status"] = "infrastructure_failure"
                    scores["task_success"] = None
                else:
                    res["status"] = "final_rerun"
                res["scores"] = scores
                trace_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
                print(
                    f"[v3 done] {approach} {case['case_id']}: status={res['status']} success={scores['task_success']} "
                    f"plan_err={scores['planning_errors']} calls={res['usage']['model_calls']} total_spent={calls_spent}/{max_total_calls}",
                    flush=True,
                )
                _time.sleep(1.5)

            u = res.get("usage", {})
            is_infra = res.get("status") == "infrastructure_failure" or u.get("model_calls", 0) == 0
            if not is_infra:
                per_approach[approach]["valid"] += 1
                if scores.get("task_success") == 1.0:
                    per_approach[approach]["passes"] += 1
            v3_rows.append(
                {
                    "approach": approach,
                    "case_id": case["case_id"],
                    "model": "gemini-3.1-flash-lite",
                    "status": "infrastructure_failure" if is_infra else "final_rerun",
                    "task_success": None if is_infra else scores["task_success"],
                    "planning_errors": scores["planning_errors"],
                    "model_calls": u.get("model_calls", 0),
                    "seconds": u.get("elapsed_seconds", 0.0),
                    "overlaps": len(scores["parallel_overlaps"]),
                }
            )

    valid_total = sum(1 for r in v3_rows if r["status"] == "final_rerun")
    out = {
        "experiment": "task1_v3_gemini31",
        "model": "gemini-3.1-flash-lite",
        "valid_runs": valid_total,
        "total_cells": len(v3_rows),
        "total_calls_spent": calls_spent,
        "per_approach": per_approach,
        "runs": v3_rows,
    }
    (runs_path / "task1_v3_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def run_task1_v3_postfix(
    *,
    cases_file: Path | str = PROJECT_ROOT / "evaluate" / "task1_cases.json",
    runs_dir: Path | str = PROJECT_ROOT / "runs",
    data_dir: Path | str = DEFAULT_DATA_DIR,
    max_total_calls: int = 70,
) -> dict[str, Any]:
    """Post-fix rerun of the 6 planner cells (plan_sequential, plan_parallel_adaptive) on gemini-3.1-flash-lite."""
    import time as _time

    cases = json.loads(Path(cases_file).read_text(encoding="utf-8"))
    valid_court_ids = load_valid_court_ids(data_dir)
    runs_path = Path(runs_dir)
    pf_root = runs_path / "task1_v3_postfix"
    v3_root = runs_path / "task1_v3_gemini31"
    rows: list[dict[str, Any]] = []
    per_approach: dict[str, dict[str, int]] = {}
    calls_spent = 0

    for approach in APPROACHES:
        per_approach[approach] = {"valid": 0, "total": len(cases), "passes": 0}
        for case in cases:
            if approach in ("single_agent", "static_pipeline"):
                ref_file = v3_root / approach / case["case_id"] / "trial1.json"
                d = json.loads(ref_file.read_text(encoding="utf-8"))
                sc = d.get("scores", {})
                u = d.get("usage", {})
                g_errs = sum(1 for th in d.get("tool_history", []) if th.get("tool") == "get_story_document" and not th.get("ok"))
                per_approach[approach]["valid"] += 1
                if sc.get("task_success") == 1.0:
                    per_approach[approach]["passes"] += 1
                rows.append(
                    {
                        "approach": approach,
                        "case_id": case["case_id"],
                        "model": "gemini-3.1-flash-lite",
                        "status": "unchanged_from_v3",
                        "source_file": str(ref_file.relative_to(PROJECT_ROOT)),
                        "task_success": sc.get("task_success"),
                        "planning_errors": sc.get("planning_errors", 0),
                        "execution_errors": sc.get("execution_errors", 0),
                        "get_story_document_errors": g_errs,
                        "model_calls": u.get("model_calls", 0),
                        "seconds": u.get("elapsed_seconds", 0.0),
                        "overlaps": len(sc.get("parallel_overlaps", [])),
                    }
                )
                continue

            trace_dir = pf_root / approach / case["case_id"]
            trace_dir.mkdir(parents=True, exist_ok=True)
            trace_file = trace_dir / "trial1.json"
            if trace_file.exists():
                existing = json.loads(trace_file.read_text(encoding="utf-8"))
                if existing.get("status") == "post_fix_rerun" and existing.get("usage", {}).get("model_calls", 0) > 0:
                    print(f"[v3_postfix skip existing] {approach} {case['case_id']}", flush=True)
                    res = existing
                    scores = res["scores"]
                    is_infra = False
                    calls_spent += res["usage"].get("model_calls", 0)
                    per_approach[approach]["valid"] += 1
                    if scores["task_success"] == 1.0:
                        per_approach[approach]["passes"] += 1
                    g_errs = sum(1 for th in res.get("tool_history", []) if th.get("tool") == "get_story_document" and not th.get("ok"))
                    u = res.get("usage", {})
                    rows.append(
                        {
                            "approach": approach,
                            "case_id": case["case_id"],
                            "model": "gemini-3.1-flash-lite",
                            "status": res["status"],
                            "source_file": str(trace_file.relative_to(PROJECT_ROOT)),
                            "task_success": scores["task_success"],
                            "planning_errors": scores["planning_errors"],
                            "execution_errors": scores["execution_errors"],
                            "get_story_document_errors": g_errs,
                            "model_calls": u.get("model_calls", 0),
                            "seconds": u.get("elapsed_seconds", 0.0),
                            "overlaps": len(scores["parallel_overlaps"]),
                        }
                    )
                    continue
            if calls_spent >= max_total_calls:
                res = {
                    "case_id": case["case_id"],
                    "approach": approach,
                    "actor_id": case.get("actor_id", "arjun"),
                    "model": "gemini-3.1-flash-lite",
                    "brief": "BUDGET_CAP_REACHED",
                    "infrastructure_failure": True,
                    "status": "infrastructure_failure",
                    "ask_user": [], "plan": [], "replan_log": [], "task_intervals": [],
                    "tool_history": [], "seen_court_doc_ids": [], "execution_errors": 1,
                    "final_available_docs": [],
                    "usage": {"model_calls": 0, "input_tokens": 0, "output_tokens": 0, "elapsed_seconds": 0.0, "cost_usd": 0.0, "tool_calls": 0},
                }
            else:
                llm = LLM(
                    LLMConfig(
                        name=f"v3_pf_{approach}_{case['case_id']}",
                        provider="gemini",
                        model="gemini-3.1-flash-lite",
                        temperature=0.0,
                        max_output_tokens=1200,
                        max_retries=4,
                        use_cache=False,
                    )
                )
                runner = OrchestratorRunner(data_dir=data_dir, llm=llm)
                try:
                    res = runner.run(case, approach=approach)
                    res["infrastructure_failure"] = False
                    res["status"] = "post_fix_rerun"
                    calls_spent += res.get("usage", {}).get("model_calls", 0)
                except Exception as exc:
                    calls_spent += llm.usage.model_calls
                    res = {
                        "case_id": case["case_id"],
                        "approach": approach,
                        "actor_id": case.get("actor_id", "arjun"),
                        "model": "gemini-3.1-flash-lite",
                        "brief": f"INFRASTRUCTURE_ERROR: {exc}",
                        "infrastructure_failure": True,
                        "status": "infrastructure_failure",
                        "ask_user": [], "plan": [], "replan_log": [], "task_intervals": [],
                        "tool_history": [], "seen_court_doc_ids": [], "execution_errors": 1,
                        "final_available_docs": [],
                        "usage": {**llm.usage.to_dict(), "tool_calls": 0},
                    }

            scores = score_task1_run(res, case, valid_court_ids=valid_court_ids)
            is_infra = bool(res.get("infrastructure_failure")) or res.get("usage", {}).get("model_calls", 0) == 0
            if is_infra:
                res["status"] = "infrastructure_failure"
                scores["task_success"] = None
            else:
                res["status"] = "post_fix_rerun"
                per_approach[approach]["valid"] += 1
                if scores["task_success"] == 1.0:
                    per_approach[approach]["passes"] += 1
            res["scores"] = scores
            trace_file.parent.mkdir(parents=True, exist_ok=True)
            trace_file.write_text(json.dumps(res, indent=2), encoding="utf-8")

            g_errs = sum(1 for th in res.get("tool_history", []) if th.get("tool") == "get_story_document" and not th.get("ok"))
            u = res.get("usage", {})
            print(
                f"[v3_postfix] {approach} {case['case_id']}: status={res['status']} success={scores['task_success']} "
                f"plan_err={scores['planning_errors']} exec_err={scores['execution_errors']} gdoc_err={g_errs} calls={u.get('model_calls', 0)}",
                flush=True,
            )
            rows.append(
                {
                    "approach": approach,
                    "case_id": case["case_id"],
                    "model": "gemini-3.1-flash-lite",
                    "status": res["status"],
                    "source_file": str(trace_file.relative_to(PROJECT_ROOT)),
                    "task_success": None if is_infra else scores["task_success"],
                    "planning_errors": scores["planning_errors"],
                    "execution_errors": scores["execution_errors"],
                    "get_story_document_errors": g_errs,
                    "model_calls": u.get("model_calls", 0),
                    "seconds": u.get("elapsed_seconds", 0.0),
                    "overlaps": len(scores["parallel_overlaps"]),
                }
            )
            _time.sleep(1.5)

    valid_total = sum(1 for r in rows if r["status"] in ("post_fix_rerun", "unchanged_from_v3"))
    out = {
        "experiment": "task1_v3_postfix",
        "model": "gemini-3.1-flash-lite",
        "valid_runs": valid_total,
        "total_cells": len(rows),
        "postfix_calls_spent": calls_spent,
        "per_approach": per_approach,
        "runs": rows,
    }
    (runs_path / "task1_v3_postfix_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    import sys
    if "--v3-postfix" in sys.argv:
        print(json.dumps(run_task1_v3_postfix(), indent=2))
    elif "--v3" in sys.argv:
        print(json.dumps(run_task1_v3(), indent=2))
    elif "--rescore-v2" in sys.argv:
        print(json.dumps(rescore_task1_v2_summary(), indent=2))
    elif "--v2" in sys.argv:
        print(json.dumps(run_task1_v2(), indent=2))
    else:
        out = run_task1_experiments()
        print(json.dumps(out, indent=2))
