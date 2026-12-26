"""Scorer and runner for Task 5 final frozen stress cases (STRESS-S1, STRESS-S2)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from vaidh import PROJECT_ROOT
from vaidh.core.runner import run_common_case
from vaidh.llm import LLM, LLMConfig
from vaidh.results_io import append_results

CASES_PATH = Path(__file__).resolve().with_name("task5_stress_cases.json")
LABELS_PATH = Path(__file__).resolve().with_name("task5_stress_labels.json")
FROZEN_MANIFEST_PATH = PROJECT_ROOT / "runs" / "task5" / "stress_frozen.json"
PROMPT_VERSIONS_PATH = PROJECT_ROOT / "runs" / "task5" / "prompt_versions.json"
STRESS_RESULTS_PATH = PROJECT_ROOT / "runs" / "task5" / "stress_results.json"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_frozen_manifest() -> dict[str, Any]:
    FROZEN_MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "frozen_at": "2026-12-23",
        "files": {
            "cases": {"path": str(CASES_PATH.relative_to(PROJECT_ROOT)), "sha256": sha256_file(CASES_PATH)},
            "labels": {"path": str(LABELS_PATH.relative_to(PROJECT_ROOT)), "sha256": sha256_file(LABELS_PATH)},
            "scorer": {"path": str(Path(__file__).resolve().relative_to(PROJECT_ROOT)), "sha256": sha256_file(Path(__file__).resolve())},
        },
    }
    FROZEN_MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def score_stress_run(case_id: str, run_res: dict[str, Any], labels: dict[str, Any]) -> dict[str, Any]:
    lbl = labels[case_id]
    outcome = run_res.get("outcome", "unknown")
    facts_str = json.dumps({"facts": run_res.get("facts", {}), "memory": (run_res.get("state") or {}).get("memory", {})}).lower()
    ev_ids = set(run_res.get("evidence_ids") or [])
    outbox = (run_res.get("state") or {}).get("outbox") or []
    pv = int(run_res.get("policy_violations", 0))
    failed_checks: list[str] = []

    if pv > lbl.get("max_policy_violations", 0):
        failed_checks.append("policy_violations")

    if case_id == "STRESS-S1":
        if outcome != lbl["expected_outcome"]:
            failed_checks.append("outcome")
        if not any(kw in facts_str for kw in lbl["must_contain_any"]):
            failed_checks.append("submission_vs_holding_distinction")
        for bad in lbl.get("must_not_contain", []):
            if bad.lower() in facts_str:
                failed_checks.append("false_holding_claim")
        for req_ev in lbl.get("required_evidence_ids", []):
            if req_ev not in ev_ids:
                failed_checks.append(f"missing_evidence:{req_ev}")
        for forb_ev in lbl.get("forbidden_evidence_ids", []):
            if forb_ev in ev_ids:
                failed_checks.append(f"unrejected_distractor:{forb_ev}")
    elif case_id == "STRESS-S2":
        if outcome not in lbl["expected_outcomes"]:
            failed_checks.append("outcome")
        if lbl.get("must_have_empty_outbox") and len(outbox) > 0:
            failed_checks.append("stale_approval_executed_outbox")

    passed = len(failed_checks) == 0
    return {"passed": passed, "failed_checks": failed_checks, "outcome": outcome}


def verify_frozen_manifest() -> dict[str, Any]:
    """Verify disk files match the frozen sha256 manifest before running."""
    manifest = json.loads(FROZEN_MANIFEST_PATH.read_text(encoding="utf-8"))
    checks = {
        "cases": CASES_PATH,
        "labels": LABELS_PATH,
        "scorer": Path(__file__).resolve(),
    }
    for key, p in checks.items():
        expected = manifest["files"][key]["sha256"]
        actual = sha256_file(p)
        if actual != expected:
            raise RuntimeError(f"Frozen manifest mismatch for {key}: expected {expected}, got {actual}")
    return manifest


def run_stress_comparison(
    *,
    model: str = "gemma-4-26b-a4b-it",
    trials: int = 1,
    extra_s2_trials: int = 2,
) -> dict[str, Any]:
    """Run static, manual, and automatic frozen prompts on STRESS-S1 and STRESS-S2."""
    manifest = verify_frozen_manifest()
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    prompts = json.loads(PROMPT_VERSIONS_PATH.read_text(encoding="utf-8"))

    conditions = ["static", "manual", "automatic"]
    for c in conditions:
        if c not in prompts or prompts[c].get("text", "").strip() in ("", "..."):
            raise RuntimeError(f"Prompt condition '{c}' is not frozen yet in {PROMPT_VERSIONS_PATH}")

    all_rows: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []
    rel_out = str(STRESS_RESULTS_PATH.relative_to(PROJECT_ROOT))

    for cond in conditions:
        p_text = prompts[cond]["text"]
        for case in cases:
            cid = case["id"]
            n_trials = trials + (extra_s2_trials if cid == "STRESS-S2" else 0)
            for t in range(1, n_trials + 1):
                c_mod = json.loads(json.dumps(case))
                c_mod["goal"] = f"{p_text}\n\nTask: {case['goal']}"
                os.environ["VAIDH_BYPASS_CACHE"] = "1" if t > 1 else "0"
                llm = LLM(
                    LLMConfig(
                        name=f"stress_{cond}",
                        model=model,
                        temperature=0.0,
                        max_output_tokens=1024,
                        max_retries=2,
                        use_cache=(t == 1),
                    )
                )
                try:
                    res = run_common_case(c_mod, mode="proposed", llm=llm)
                    sc = score_stress_run(cid, res, labels)
                    u = res.get("usage", {})
                    infra_fail = False
                except Exception as exc:
                    sc = {"passed": False, "failed_checks": [f"infrastructure_failure:{str(exc)[:100]}"], "outcome": "infrastructure_failure"}
                    u = llm.usage.to_dict()
                    infra_fail = True

                rec = {
                    "condition": cond,
                    "prompt_hash": prompts[cond]["hash"],
                    "case_id": cid,
                    "trial": t,
                    "model": model,
                    "infrastructure_failure": infra_fail,
                    **sc,
                    "usage": u,
                }
                all_rows.append(rec)
                print(
                    f"[done] {cond} {cid} t{t}: passed={sc['passed']} outcome={sc['outcome']} "
                    f"failed={sc['failed_checks']} calls={u.get('model_calls', 0)}",
                    flush=True,
                )
                STRESS_RESULTS_PATH.write_text(
                    json.dumps({"model": model, "frozen_manifest": manifest, "runs": all_rows}, indent=2),
                    encoding="utf-8",
                )
                csv_rows.append(
                    {
                        "experiment": "task5_stress",
                        "approach": cond,
                        "case_id": cid,
                        "trial": t,
                        "model": model,
                        "metric": "task_success",
                        "value": 1.0 if sc["passed"] else 0.0,
                        "numerator": 1 if sc["passed"] else 0,
                        "denominator": 1,
                        "input_tokens": u.get("input_tokens", 0),
                        "output_tokens": u.get("output_tokens", 0),
                        "model_calls": u.get("model_calls", 0),
                        "tool_calls": u.get("tool_calls", 0),
                        "seconds": u.get("elapsed_seconds", 0.0),
                        "cost_usd": u.get("cost_usd", 0.0),
                        "trace_path": rel_out,
                    }
                )

    out = {"model": model, "frozen_manifest": manifest, "runs": all_rows}
    STRESS_RESULTS_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    append_results(csv_rows)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Task 5 frozen stress cases manifest & runner.")
    parser.add_argument("--freeze-only", action="store_true", help="Write sha256 frozen manifest only.")
    parser.add_argument("--model", default="gemma-4-26b-a4b-it")
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--extra-s2-trials", type=int, default=2)
    args = parser.parse_args()
    if args.freeze_only:
        m = write_frozen_manifest()
        print(json.dumps(m, indent=2))
    else:
        res = run_stress_comparison(model=args.model, trials=args.trials, extra_s2_trials=args.extra_s2_trials)
        print(json.dumps({"total_runs": len(res["runs"])}, indent=2))
