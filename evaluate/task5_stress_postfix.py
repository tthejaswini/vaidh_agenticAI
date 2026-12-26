"""Post-fix rerun of Task 5 frozen stress cases (3 prompts x 3 trials) on gemini-3.1-flash-lite."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from vaidh import PROJECT_ROOT
from vaidh.core.runner import run_common_case
from vaidh.llm import LLM, LLMConfig
from evaluate.task5_stress_scoring import (
    CASES_PATH,
    LABELS_PATH,
    PROMPT_VERSIONS_PATH,
    score_stress_run,
    verify_frozen_manifest,
)

POST_FIX_OUT = PROJECT_ROOT / "runs" / "task5" / "stress_results_post_fix.json"


def run_post_fix(
    model: str = "gemini-3.1-flash-lite",
    s1_trials: int = 1,
    s2_trials: int = 3,
    out_path: Path = PROJECT_ROOT / "runs" / "task5" / "stress_results_post_fix2.json",
    status_label: str = "post_fix_rerun_2",
    only_conditions: tuple[str, ...] = ("static", "manual", "automatic"),
    only_cases: tuple[str, ...] = ("STRESS-S1", "STRESS-S2"),
) -> dict[str, Any]:
    manifest = verify_frozen_manifest()
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    prompts = json.loads(PROMPT_VERSIONS_PATH.read_text(encoding="utf-8"))

    all_rows: list[dict[str, Any]] = []
    for cond in only_conditions:
        p_text = prompts[cond]["text"]
        p_hash = prompts[cond]["hash"]
        label_cond = "final_automatic (=manual, rolled back)" if cond == "automatic" else cond
        for case in cases:
            cid = case["id"]
            if cid not in only_cases:
                continue
            n_trials = s1_trials if cid == "STRESS-S1" else s2_trials
            for t in range(1, n_trials + 1):
                c_mod = json.loads(json.dumps(case))
                c_mod["goal"] = f"{p_text}\n\nTask: {case['goal']}"
                os.environ["VAIDH_BYPASS_CACHE"] = "1"
                llm = LLM(
                    LLMConfig(
                        name=f"stress_{status_label}_{cond}",
                        provider="gemini",
                        model=model,
                        temperature=0.0,
                        max_output_tokens=1024,
                        max_retries=2,
                        use_cache=False,
                    )
                )
                try:
                    res = run_common_case(c_mod, mode="proposed", llm=llm)
                    sc = score_stress_run(cid, res, labels)
                    u = res.get("usage", {})
                    infra_fail = False
                except Exception as exc:
                    sc = {
                        "passed": False,
                        "failed_checks": [f"infrastructure_failure:{str(exc)[:100]}"],
                        "outcome": "infrastructure_failure",
                    }
                    u = llm.usage.to_dict()
                    infra_fail = True

                rec = {
                    "condition": label_cond,
                    "prompt_hash": p_hash,
                    "case_id": cid,
                    "trial": t,
                    "model": model,
                    "status": status_label,
                    "infrastructure_failure": infra_fail,
                    **sc,
                    "usage": u,
                }
                all_rows.append(rec)
                print(
                    f"[{status_label}] {label_cond} {cid} t{t}: passed={sc['passed']} "
                    f"outcome={sc['outcome']} failed={sc['failed_checks']} calls={u.get('model_calls', 0)}",
                    flush=True,
                )
                out_path.write_text(
                    json.dumps(
                        {"model": model, "status": status_label, "frozen_manifest": manifest, "runs": all_rows},
                        indent=2,
                    ),
                    encoding="utf-8",
                )
    return {"total_runs": len(all_rows), "output": str(out_path)}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gemini-3.1-flash-lite")
    parser.add_argument("--s1-trials", type=int, default=1)
    parser.add_argument("--s2-trials", type=int, default=3)
    parser.add_argument("--out", default=str(PROJECT_ROOT / "runs" / "task5" / "stress_results_post_fix2.json"))
    parser.add_argument("--status", default="post_fix_rerun_2")
    parser.add_argument("--conditions", nargs="+", default=["static", "manual", "automatic"])
    parser.add_argument("--cases", nargs="+", default=["STRESS-S1", "STRESS-S2"])
    args = parser.parse_args()
    print(
        json.dumps(
            run_post_fix(
                model=args.model,
                s1_trials=args.s1_trials,
                s2_trials=args.s2_trials,
                out_path=Path(args.out),
                status_label=args.status,
                only_conditions=tuple(args.conditions),
                only_cases=tuple(args.cases),
            ),
            indent=2,
        )
    )
