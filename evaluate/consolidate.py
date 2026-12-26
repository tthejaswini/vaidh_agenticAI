"""Consolidate all saved VAIDH run files into runs/results.csv with EVALUATION_GUIDE.md columns."""

from __future__ import annotations

import csv
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

from vaidh import PROJECT_ROOT
from vaidh.results_io import CSV_HEADER

CONSOLIDATED_HEADER = [
    *CSV_HEADER,
    "question_id",
    "changed_component",
    "budget",
    "cost_basis",
    "status",
]

COST_BASIS_TEXT = "free-tier API spend 0 USD; compute proxy = tokens + seconds"


def _enrich_row(
    row: dict[str, Any],
    *,
    question_id: str = "",
    changed_component: str = "",
    budget: str = "",
    status: str = "final",
) -> dict[str, Any]:
    out = {k: row.get(k, "") for k in CSV_HEADER}
    out["cost_usd"] = ""  # Blank per EVALUATION_GUIDE.md; free-tier API spend is 0 USD
    out["question_id"] = question_id
    out["changed_component"] = changed_component
    out["budget"] = budget
    out["cost_basis"] = COST_BASIS_TEXT
    out["status"] = status
    return out


def _load_task1_dir(
    runs_dir: Path,
    subdir: str,
    *,
    experiment: str,
    status: str,
    override_model: str | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    base = runs_dir / subdir
    if not base.exists():
        return rows
    for jf in sorted(base.rglob("*.json")):
        d = json.loads(jf.read_text(encoding="utf-8"))
        sc = d.get("scores") or {}
        u = d.get("usage") or {}
        model = override_model or d.get("model") or "unknown"
        rel = str(jf.relative_to(PROJECT_ROOT))
        stem = jf.stem
        trial = int(stem.replace("trial", "")) if stem.startswith("trial") and stem[5:].isdigit() else 1
        approach = d.get("approach", jf.parent.parent.name)
        case_id = d.get("case_id", jf.parent.name)

        if d.get("infrastructure_failure") or sc.get("task_success") is None:
            rows.append(
                _enrich_row(
                    {
                        "experiment": experiment,
                        "approach": approach,
                        "case_id": case_id,
                        "trial": trial,
                        "model": model,
                        "metric": "task_success",
                        "value": "",
                        "numerator": "",
                        "denominator": "",
                        "input_tokens": u.get("input_tokens", 0),
                        "output_tokens": u.get("output_tokens", 0),
                        "model_calls": u.get("model_calls", 0),
                        "tool_calls": len(d.get("tool_history") or []),
                        "seconds": u.get("elapsed_seconds", 0.0),
                        "trace_path": rel,
                    },
                    question_id=case_id,
                    changed_component="orchestration_approach",
                    budget="max_model_calls=12",
                    status="infrastructure_failure",
                )
            )
            continue

        for m_name, m_val, num, den in [
            ("task_success", float(sc["task_success"]), sc.get("facts_hit", 0), sc.get("facts_total", 0)),
            ("capability_precision", float(sc.get("capability_precision", 0.0)), "", ""),
            ("capability_recall", float(sc.get("capability_recall", 0.0)), "", ""),
            ("planning_errors", float(sc.get("planning_errors", 0)), sc.get("planning_errors", 0), ""),
        ]:
            rows.append(
                _enrich_row(
                    {
                        "experiment": experiment,
                        "approach": approach,
                        "case_id": case_id,
                        "trial": trial,
                        "model": model,
                        "metric": m_name,
                        "value": m_val,
                        "numerator": num,
                        "denominator": den,
                        "input_tokens": u.get("input_tokens", 0),
                        "output_tokens": u.get("output_tokens", 0),
                        "model_calls": u.get("model_calls", 0),
                        "tool_calls": len(d.get("tool_history") or []),
                        "seconds": u.get("elapsed_seconds", 0.0),
                        "trace_path": rel,
                    },
                    question_id=case_id,
                    changed_component="orchestration_approach",
                    budget="max_model_calls=12",
                    status=status,
                )
            )
    return rows


def _load_common_files(runs_dir: Path) -> list[dict[str, Any]]:
    specs = [
        ("baseline.json", "adapter_v1", "baseline", "gemini-3.1-flash-lite", "superseded", "uncapped"),
        ("base3.json", "adapter_v1", "baseline_repeat3", "gemini-3.1-flash-lite", "superseded", "uncapped"),
        ("proposed.json", "adapter_v1", "proposed", "gemini-3.1-flash-lite", "superseded", "uncapped"),
        ("proposed3.json", "adapter_v1", "proposed_repeat3", "gemini-3.1-flash-lite", "superseded", "uncapped"),
        ("proposed_v2_gemma.json", "adapter_v2", "proposed", "gemma-4-26b-a4b-it", "preliminary", "max_model_calls=8"),
        ("baseline_v2_35lite.json", "adapter_v2", "baseline", "gemini-3.5-flash-lite", "final", "max_model_calls=8"),
        ("proposed_v2_35lite.json", "adapter_v2", "proposed", "gemini-3.5-flash-lite", "final", "max_model_calls=8"),
        ("proposed3_v2_35lite.json", "adapter_v2", "proposed_repeat3", "gemini-3.5-flash-lite", "final", "max_model_calls=8"),
    ]
    rows: list[dict[str, Any]] = []
    for fname, exp, approach, true_model, status, budget in specs:
        p = runs_dir / "common" / fname
        if not p.exists():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        rel = str(p.relative_to(PROJECT_ROOT))
        for r in data:
            res = r.get("result") or {}
            u = res.get("usage") or {}
            passed = 1.0 if r.get("passed") else 0.0
            cid = r.get("case_id", "")
            rows.append(
                _enrich_row(
                    {
                        "experiment": exp,
                        "approach": approach,
                        "case_id": cid,
                        "trial": r.get("trial", 1),
                        "model": true_model,
                        "metric": "task_success",
                        "value": passed,
                        "numerator": int(passed),
                        "denominator": 1,
                        "input_tokens": u.get("input_tokens", 0),
                        "output_tokens": u.get("output_tokens", 0),
                        "model_calls": u.get("model_calls", 0),
                        "tool_calls": u.get("tool_calls", 0),
                        "seconds": round(float(r.get("wall_seconds", u.get("elapsed_seconds", 0.0))), 3),
                        "trace_path": rel,
                    },
                    question_id=cid,
                    changed_component="adapter_guard",
                    budget=budget,
                    status=status,
                )
            )
    return rows


def _load_task5_stress_file(path: Path, *, exp_label: str) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    d = json.loads(path.read_text(encoding="utf-8"))
    rel = str(path.relative_to(PROJECT_ROOT))
    rows: list[dict[str, Any]] = []
    for r in d.get("runs", []):
        u = r.get("usage") or {}
        cond = r.get("condition", "")
        if cond == "automatic":
            if d.get("model") == "gemini-3.1-flash-lite":
                cond = "final_automatic (=manual, rolled back)"
            else:
                cond = "automatic_v0 (earlier variant, not the optimiser output)"
        infra = bool(r.get("infrastructure_failure")) or r.get("outcome") == "infrastructure_failure"
        cid = r.get("case_id", "")
        rows.append(
            _enrich_row(
                {
                    "experiment": exp_label,
                    "approach": cond,
                    "case_id": cid,
                    "trial": r.get("trial", 1),
                    "model": r.get("model", d.get("model", "unknown")),
                    "metric": "task_success",
                    "value": "" if infra else (1.0 if r.get("passed") else 0.0),
                    "numerator": "" if infra else (1 if r.get("passed") else 0),
                    "denominator": "" if infra else 1,
                    "input_tokens": u.get("input_tokens", 0),
                    "output_tokens": u.get("output_tokens", 0),
                    "model_calls": u.get("model_calls", 0),
                    "tool_calls": u.get("tool_calls", 0),
                    "seconds": u.get("elapsed_seconds", 0.0),
                    "trace_path": rel,
                },
                question_id=cid,
                changed_component="prompt",
                budget="max_model_calls=10",
                status=r.get("status", "infrastructure_failure" if infra else "final"),
            )
        )
    return rows


def _load_task5_summary(runs_dir: Path) -> list[dict[str, Any]]:
    p = runs_dir / "task5" / "task5_summary.json"
    if not p.exists():
        return []
    d = json.loads(p.read_text(encoding="utf-8"))
    rel = str(p.relative_to(PROJECT_ROOT))
    rows: list[dict[str, Any]] = []

    for entry in d.get("optimiser_log", []):
        tot = int(entry.get("dev_total", 0) or 0)
        pas = int(entry.get("dev_passes", 0) or 0)
        rows.append(
            _enrich_row(
                {
                    "experiment": "task5_optimiser",
                    "approach": f"{entry.get('candidate')}:{entry.get('decision')}",
                    "case_id": f"step_{entry.get('step')}",
                    "trial": 1,
                    "model": "openai/gpt-oss-120b",
                    "metric": "dev_pass_rate",
                    "value": round(pas / tot, 4) if tot else 0.0,
                    "numerator": pas,
                    "denominator": tot,
                    "trace_path": rel,
                },
                question_id="",
                changed_component="prompt",
                budget="<=20% token/call rise gate",
                status="final",
            )
        )

    rb = d.get("reduced_budget_from_adapter_runs") or {}
    for key in ("adapter_v1_uncapped", "adapter_v2_capped_8"):
        rec = rb.get(key)
        if not isinstance(rec, dict):
            continue
        tot = int(rec.get("total_cases", 0) or 0)
        pas = int(rec.get("pass_count", 0) or 0)
        rows.append(
            _enrich_row(
                {
                    "experiment": "task5_reduced_budget",
                    "approach": key,
                    "case_id": "common_12",
                    "trial": 1,
                    "model": rec.get("model", "unknown"),
                    "metric": "task_success",
                    "value": round(pas / tot, 4) if tot else 0.0,
                    "numerator": pas,
                    "denominator": tot,
                    "model_calls": rec.get("total_model_calls", 0),
                    "trace_path": rec.get("source_file", rel),
                },
                question_id="common_12",
                changed_component="budget",
                budget="uncapped" if "v1" in key else "max_model_calls=8",
                status="final",
            )
        )
    return rows


def _load_csv_rows(
    path: Path,
    *,
    status: str,
    changed_component: str,
    budget: str,
    use_case_as_qid: bool = False,
) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            cid = r.get("case_id", "")
            qid = cid if (use_case_as_qid or cid.startswith(("R", "Q"))) else ""
            out.append(
                _enrich_row(
                    r,
                    question_id=qid,
                    changed_component=changed_component,
                    budget=budget,
                    status=status,
                )
            )
    return out


def consolidate_all(*, runs_dir: Path | None = None, update_results_csv: bool = True) -> dict[str, Any]:
    rdir = runs_dir or (PROJECT_ROOT / "runs")
    all_rows: list[dict[str, Any]] = []

    all_rows.extend(_load_task1_dir(rdir, "task1_prelim_gptoss20b", experiment="task1_v1", status="preliminary", override_model="openai/gpt-oss-20b"))
    all_rows.extend(_load_task1_dir(rdir, "task1", experiment="task1_v1", status="superseded", override_model="gemini-3.1-flash-lite"))
    all_rows.extend(_load_task1_dir(rdir, "task1_v2_prelim_flashlite", experiment="task1_v2", status="preliminary", override_model="gemini-3.1-flash-lite"))
    all_rows.extend(_load_task1_dir(rdir, "task1_v2", experiment="task1_v2", status="gemma_partial", override_model="gemma-4-26b-a4b-it"))
    all_rows.extend(_load_task1_dir(rdir, "task1_v3_gemini31", experiment="task1_v3", status="final_rerun", override_model="gemini-3.1-flash-lite"))
    all_rows.extend(_load_task1_dir(rdir, "task1_v3_postfix", experiment="task1_v3", status="post_fix_rerun", override_model="gemini-3.1-flash-lite"))

    all_rows.extend(_load_common_files(rdir))
    all_rows.extend(_load_csv_rows(rdir / "task2" / "rows.csv", status="final", changed_component="memory_strategy", budget="task2_benchmark", use_case_as_qid=True))
    all_rows.extend(_load_csv_rows(rdir / "task3" / "rows.csv", status="final", changed_component="investigation_strategy", budget="max_model_calls=12", use_case_as_qid=True))
    all_rows.extend(_load_csv_rows(rdir / "task4" / "rows.csv", status="final", changed_component="workflow_strategy", budget="3_windows_subseq1_2", use_case_as_qid=True))
    all_rows.extend(_load_csv_rows(rdir / "task5" / "evaluators" / "rows.csv", status="final", changed_component="evaluator", budget="<=40_judge_calls", use_case_as_qid=False))
    all_rows.extend(_load_task5_stress_file(rdir / "task5" / "stress_results.json", exp_label="task5_stress"))
    all_rows.extend(_load_task5_stress_file(rdir / "task5" / "stress_results_post_fix.json", exp_label="task5_stress_postfix"))
    all_rows.extend(_load_task5_stress_file(rdir / "task5" / "stress_results_post_fix2.json", exp_label="task5_stress_postfix2"))
    all_rows.extend(_load_task5_stress_file(rdir / "task5" / "stress_results_post_fix3.json", exp_label="task5_stress_postfix3"))
    all_rows.extend(_load_task5_stress_file(rdir / "task5" / "stress_results_groq_gptoss120b.json", exp_label="task5_stress_groq"))
    all_rows.extend(_load_task5_summary(rdir))

    cons_path = rdir / "results_consolidated.csv"
    with cons_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=CONSOLIDATED_HEADER)
        w.writeheader()
        w.writerows(all_rows)

    if update_results_csv:
        raw_log = rdir / "results_raw_log.csv"
        res_csv = rdir / "results.csv"
        if res_csv.exists() and not raw_log.exists():
            shutil.move(str(res_csv), str(raw_log))
        shutil.copyfile(str(cons_path), str(res_csv))

    counts = Counter((r["experiment"], r["status"], r["model"]) for r in all_rows)
    return {
        "output_path": str(rdir / "results.csv" if update_results_csv else cons_path),
        "total_rows": len(all_rows),
        "breakdown": {f"{exp}|{st}|{mod}": cnt for (exp, st, mod), cnt in sorted(counts.items())},
    }


if __name__ == "__main__":
    summary = consolidate_all()
    print(json.dumps(summary, indent=2))
