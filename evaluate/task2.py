"""Task 2 experiment runner: 4 memory strategies x 2 model configs (gemma-4-26b-a4b-it vs groq openai/gpt-oss-120b)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from evaluate.task1 import CSV_HEADER
from vaidh import DEFAULT_DATA_DIR, PROJECT_ROOT
from vaidh.memory.experiments import run_task2_benchmark


def run_task2_experiments(
    *,
    data_dir: Path | str = DEFAULT_DATA_DIR,
    runs_dir: Path | str = PROJECT_ROOT / "runs",
    use_real_llm: bool = True,
) -> dict[str, Any]:
    runs_path = Path(runs_dir)
    out_dir = runs_path / "task2"
    out_dir.mkdir(parents=True, exist_ok=True)

    report = run_task2_benchmark(
        data_dir=data_dir,
        output_dir=runs_path,
        use_real_llm=use_real_llm,
    )

    rows_csv = out_dir / "rows.csv"
    with rows_csv.open("w", newline="", encoding="utf-8") as cf:
        writer = csv.DictWriter(cf, fieldnames=CSV_HEADER)
        writer.writeheader()
        for r in report["runs"]:
            ans = r.get("llm_answer") or {}
            u = ans.get("usage", {})
            metrics = [
                ("memory_recall_proxy", r["memory_recall_proxy"]),
                ("info_loss_proxy", r["info_loss_proxy"]),
                ("write_precision", r.get("write_precision", 1.0)),
                ("missed_required_writes", float(r.get("missed_required_writes", 0))),
                ("lesson_gate_rejected", float(r.get("lesson_gate_rejected", 1))),
                ("selective_repair", r.get("selective_repair", 1.0)),
                ("context_selective_repair", r.get("context_selective_repair", 0.0)),
                ("preservation", r.get("preservation", 1.0)),
                ("exact_retrieval_recall", r.get("exact_retrieval_recall", 0.0)),
                ("selected_before_compression_recall", r.get("selected_before_compression_recall", 0.0)),
                ("qualifications_retained", float(r.get("qualifications_retained", 0))),
                ("required_facts_retained", float(r.get("required_facts_retained", 0))),
                ("stale_fact_errors", float(r["stale_fact_errors"])),
                ("context_tokens", float(r["context_tokens"])),
            ]
            if r.get("llm_answer_accuracy") is not None:
                metrics.append(("llm_answer_accuracy", r["llm_answer_accuracy"]))
            if r.get("llm_stale_errors") is not None:
                metrics.append(("llm_stale_errors", float(r["llm_stale_errors"])))

            for m_name, m_val in metrics:
                writer.writerow(
                    {
                        "experiment": "task2",
                        "approach": r["strategy"],
                        "case_id": r["case_id"],
                        "trial": 1,
                        "model": r["model_name"],
                        "metric": m_name,
                        "value": m_val,
                        "numerator": "",
                        "denominator": "",
                        "input_tokens": u.get("input_tokens", 0),
                        "output_tokens": u.get("output_tokens", 0),
                        "model_calls": u.get("model_calls", 0),
                        "tool_calls": 0,
                        "seconds": u.get("elapsed_seconds", 0.0),
                        "cost_usd": u.get("cost_usd", 0.0),
                        "trace_path": "runs/task2_memory_results.json",
                    }
                )
        cf.flush()

    return report


if __name__ == "__main__":
    print(json.dumps(run_task2_experiments(use_real_llm=True), indent=2))
