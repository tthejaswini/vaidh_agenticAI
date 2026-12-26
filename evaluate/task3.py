"""Task 3 experiment runner: S1-S4 on R01/R02 (3 trials), matched S3/S4 metadata ablation, R03 demonstration."""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from vaidh import DEFAULT_DATA_DIR, PROJECT_ROOT
from vaidh.investigation.engine import DEFAULT_TASK3_MODEL, INVESTIGATION_STRATEGIES, InvestigationRunner
from evaluate.task1 import CSV_HEADER
from evaluate.task3_scoring import score_task3_run


def _infer_trace_kind(ev: dict[str, Any]) -> str:
    if "kind" in ev and ev["kind"]:
        return str(ev["kind"])
    hop = str(ev.get("hop", ""))
    if hop == "search_court_rag":
        return "search"
    if hop == "get_court_document" or hop.startswith("unit:"):
        return "read"
    if hop == "follow_citations_and_refine":
        return "cite_hop"
    if hop.startswith("verifier_"):
        return "verify"
    if hop == "contradiction_reopen":
        return "reopen"
    if hop.startswith("challenger_"):
        return "challenge"
    if hop == "stop":
        return "stop"
    return "other"


def _normalize_trace_kinds(res: dict[str, Any]) -> bool:
    changed = False
    trace = res.get("trace", [])
    for ev in trace:
        if isinstance(ev, dict) and not ev.get("kind"):
            ev["kind"] = _infer_trace_kind(ev)
            changed = True
    if not trace or trace[-1].get("kind") != "stop":
        trace.append({"kind": "stop", "hop": "stop", "stop_reason": res.get("stop_reason", "completed")})
        changed = True
    return changed


def _should_reuse(out_file: Path, expected_model: str, force: bool) -> dict[str, Any] | None:
    if force or not out_file.exists():
        return None
    try:
        res = json.loads(out_file.read_text(encoding="utf-8"))
        if res.get("model") == expected_model:
            return res
    except Exception:
        return None
    return None


def _write_score_rows(
    writer: csv.DictWriter,
    res: dict[str, Any],
    *,
    approach: str,
    qid: str,
    trial: int,
    out_file: Path,
) -> None:
    sc = res["scores"]
    u = res["usage"]
    rel_trace = str(out_file.relative_to(PROJECT_ROOT))
    metrics: list[tuple[str, float, int, int]] = [
        ("issue_coverage", sc["issue_coverage"], sc["findings_covered"], sc["findings_total"]),
        ("evidence_coverage", sc["evidence_coverage"], sc["evidence_docs_hit"], sc["evidence_docs_total"]),
        ("passage_coverage", sc["passage_coverage"], sc["passages_hit"], sc["passages_total"]),
        ("cited_id_and_offsets_valid", sc["cited_id_and_offsets_valid"], sc["citations_resolved"], sc["citations_total"]),
        ("competing_interpretations_stated", float(sc["competing_interpretations_stated"]), sc["competing_interpretations_stated"], ""),
        ("claim_support", sc["claim_support"], sc["claims_supported"], sc["claims_total"]),
        ("unsupported_conclusions_rate", sc["unsupported_conclusions_rate"], sc["unsupported_conclusions_count"], sc["kept_claims_count"]),
        ("false_acceptance_rate", sc["false_acceptance_rate"], sc["false_acceptances"], sc["false_acceptance_denom"]),
    ]
    if sc["competing_evidence_coverage"] is not None and sc["competing_evidence_den"] is not None:
        metrics.append(
            ("competing_evidence_coverage", sc["competing_evidence_coverage"], sc["competing_evidence_num"], sc["competing_evidence_den"])
        )
    if sc["false_rejection_rate"] is not None and sc["false_rejection_denom"] is not None:
        metrics.append(
            ("false_rejection_rate", sc["false_rejection_rate"], sc["false_rejections"], sc["false_rejection_denom"])
        )
    for m_name, m_val, num, den in metrics:
        writer.writerow(
            {
                "experiment": "task3",
                "approach": approach,
                "case_id": qid,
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


def _agg_stat(vals: list[float]) -> dict[str, float]:
    return {
        "mean": round(sum(vals) / len(vals), 4),
        "min": round(min(vals), 4),
        "max": round(max(vals), 4),
    }


def _build_strategy_table(summary_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in summary_rows:
        grouped[(r["strategy"], r["question_id"], r["profile"])].append(r)

    table: list[dict[str, Any]] = []
    for (strategy, qid, profile), rows in sorted(grouped.items()):
        fr_vals = [r["false_rejection_rate"] for r in rows if r["false_rejection_rate"] is not None]
        tot_tokens = [float(r["input_tokens"] + r["output_tokens"]) for r in rows]
        comp_vals = [r["competing_evidence_coverage"] for r in rows if r["competing_evidence_coverage"] is not None]
        table.append(
            {
                "strategy": strategy,
                "question_id": qid,
                "profile": profile,
                "trials": len(rows),
                "issue_coverage": _agg_stat([float(r["issue_coverage"]) for r in rows]),
                "evidence_coverage": _agg_stat([float(r["evidence_coverage"]) for r in rows]),
                "passage_coverage": _agg_stat([float(r["passage_coverage"]) for r in rows]),
                "competing_evidence_coverage": _agg_stat([float(x) for x in comp_vals]) if comp_vals else "n/a",
                "competing_interpretations_stated": _agg_stat([float(r["competing_interpretations_stated"]) for r in rows]),
                "cited_id_and_offsets_valid": _agg_stat([float(r["cited_id_and_offsets_valid"]) for r in rows]),
                "claim_support": _agg_stat([float(r["claim_support"]) for r in rows]),
                "unsupported_conclusions_rate": _agg_stat([float(r["unsupported_conclusions_rate"]) for r in rows]),
                "kept_claims": _agg_stat([float(r["kept_claims_count"]) for r in rows]),
                "rejected_claims": _agg_stat([float(r["rejected_claims_count"]) for r in rows]),
                "false_acceptance_rate": _agg_stat([float(r["false_acceptance_rate"]) for r in rows]),
                "false_acceptance_totals": f"{sum(r['false_acceptances'] for r in rows)}/{sum(r['false_acceptance_denom'] for r in rows)}",
                "false_rejection_rate": _agg_stat([float(x) for x in fr_vals]) if fr_vals else "n/a",
                "false_rejection_totals": (
                    f"{sum(r['false_rejections'] for r in rows)}/{sum(r['false_rejection_denom'] or 0 for r in rows)}"
                    if fr_vals
                    else "n/a"
                ),
                "model_calls": _agg_stat([float(r["model_calls"]) for r in rows]),
                "total_tokens": _agg_stat(tot_tokens),
                "elapsed_seconds": _agg_stat([float(r["elapsed_seconds"]) for r in rows]),
            }
        )
    return table


def run_task3_experiments(
    *,
    data_dir: Path | str = DEFAULT_DATA_DIR,
    runs_dir: Path | str = PROJECT_ROOT / "runs",
    trials: int = 3,
    model: str = DEFAULT_TASK3_MODEL,
    force: bool = False,
) -> dict[str, Any]:
    data_path = Path(data_dir)
    runs_path = Path(runs_dir)
    task3_dir = runs_path / "task3"
    task3_dir.mkdir(parents=True, exist_ok=True)

    questions: dict[str, dict[str, Any]] = {}
    with (data_path / "research" / "questions.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                q = json.loads(line)
                questions[q["question_id"]] = q

    rows_csv_path = task3_dir / "rows.csv"
    summary_rows: list[dict[str, Any]] = []

    # Matrix: S1-S4 on R01 & R02 (plain) x trials, plus S3 & S4 on R01 & R02 (metadata) x trials for matched ablation
    plan_runs: list[tuple[str, str, str, int]] = [
        (s, qid, "plain", t)
        for s in INVESTIGATION_STRATEGIES
        for qid in ("R01", "R02")
        for t in range(1, trials + 1)
    ] + [
        (s, qid, "metadata", t)
        for s in ("S3_iterative_verified", "S4_adversarial_reopen")
        for qid in ("R01", "R02")
        for t in range(1, trials + 1)
    ]

    with rows_csv_path.open("w", newline="", encoding="utf-8") as cf:
        writer = csv.DictWriter(cf, fieldnames=CSV_HEADER)
        writer.writeheader()

        for strategy, qid, profile, trial in plan_runs:
            out_dir = task3_dir / strategy
            out_dir.mkdir(parents=True, exist_ok=True)
            out_file = out_dir / f"{qid}_{profile}.json" if trial == 1 else out_dir / f"{qid}_{profile}_trial{trial}.json"

            res = _should_reuse(out_file, model, force)
            if res is not None:
                _normalize_trace_kinds(res)
                res["scores"] = score_task3_run(res, data_dir=data_path)
                out_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
                print(f"[rescore] {strategy} {qid} {profile} t{trial} ({model})", flush=True)
            else:
                runner = InvestigationRunner(data_dir=data_path, model=model, use_cache=(trial == 1))
                res = runner.run(questions[qid], strategy=strategy, profile=profile)
                res["trial"] = trial
                res["scores"] = score_task3_run(res, data_dir=data_path)
                out_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
                sc = res["scores"]
                print(
                    f"[done] {strategy} {qid} {profile} t{trial}: "
                    f"issue={sc['issue_coverage']} ev={sc['evidence_coverage']} "
                    f"pass={sc['passage_coverage']} kept={sc['kept_claims_count']} "
                    f"rej={sc['rejected_claims_count']} fa={sc['false_acceptance_rate']} "
                    f"fr={sc['false_rejection_rate']} modes={res.get('retrieval_modes_used')}",
                    flush=True,
                )
                time.sleep(1.0)

            _write_score_rows(writer, res, approach=f"{strategy}:{profile}", qid=qid, trial=trial, out_file=out_file)
            cf.flush()
            summary_rows.append(
                {"strategy": strategy, "question_id": qid, "profile": profile, "trial": trial, **res["scores"]}
            )

        # R03 evolving context demonstration: v1_only vs v2_plus_meeting using S4_adversarial_reopen
        r03 = dict(questions["R03"])
        r03_v1 = {**r03, "question_id": "R03", "context_versions": ["matter-a-petition:v1", "matter-a-response:v1"]}
        r03_v2 = {
            **r03,
            "question_id": "R03",
            "context_versions": [
                "matter-a-petition:v1",
                "matter-a-response:v1",
                "matter-a-response:v2",
                "matter-a-meeting:v2",
            ],
        }

        r03_results: dict[str, dict[str, Any]] = {}
        for tag, q_var in [("v1_only", r03_v1), ("v2_plus_meeting", r03_v2)]:
            f_r03 = task3_dir / f"R03_{tag}.json"
            res_r03 = _should_reuse(f_r03, model, force)
            if res_r03 is not None:
                _normalize_trace_kinds(res_r03)
                res_r03["scores"] = score_task3_run(res_r03, data_dir=data_path)
                f_r03.write_text(json.dumps(res_r03, indent=2), encoding="utf-8")
            else:
                res_r03 = InvestigationRunner(data_dir=data_path, model=model, use_cache=True).run(
                    q_var, strategy="S4_adversarial_reopen", profile="plain"
                )
                res_r03["scores"] = score_task3_run(res_r03, data_dir=data_path)
                f_r03.write_text(json.dumps(res_r03, indent=2), encoding="utf-8")
                time.sleep(1.0)
            r03_results[tag] = res_r03
            _write_score_rows(
                writer,
                res_r03,
                approach=f"S4_adversarial_reopen:plain:demonstration:{tag}",
                qid="R03",
                trial=1,
                out_file=f_r03,
            )

    summary = {
        "model": model,
        "trials": trials,
        "note": "Claims count per run is small (typically 0-3 kept claims); FA/FR rates are computed on the agent's own kept/rejected claims.",
        "scoring_methodology": {
            "issue_coverage": "Token-overlap rubric (alphanumeric tokens len > 2, normalized by min(|A|, |B|)) between each reference required_finding and combined investigation output text (issues, competing_interpretations, claims, missing_facts) at threshold >= 0.30.",
            "evidence_coverage": "Document-level recall: |needed_docs & found_docs| / |needed_docs|, where found_docs = evidence_doc_ids union cited_document_ids.",
            "passage_coverage": "Passage-level recall: fraction of reference evidence_ids matched via [start, end] offset overlap on the same document_id, or >= 0.30 token overlap with a claim citing that document_id, or >= 0.35 token overlap with combined output when document_id is in found_docs.",
            "false_acceptance_rate": "Computed on the agent's OWN kept claims (verdict != 'unsupported'): unsupported_kept / total_kept. A kept claim is supported if it matches reference evidence/supported claims or passes a source check against clean_v1 judgments.jsonl at the cited span.",
            "false_rejection_rate": "Computed on the agent's OWN verifier-rejected claims (S3/S4 only; 'n/a' for S1/S2): supported_rejected / total_rejected.",
        },
        "strategy_table": _build_strategy_table(summary_rows),
        "runs": summary_rows,
        "r03_evolving_demonstration": {
            "label": "demonstration",
            "versions": {
                k: {
                    "scores": v["scores"],
                    "issues_count": len(v.get("issues", [])),
                    "claims_count": len(v.get("claims", [])),
                    "missing_facts": v.get("missing_facts", []),
                    "recommended_next_enquiries": v.get("recommended_next_enquiries", []),
                }
                for k, v in r03_results.items()
            },
        },
    }
    (runs_path / "task3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Task 3 legal investigation experiments.")
    parser.add_argument("--trials", type=int, default=3, help="Number of trials for S1-S4 on R01/R02.")
    parser.add_argument("--model", default=DEFAULT_TASK3_MODEL, help="LLM model name.")
    parser.add_argument("--force", action="store_true", help="Re-run even if matching model output exists.")
    args = parser.parse_args()
    out = run_task3_experiments(trials=args.trials, model=args.model, force=args.force)
    print(json.dumps({"model": out["model"], "total_runs": len(out["runs"]), "strategy_table": out["strategy_table"]}, indent=2))
