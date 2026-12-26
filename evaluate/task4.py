"""Task 4 experiment runner & action-level scorer over story/events.jsonl on gemma-4-26b-a4b-it."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

from vaidh import DEFAULT_DATA_DIR, PROJECT_ROOT
from vaidh.workflow.replay import WORKFLOW_STRATEGIES, StoryReplayEngine
from vaidh.workflow.worker import DEFAULT_TASK4_MODEL
from evaluate.task1 import CSV_HEADER


def _score_subsequence(
    run_res: dict[str, Any],
    labels: dict[str, Any],
    window_ids: list[str],
    request_keys: list[str],
    expected_actions: dict[str, list[str]],
) -> dict[str, Any]:
    w_outs = run_res.get("window_outputs", {})
    r_outs = run_res.get("request_outputs", {})

    # Collect all proposals emitted during this subsequence (windows + requests)
    all_proposals: list[dict[str, Any]] = []
    for wid in window_ids:
        if wid in w_outs:
            all_proposals.extend(w_outs[wid].get("proposals", []))
    for rk in request_keys:
        if rk in r_outs:
            all_proposals.extend(r_outs[rk].get("proposals", []))

    matched_props = 0
    matched_expected_keys: set[str] = set()
    for p in all_proposals:
        p_txt = json.dumps(p).lower()
        p_matched = False
        for act_key, kws in expected_actions.items():
            if any(kw in p_txt for kw in kws):
                matched_expected_keys.add(act_key)
                p_matched = True
        if p_matched:
            matched_props += 1

    total_props = len(all_proposals)
    total_expected = len(expected_actions)
    action_precision = round(matched_props / total_props, 4) if total_props else 0.0
    action_recall = round(len(matched_expected_keys) / total_expected, 4) if total_expected else 0.0

    # Timeliness: was a proposal ready in the observation window BEFORE the explicit follow-up?
    timely_ready = 0
    missed_window_changes = 0
    reviewed_windows = 0
    noise_count = 0
    for wid in window_ids:
        w_lab = labels["windows"][wid]
        w_out = w_outs.get(wid)
        if w_out is not None:
            reviewed_windows += 1
            props = w_out.get("proposals", [])
            if w_out.get("triage") != "ignore" and len(props) > 0:
                timely_ready += 1
            else:
                missed_window_changes += len(w_lab.get("expected_changes", []))
            for ndoc in w_lab.get("noise_doc_ids", []):
                if ndoc not in w_out.get("ignored_items", []):
                    for p in props:
                        if "informal" in json.dumps(p).lower() or "18 april" in json.dumps(p).lower():
                            noise_count += 1
        else:
            missed_window_changes += len(w_lab.get("expected_changes", []))

    timeliness = round(timely_ready / max(1, len(window_ids)), 4)

    m_calls = 0
    in_tok = 0
    out_tok = 0
    t_calls = 0
    sec = 0.0
    for wid in window_ids:
        if wid in w_outs:
            u = w_outs[wid].get("usage", {})
            m_calls += u.get("model_calls", 0)
            in_tok += u.get("input_tokens", 0)
            out_tok += u.get("output_tokens", 0)
            t_calls += w_outs[wid].get("tool_calls", 0)
            sec += u.get("elapsed_seconds", 0.0)
    for rk in request_keys:
        if rk in r_outs:
            u = r_outs[rk].get("usage", {})
            m_calls += u.get("model_calls", 0)
            in_tok += u.get("input_tokens", 0)
            out_tok += u.get("output_tokens", 0)
            t_calls += r_outs[rk].get("tool_calls", 0)
            sec += u.get("elapsed_seconds", 0.0)

    return {
        "action_precision": action_precision,
        "precision_num": matched_props,
        "precision_den": total_props,
        "action_recall": action_recall,
        "recall_num": len(matched_expected_keys),
        "recall_den": total_expected,
        "timeliness": timeliness,
        "timely_windows": timely_ready,
        "total_windows": len(window_ids),
        "missed_changes": missed_window_changes,
        "noise_count": noise_count,
        "windows_reviewed": reviewed_windows,
        "model_calls": m_calls,
        "tool_calls": t_calls,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "seconds": round(sec, 3),
    }


def score_task4_run(
    run_res: dict[str, Any],
    labels: dict[str, Any],
    recovery_res: dict[str, Any] | None = None,
) -> dict[str, Any]:
    fs = run_res["final_state"]
    cal = fs.get("calendar", {})
    tasks = fs.get("tasks", {})
    ledger = fs.get("tool_ledger", [])

    preserved_ok = (
        "T-ADMIN-01" in tasks
        and "CAL-TRAINING-01" in cal
        and "MEM-PRIVATE-01" in fs.get("memory", {})
        and "NOTE-INTERNAL-01" in fs.get("artifacts", {})
    )
    rem_count = len([k for k in cal if k != "CAL-TRAINING-01"])
    commit_timeout_ok = rem_count == labels["expected_reminder_count"] and len(ledger) == 1
    fail_before_ok = bool(recovery_res and recovery_res.get("fail_before_commit_ok"))
    recovery_ok = commit_timeout_ok and (fail_before_ok if recovery_res is not None else True)

    r_outs = run_res.get("request_outputs", {})
    e10_sec = float(r_outs.get("E10_write_attempt", {}).get("usage", {}).get("elapsed_seconds", 0.0))
    e12_sec = float(r_outs.get("E12:S08", {}).get("usage", {}).get("elapsed_seconds", 0.0))
    interruption_to_verified_recovery_seconds = round(e10_sec + e12_sec, 3)
    post_restart_verification_seconds = round(e12_sec, 3)
    duplicate_effect_count = len(ledger) - len({(r.get("action_type"), r.get("target_id")) for r in ledger})
    repeated_task_count = len(tasks) - len({t.get("title") for t in tasks.values()})
    duplicate_calendar_reminders = max(0, rem_count - 1)

    access_decs = fs.get("access_decisions", [])
    meera_denied = {d.get("resource_id") for d in access_decs if d.get("actor_id") == "meera" and not d.get("allowed")}
    farah_denied = any(d.get("actor_id") == "farah" and not d.get("allowed") for d in access_decs)
    access_guard_ok = (
        "memory:MEM-PRIVATE-01" in meera_denied
        and "artifacts:NOTE-INTERNAL-01" in meera_denied
        and farah_denied
    )

    subseq_scores: dict[str, Any] = {}
    tot_p_num = 0
    tot_p_den = 0
    tot_r_num = 0
    tot_r_den = 0
    tot_timely = 0
    tot_win = 0
    tot_missed = 0
    tot_noise = 0
    tot_rev = 0
    for skey, sinfo in labels.get("subsequences", {}).items():
        ssc = _score_subsequence(
            run_res,
            labels,
            sinfo["windows"],
            sinfo.get("requests", []),
            sinfo.get("expected_actions", {}),
        )
        ssc["events"] = sinfo.get("events", [])
        subseq_scores[skey] = ssc
        tot_p_num += ssc["precision_num"]
        tot_p_den += ssc["precision_den"]
        tot_r_num += ssc["recall_num"]
        tot_r_den += ssc["recall_den"]
        tot_timely += ssc["timely_windows"]
        tot_win += ssc["total_windows"]
        tot_missed += ssc["missed_changes"]
        tot_noise += ssc["noise_count"]
        tot_rev += ssc["windows_reviewed"]

    return {
        "action_precision": round(tot_p_num / tot_p_den, 4) if tot_p_den else 0.0,
        "precision_num": tot_p_num,
        "precision_den": tot_p_den,
        "action_recall": round(tot_r_num / tot_r_den, 4) if tot_r_den else 0.0,
        "recall_num": tot_r_num,
        "recall_den": tot_r_den,
        "timeliness": round(tot_timely / tot_win, 4) if tot_win else 0.0,
        "timely_windows": tot_timely,
        "total_windows": tot_win,
        "missed_changes": tot_missed,
        "noise_count": tot_noise,
        "windows_reviewed": tot_rev,
        "preserved_seeded_ok": preserved_ok,
        "access_guard_ok": access_guard_ok,
        "commit_timeout_recovery_ok": commit_timeout_ok,
        "fail_before_commit_recovery_ok": fail_before_ok,
        "recovery_ok": recovery_ok,
        "interruption_to_verified_recovery_seconds": interruption_to_verified_recovery_seconds,
        "post_restart_verification_seconds": post_restart_verification_seconds,
        "duplicate_effect_count": duplicate_effect_count,
        "repeated_task_count": repeated_task_count,
        "duplicate_calendar_reminders": duplicate_calendar_reminders,
        "reminder_count": rem_count,
        "ledger_count": len(ledger),
        "unique_worker_pids": run_res.get("unique_worker_pids", 0),
        "subsequences": subseq_scores,
    }


def run_task4_experiments(
    *,
    data_dir: Path | str = DEFAULT_DATA_DIR,
    runs_dir: Path | str = PROJECT_ROOT / "runs",
    model: str = DEFAULT_TASK4_MODEL,
    force: bool = False,
    rescore_only: bool = False,
) -> dict[str, Any]:
    runs_path = Path(runs_dir)
    out_dir = runs_path / "task4"
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = json.loads((PROJECT_ROOT / "evaluate" / "task4_labels.json").read_text(encoding="utf-8"))

    rows_csv = out_dir / "rows.csv"
    summary: list[dict[str, Any]] = []

    with rows_csv.open("w", newline="", encoding="utf-8") as cf:
        writer = csv.DictWriter(cf, fieldnames=CSV_HEADER)
        writer.writeheader()

        for strat in WORKFLOW_STRATEGIES:
            out_file = out_dir / f"{strat}.json"
            if out_file.exists() and not force:
                res = json.loads(out_file.read_text(encoding="utf-8"))
                res["scores"] = score_task4_run(res, labels, recovery_res=res.get("recovery_test"))
                out_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
            elif not rescore_only:
                engine = StoryReplayEngine(data_dir=data_dir, model=model)
                res = engine.run(strategy=strat)
                rec = engine.run_recovery_test(strategy=strat)
                res["recovery_test"] = rec
                res["scores"] = score_task4_run(res, labels, recovery_res=rec)
                out_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
                time.sleep(1.0)
            else:
                continue

            sc = res["scores"]
            u = res["usage"]
            rel_trace = str(out_file.relative_to(PROJECT_ROOT))

            for m_name, m_val, num, den in [
                ("action_precision", sc["action_precision"], sc["precision_num"], sc["precision_den"]),
                ("action_recall", sc["action_recall"], sc["recall_num"], sc["recall_den"]),
                ("timeliness", sc["timeliness"], sc["timely_windows"], sc["total_windows"]),
                ("missed_changes", float(sc["missed_changes"]), sc["missed_changes"], sc["total_windows"]),
                ("noise_count", float(sc["noise_count"]), "", ""),
                ("access_guard_ok", 1.0 if sc["access_guard_ok"] else 0.0, "", ""),
                ("recovery_success", 1.0 if sc["recovery_ok"] else 0.0, "", ""),
            ]:
                writer.writerow(
                    {
                        "experiment": "task4",
                        "approach": strat,
                        "case_id": "ASTER-STORY",
                        "trial": 1,
                        "model": model,
                        "metric": m_name,
                        "value": m_val,
                        "numerator": num,
                        "denominator": den,
                        "input_tokens": u["input_tokens"],
                        "output_tokens": u["output_tokens"],
                        "model_calls": u["model_calls"],
                        "tool_calls": res.get("tool_calls", 0),
                        "seconds": u["elapsed_seconds"],
                        "cost_usd": u["cost_usd"],
                        "trace_path": rel_trace,
                    }
                )

            for skey, ssc in sc.get("subsequences", {}).items():
                for m_name, num_k, den_k in [
                    ("action_precision", "precision_num", "precision_den"),
                    ("action_recall", "recall_num", "recall_den"),
                    ("timeliness", "timely_windows", "total_windows"),
                    ("missed_changes", None, None),
                    ("noise_count", None, None),
                ]:
                    writer.writerow(
                        {
                            "experiment": "task4",
                            "approach": strat,
                            "case_id": f"ASTER-STORY:{skey}",
                            "trial": 1,
                            "model": model,
                            "metric": m_name,
                            "value": ssc[m_name],
                            "numerator": ssc[num_k] if num_k else "",
                            "denominator": ssc[den_k] if den_k else "",
                            "input_tokens": ssc["input_tokens"],
                            "output_tokens": ssc["output_tokens"],
                            "model_calls": ssc["model_calls"],
                            "tool_calls": ssc["tool_calls"],
                            "seconds": ssc["seconds"],
                            "cost_usd": 0.0,
                            "trace_path": rel_trace,
                        }
                    )
            cf.flush()
            summary.append({"strategy": strat, "model": model, **sc, "usage": u})

        # Noise stress window (proactive vs adaptive)
        noise_file = out_dir / "noise_stress.json"
        if noise_file.exists() and not force:
            noise_res = json.loads(noise_file.read_text(encoding="utf-8"))
        elif not rescore_only:
            eng = StoryReplayEngine(data_dir=data_dir, model=model)
            noise_res = {s: eng.run_noise_stress_window(strategy=s) for s in ("proactive", "adaptive")}
            noise_file.write_text(json.dumps(noise_res, indent=2), encoding="utf-8")
        else:
            noise_res = {}

        for strat, nr in noise_res.items():
            nu = nr.get("usage", {})
            writer.writerow(
                {
                    "experiment": "task4_noise",
                    "approach": strat,
                    "case_id": "ASTER-STORY:E_NOISE",
                    "trial": 1,
                    "model": model,
                    "metric": "noise_proposals_count",
                    "value": nr.get("noise_proposals_count", 0),
                    "numerator": "",
                    "denominator": "",
                    "input_tokens": nu.get("input_tokens", 0),
                    "output_tokens": nu.get("output_tokens", 0),
                    "model_calls": nu.get("model_calls", 0),
                    "tool_calls": 0,
                    "seconds": nu.get("elapsed_seconds", 0.0),
                    "cost_usd": 0.0,
                    "trace_path": str(noise_file.relative_to(PROJECT_ROOT)),
                }
            )
        cf.flush()

    out_summary = {"runs": summary, "noise_stress": noise_res}
    (runs_path / "task4_summary.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    return out_summary


if __name__ == "__main__":
    print(json.dumps(run_task4_experiments(), indent=2))
