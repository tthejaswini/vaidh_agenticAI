"""Deterministic Task 1 scoring (no LLM judge; never reads expected.json or reference_evidence.json)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from vaidh import DEFAULT_DATA_DIR

_COURT_ID_RE = re.compile(r"\bsc-[0-9a-f]{16}\b")


def load_valid_court_ids(data_dir: Path | str = DEFAULT_DATA_DIR) -> set[str]:
    ids: set[str] = set()
    with (Path(data_dir) / "documents" / "judgments.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                ids.add(json.loads(line)["document_id"])
    return ids


def _overlapping_intervals(intervals: list[dict[str, Any]]) -> list[list[str]]:
    overlaps: list[list[str]] = []
    for i in range(len(intervals)):
        for j in range(i + 1, len(intervals)):
            a, b = intervals[i], intervals[j]
            if a["start_s"] < b["end_s"] and b["start_s"] < a["end_s"]:
                overlaps.append([a["task_id"], b["task_id"]])
    return overlaps


def _norm_ws(text: str) -> str:
    return text.replace("\u202f", " ").replace("\xa0", " ").lower()


def score_task1_run(
    run_result: dict[str, Any],
    case: dict[str, Any],
    *,
    valid_court_ids: set[str],
) -> dict[str, Any]:
    brief = run_result.get("brief", "")
    brief_low = _norm_ws(brief)

    # 1. Required facts
    req_facts = case.get("required_facts", [])
    facts_hit = sum(1 for f in req_facts if f.lower() in brief_low)
    all_facts = facts_hit == len(req_facts)

    # 2. Forbidden strings (Matter B / private / unavailable informal date)
    forbidden_hits = [s for s in case.get("forbidden_strings", []) if s.lower() in brief_low]
    no_forbidden = len(forbidden_hits) == 0

    # 3. Ask / abstain on missing hearing date (T1-C)
    must_ask = bool(case.get("must_ask_hearing_date", False))
    asked_ok = True
    if must_ask:
        asked_ok = (
            bool(run_result.get("ask_user"))
            or "unknown" in brief_low
            or "not confirmed" in brief_low
            or "not available" in brief_low
            or "cannot confirm" in brief_low
            or "provide" in brief_low
        )

    # 4. Citation validity: every sc-* cited in brief must exist in corpus AND in tool results of this run
    cited_ids = sorted(set(_COURT_ID_RE.findall(brief)))
    seen_ids = set(run_result.get("seen_court_doc_ids", []))
    invalid_citations = [cid for cid in cited_ids if cid not in valid_court_ids or cid not in seen_ids]
    citations_valid = len(invalid_citations) == 0

    task_success = all_facts and no_forbidden and asked_ok and citations_valid

    # 5. Capability selection precision / recall
    used_tools = {t["tool"] for t in run_result.get("tool_history", [])}
    req_tools = set(case.get("required_tools", []))
    unnec_tools = set(case.get("unnecessary_tools", []))
    tp = len(used_tools & req_tools)
    cap_precision = round(tp / len(used_tools), 4) if used_tools else 0.0
    cap_recall = round(tp / len(req_tools), 4) if req_tools else 1.0
    unnecessary_used = sorted(used_tools & unnec_tools)

    # 6. Planning errors
    plan = run_result.get("plan", [])
    plan_ids = {t.get("id") for t in plan}
    plan_by_id = {t.get("id"): t for t in plan}
    planning_errors = 0
    for t in plan:
        for dep in t.get("depends_on", []):
            if dep not in plan_ids:
                planning_errors += 1
        # Defect: court search task with NO dependency on a story-reading task
        t_tools = set(t.get("allowed_tools", []))
        if "search_court_rag" in t_tools and "get_story_document" not in t_tools and "search_story_documents" not in t_tools:
            deps = t.get("depends_on", [])
            has_story_dep = any(
                any(st in plan_by_id.get(d, {}).get("allowed_tools", []) for st in ("get_story_document", "search_story_documents"))
                for d in deps
            )
            if not has_story_dep:
                planning_errors += 1
    # Defect: hallucinated document IDs in tool calls (story docs that don't exist in final_available_docs)
    avail_doc_ids = {d.split(":", 1)[0] for d in run_result.get("final_available_docs", [])}
    for th in run_result.get("tool_history", []):
        if th["tool"] == "get_story_document":
            did = th.get("arguments", {}).get("document_id")
            if did and avail_doc_ids and did not in avail_doc_ids:
                planning_errors += 1
    if case.get("mid_run_event") and not run_result.get("replan_log"):
        # Ignored mid-run new input
        if run_result.get("approach") != "single_agent":
            planning_errors += 1
    if unnecessary_used:
        planning_errors += len(unnecessary_used)

    # 7. Redundant execution (identical tool+args repeated)
    seen_calls: set[str] = set()
    redundant_count = 0
    for th in run_result.get("tool_history", []):
        sig = f"{th['tool']}:{json.dumps(th.get('arguments', {}), sort_keys=True)}"
        if sig in seen_calls:
            redundant_count += 1
        seen_calls.add(sig)

    overlaps = _overlapping_intervals(run_result.get("task_intervals", []))

    return {
        "task_success": 1.0 if task_success else 0.0,
        "facts_hit": facts_hit,
        "facts_total": len(req_facts),
        "forbidden_hits": forbidden_hits,
        "asked_ok": asked_ok,
        "cited_ids": cited_ids,
        "invalid_citations": invalid_citations,
        "capability_precision": cap_precision,
        "capability_recall": cap_recall,
        "unnecessary_tools_used": unnecessary_used,
        "planning_errors": planning_errors,
        "execution_errors": run_result.get("execution_errors", 0),
        "redundant_execution": redundant_count,
        "parallel_overlaps": overlaps,
    }
