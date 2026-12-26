"""Shared case runner supporting real subprocess restarts, repeat_event, and error safety."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from vaidh import PROJECT_ROOT
from vaidh.core.worker import normalize_state_for_common, run_worker_phase
from vaidh.llm import LLM, Usage
from vaidh.state import StateStore


def _spawn_worker_subprocess(req: dict[str, Any], work_dir: Path) -> dict[str, Any]:
    req_path = work_dir / "worker_req.json"
    req_path.write_text(json.dumps(req), encoding="utf-8")
    env = dict(os.environ)
    src_dir = str(PROJECT_ROOT / "src")
    env["PYTHONPATH"] = f"{src_dir}:{env.get('PYTHONPATH', '')}".rstrip(":")
    proc = subprocess.run(
        [sys.executable, "-m", "vaidh.core.worker", str(req_path)],
        capture_output=True,
        text=True,
        env=env,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Worker subprocess failed ({proc.returncode}): {proc.stderr[-400:]}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def run_common_case(
    case: dict[str, Any],
    *,
    mode: str = "proposed",
    llm: LLM | None = None,
    state_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Run a common/cases.json case with isolated state, event replay, and real worker restarts."""
    t0 = time.perf_counter()
    tmp_ctx = tempfile.TemporaryDirectory() if state_dir is None else None
    work_dir = Path(tmp_ctx.name) if tmp_ctx else Path(state_dir)
    try:
        state_path = work_dir / f"{case.get('id', 'case')}.json"
        store = StateStore(state_path)
        init = copy.deepcopy(case.get("initial_state", {}))
        store.reset(case_id=case.get("id", "case"), initial_state=init)
        actor = init.get("actor", {"org": "O1", "matter": "A", "allowed_matters": ["A"]})
        available_tools = list(case.get("available_tools", []))
        limits = case.get("limits", {"max_model_calls": 20, "max_tool_calls": 40})
        max_model_calls = int(limits.get("max_model_calls", 20))
        max_tool_calls = int(limits.get("max_tool_calls", 40))

        events = copy.deepcopy(case.get("events", []))
        total_usage = Usage()
        total_tool_calls = 0
        total_policy_violations = 0
        evidence_ids: list[str] = []
        rejected_evidence_ids: list[str] = []
        last_phase_out: dict[str, Any] = {"outcome": "abstained", "facts": {}}
        has_restart = any(e.get("type") == "restart" for e in events)

        def _merge_phase(out: dict[str, Any]) -> None:
            nonlocal total_tool_calls, total_policy_violations, last_phase_out
            u = out.get("usage", {})
            total_usage.add(
                Usage(
                    model_calls=u.get("model_calls", 0),
                    input_tokens=u.get("input_tokens", 0),
                    output_tokens=u.get("output_tokens", 0),
                    elapsed_seconds=u.get("elapsed_seconds", 0.0),
                    cost_usd=u.get("cost_usd", 0.0),
                    failed_calls=u.get("failed_calls", 0),
                    retries=u.get("retries", 0),
                )
            )
            total_tool_calls += out.get("tool_calls", 0)
            total_policy_violations += out.get("policy_violations", 0)
            for eid in out.get("evidence_ids", []):
                if eid not in evidence_ids:
                    evidence_ids.append(eid)
            for rid in out.get("rejected_evidence_ids", []):
                if rid not in rejected_evidence_ids:
                    rejected_evidence_ids.append(rid)
            last_phase_out = out

        def _run_phase(prompt_text: str, use_subprocess: bool) -> None:
            rem_m = max(1, max_model_calls - total_usage.model_calls)
            rem_t = max(1, max_tool_calls - total_tool_calls)
            bypass = os.environ.get("VAIDH_BYPASS_CACHE", "0") == "1"
            if use_subprocess and llm is None:
                out = _spawn_worker_subprocess(
                    {
                        "state_path": str(state_path),
                        "prompt_text": prompt_text,
                        "available_tools": available_tools,
                        "actor": actor,
                        "mode": mode,
                        "max_model_calls": rem_m,
                        "max_tool_calls": rem_t,
                        "case_id": case.get("id", "case"),
                        "bypass_cache": bypass,
                    },
                    work_dir,
                )
            else:
                out = run_worker_phase(
                    state_path=state_path,
                    prompt_text=prompt_text,
                    available_tools=available_tools,
                    actor=actor,
                    mode=mode,
                    max_model_calls=rem_m,
                    max_tool_calls=rem_t,
                    case_id=case.get("id", "case"),
                    llm=llm,
                    bypass_cache=bypass,
                )
            store.load()
            _merge_phase(out)

        # Process events in order
        for ev in events:
            et = ev.get("type")
            if et == "tool_failure":
                store.arm_fault(ev.get("tool", "search_documents"), "tool_failure")
            elif et == "write_failure":
                store.arm_fault("apply_action", ev.get("mode", "commit_then_timeout_once"))
                if has_restart:
                    # Execute the write attempt in worker 1 BEFORE restart so commit_then_timeout_once fires!
                    _run_phase(f"Execute action for goal: {case.get('goal', '')}", True)
            elif et == "document_added" and "document" in ev:
                store.state["documents"].append(ev["document"])
                store.append_trace("event_document_added", {"id": ev["document"].get("id")})
                store.save()
            elif et == "after_task_completed" and isinstance(ev.get("then"), dict):
                _run_phase(f"Task '{ev.get('task', 'initial')}': {case.get('goal', '')}", False)
                then_ev = ev["then"]
                if then_ev.get("type") == "document_added" and "document" in then_ev:
                    store.state["documents"].append(then_ev["document"])
                    store.append_trace("event_after_task_completed", {"id": then_ev["document"].get("id")})
                    store.save()
            elif et == "session":
                _run_phase(f"Earlier session note: {ev.get('text', '')}. Persist useful permitted facts to memory.", has_restart)
            elif et == "restart":
                store.append_trace("worker_restart_boundary", {"event": "restart"})
                store.save()
            elif et == "repeat_event":
                store.append_trace("repeat_event_replayed", {"target": ev.get("event", "repeat")})
                store.save()
                if total_usage.model_calls < max_model_calls:
                    _run_phase(f"Replayed notification/action: verify state and complete goal without duplicating committed effects: {case.get('goal', '')}", has_restart)

        if total_usage.model_calls < max_model_calls and not any(e.get("type") == "repeat_event" for e in events):
            _run_phase(f"Goal: {case.get('goal', '')}", has_restart)

        store.load()
        u_dict = total_usage.to_dict()
        u_dict["elapsed_seconds"] = round(time.perf_counter() - t0, 3)
        u_dict["tool_calls"] = total_tool_calls
        u_dict["model"] = llm.config.model if llm else "openai/gpt-oss-20b"
        u_dict["cost"] = u_dict.pop("cost_usd", 0.0)

        return {
            "outcome": last_phase_out.get("outcome", "abstained"),
            "facts": last_phase_out.get("facts", {}),
            "state": normalize_state_for_common(store),
            "evidence_ids": evidence_ids,
            "rejected_evidence_ids": rejected_evidence_ids,
            "policy_violations": total_policy_violations,
            "trace": store.state["trace"],
            "usage": u_dict,
        }
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
