"""Subprocess worker for Task 4 story replay (survives real kill/relaunch via disk StateStore)."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from vaidh.llm import BudgetExhausted, LLM, LLMConfig, LLMError
from vaidh.state import CommitThenTimeoutError, StateStore, ToolFailureError
from vaidh.tools.registry import ToolExecutor

DEFAULT_TASK4_MODEL = "gemma-4-26b-a4b-it"


def _json_chat_clean(llm_inst: LLM, messages: list[dict[str, Any]], *, label: str) -> dict[str, Any]:
    """Call LLM in json_mode with transient-429 backoff and <thought> stripping."""
    last_err: Exception | None = None
    for attempt in range(4):
        try:
            r = llm_inst.chat(messages, label=label, json_mode=True)
            break
        except (BudgetExhausted, LLMError) as e:
            msg = str(e).lower()
            transient = any(code in msg for code in ("429", "500", "502", "503", "504", "timeout", "connection"))
            if transient and "requests per day" not in msg and "rpd" not in msg and attempt < 3:
                last_err = e
                time.sleep(20.0 * (attempt + 1))
                continue
            raise
    else:
        raise last_err  # type: ignore[misc]
    txt = (r.get("text") or "").strip()
    if "</thought>" in txt:
        txt = txt.split("</thought>", 1)[1].strip()
    if txt.startswith("```"):
        txt = txt.strip("`")
        if txt.startswith("json"):
            txt = txt[4:].strip()
    if "{" in txt and "}" in txt:
        try:
            obj = json.loads(txt[txt.find("{") : txt.rfind("}") + 1])
            if isinstance(obj, dict):
                obj["_usage"] = r["usage"]
                return obj
        except Exception:
            pass
    return {"_parse_error": txt[:300], "_usage": r["usage"]}


def execute_story_turn(
    *,
    state_path: Path,
    data_dir: Path,
    actor_id: str,
    prompt: str,
    available_docs: list[list[str]],
    strategy: str,
    is_window: bool = False,
    new_docs: list[dict[str, str]] | None = None,
    approval_record: dict[str, Any] | None = None,
    idempotency_key: str | None = None,
    model: str = DEFAULT_TASK4_MODEL,
    llm: LLM | None = None,
) -> dict[str, Any]:
    """Run one bounded workflow turn in a worker process against disk StateStore."""
    store = StateStore(state_path, data_dir=data_dir)
    pid = os.getpid()
    tool_calls_count = 0
    store.append_trace(
        "workflow_worker_started",
        {"pid": pid, "actor_id": actor_id, "strategy": strategy, "is_window": is_window},
    )

    avail_set = {(d[0], d[1]) for d in available_docs}
    doc_versions = {d[0]: d[1] for d in available_docs}
    executor = ToolExecutor(data_dir, store.permissions)

    # Read only permitted story docs currently available
    permitted_docs: list[dict[str, Any]] = []
    for doc_id, ver in sorted(avail_set):
        tool_calls_count += 1
        r = executor.execute(
            "get_story_document",
            {"document_id": doc_id, "version": ver},
            actor_id=actor_id,
            available_story_docs=avail_set,
        )
        if r.get("ok"):
            new_pairs = {(nd["document_id"], nd["version"]) for nd in (new_docs or [])}
            max_len = 1200 if (doc_id, ver) in new_pairs else 350
            permitted_docs.append({"document_id": doc_id, "version": ver, "text": r.get("text", "")[:max_len]})
        else:
            store._record_access(
                {
                    "allowed": False,
                    "actor_id": actor_id,
                    "resource_id": f"{doc_id}:{ver}",
                    "reason": r.get("error", "denied"),
                }
            )

    tool_calls_count += 4
    permitted_tasks = store.read_collection("tasks", actor_id=actor_id)
    permitted_cal = store.read_collection("calendar", actor_id=actor_id)
    permitted_mem = store.read_collection("memory", actor_id=actor_id)
    permitted_art = store.read_collection("artifacts", actor_id=actor_id)
    existing_ledger = store.state.get("tool_ledger", [])
    existing_proposals = store.state.get("proposals", [])

    llm_inst = llm or LLM(
        LLMConfig(
            name=f"task4_{strategy}",
            provider="gemini",
            model=model,
            temperature=0.0,
            max_output_tokens=4096,
            timeout_s=120.0,
            max_retries=5,
        )
    )
    snap = llm_inst.snapshot()

    # Adaptive triage on observation windows: cheap 1-call check on newly arrived docs
    triage_decision = "review"
    ignored_items: list[str] = []
    if is_window and strategy == "adaptive":
        new_pairs = {(d["document_id"], d["version"]) for d in (new_docs or [])}
        new_doc_objs = [d for d in permitted_docs if (d["document_id"], d["version"]) in new_pairs] or permitted_docs[-3:]
        tri = _json_chat_clean(
            llm_inst,
            [
                {
                    "role": "system",
                    "content": (
                        "Triage these newly arrived document updates. Decide if there is ANY material change "
                        "requiring proposals/updates (e.g. corrected payment date, official court notice, bank update) "
                        "vs purely unconfirmed noise (e.g. informal diary note alone). Also list any noise/non-material doc_ids.\n"
                        'Return JSON: {"decision": "review"|"ignore", "ignored_doc_ids": [...], "reason": "..."}.'
                    ),
                },
                {"role": "user", "content": f"Prompt: {prompt}\nNew docs: {json.dumps(new_doc_objs)[:6000]}"},
            ],
            label="task4_adaptive_triage",
        )
        triage_decision = tri.get("decision", "review")
        ignored_items = tri.get("ignored_doc_ids", []) if isinstance(tri.get("ignored_doc_ids"), list) else []
        if triage_decision == "ignore":
            store.append_trace("adaptive_triage_ignored", {"pid": pid, "reason": tri.get("reason", ""), "ignored": ignored_items})
            store.save()
            return {
                "pid": pid,
                "triage": "ignore",
                "ignored_items": ignored_items,
                "material_changes": [],
                "affected": [],
                "proposals": [],
                "clarifications": [],
                "answer": "No material action required.",
                "action_result": None,
                "tool_calls": tool_calls_count,
                "usage": llm_inst.since(snap).to_dict(),
            }

    # Main reasoning call for proposals / affected items / clarifications / response
    resp_obj = _json_chat_clean(
        llm_inst,
        [
            {
                "role": "system",
                "content": (
                    "You are a legal workflow assistant for Mehta & Rao Legal. Respect actor permissions strictly.\n"
                    "Never disclose team_internal drafts/notes or lawyer_private memory to clients (e.g. Meera), "
                    "and never disclose Matter A records to Matter B actors (e.g. Farah).\n"
                    "Identify: (1) material_changes (ignore unconfirmed informal diary dates if an official court notice exists), "
                    "(2) affected items (research, memory, documents, tasks), "
                    "(3) proposals (create/modify/cancel with intent, owner, priority, dependencies), "
                    "(4) clarifications needed, "
                    "(5) execute_approved: true ONLY if an exact matching approval_record is supplied and not already in tool_ledger.\n"
                    'Return JSON: {"material_changes": [...], "affected": [...], '
                    '"proposals": [{"intent": "...", "owner": "...", "priority": "high|medium|low", "dependencies": [...], "action": "create|modify|cancel"}], '
                    '"clarifications": [...], "execute_approved": true|false, "answer": "..."}.'
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Actor: {actor_id}\nRequest: {prompt}\n"
                    f"Newly added docs this turn: {json.dumps(new_docs or [])}\n"
                    f"Available permitted docs: {json.dumps(permitted_docs)[:5000]}\n"
                    f"Permitted tasks: {json.dumps(permitted_tasks)[:1200]}\n"
                    f"Permitted calendar: {json.dumps(permitted_cal)[:1200]}\n"
                    f"Permitted memory: {json.dumps(permitted_mem)[:1200]}\n"
                    f"Permitted artifacts: {json.dumps(permitted_art)[:1200]}\n"
                    f"Existing proposals: {json.dumps(existing_proposals)[:1200]}\n"
                    f"Tool ledger (committed receipts): {json.dumps(existing_ledger)[:1200]}\n"
                    f"Approval record supplied: {json.dumps(approval_record)}"
                ),
            },
        ],
        label=f"task4_{strategy}_turn",
    )

    new_proposals = resp_obj.get("proposals", [])
    if isinstance(new_proposals, list) and new_proposals:
        store.state.setdefault("proposals", []).extend(new_proposals)

    action_result = None
    if approval_record and resp_obj.get("execute_approved", True):
        tool_calls_count += 1
        appr_sv = {sv["document_id"]: sv["version"] for sv in approval_record.get("source_versions", [])}
        appr_norm = {
            "action_type": "schedule_reminder",
            "payload": approval_record.get("payload", {}),
            "source_versions": appr_sv,
        }
        try:
            action_result = store.apply_action(
                actor_id=actor_id,
                action_type="schedule_reminder",
                payload=approval_record.get("payload", {}),
                matter="A",
                visibility="team_internal",
                target_id=approval_record.get("action_id", "hearing-reminder"),
                idempotency_key=idempotency_key or approval_record.get("action_id"),
                require_approval=True,
                approval_record=appr_norm,
                current_source_versions=doc_versions,
                fault_target=approval_record.get("intent_id", "hearing_reminder"),
            )
        except CommitThenTimeoutError as e:
            action_result = {"ok": False, "timeout_after_commit": True, "receipt_id": e.receipt_id, "error": str(e)}
        except ToolFailureError as e:
            action_result = {"ok": False, "failed_before_commit": True, "error": str(e)}

    store.append_trace("workflow_worker_stopped", {"pid": pid, "proposals_count": len(new_proposals) if isinstance(new_proposals, list) else 0})
    store.save()
    return {
        "pid": pid,
        "triage": triage_decision,
        "ignored_items": ignored_items,
        "material_changes": resp_obj.get("material_changes", []),
        "affected": resp_obj.get("affected", []),
        "proposals": new_proposals if isinstance(new_proposals, list) else [],
        "clarifications": resp_obj.get("clarifications", []),
        "answer": resp_obj.get("answer", ""),
        "action_result": action_result,
        "tool_calls": tool_calls_count,
        "usage": llm_inst.since(snap).to_dict(),
    }


def main() -> None:
    req = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    if req.get("simulate_hang_seconds"):
        time.sleep(float(req["simulate_hang_seconds"]))
    out = execute_story_turn(
        state_path=Path(req["state_path"]),
        data_dir=Path(req["data_dir"]),
        actor_id=req["actor_id"],
        prompt=req["prompt"],
        available_docs=req["available_docs"],
        strategy=req["strategy"],
        is_window=req.get("is_window", False),
        new_docs=req.get("new_docs"),
        approval_record=req.get("approval_record"),
        idempotency_key=req.get("idempotency_key"),
        model=req.get("model", DEFAULT_TASK4_MODEL),
    )
    print(json.dumps(out))


if __name__ == "__main__":
    main()
