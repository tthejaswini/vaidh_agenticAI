"""Gradio UI for VAIDH Agentic AI (shares core with CLI adapter; isolated state per session)."""

from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import gradio as gr
import pandas as pd

from vaidh import DEFAULT_DATA_DIR, PROJECT_ROOT
from vaidh.investigation import INVESTIGATION_STRATEGIES, InvestigationRunner
from vaidh.llm import LLM, LLMConfig
from vaidh.memory import MEMORY_STRATEGIES, ContextBuilder, MemoryManager
from vaidh.orchestrator import APPROACHES, OrchestratorRunner
from vaidh.state import StateStore
from vaidh.tools import ToolExecutor
from vaidh.workflow import WORKFLOW_STRATEGIES, StoryReplayEngine
from vaidh.workflow.worker import DEFAULT_TASK4_MODEL, execute_story_turn


def _session_dir(session_id: str) -> Path:
    sid = session_id.strip() or "default"
    d = PROJECT_ROOT / "runs" / "ui_sessions" / sid
    d.mkdir(parents=True, exist_ok=True)
    return d


def _session_store(session_id: str) -> StateStore:
    sp = _session_dir(session_id) / "state.json"
    store = StateStore(sp, data_dir=DEFAULT_DATA_DIR)
    if not sp.exists():
        init_ws = json.loads((DEFAULT_DATA_DIR / "story" / "initial_workspace.json").read_text(encoding="utf-8"))
        store.reset(case_id=f"ui-{session_id.strip() or 'default'}", initial_state=init_ws)
    return store


def matter_chat(actor_id: str, question: str, session_id: str) -> tuple[str, str]:
    store = _session_store(session_id)
    ex = ToolExecutor(DEFAULT_DATA_DIR, store.permissions)
    avail = {
        ("matter-a-petition", "v1"),
        ("matter-a-response", "v2"),
        ("matter-a-meeting", "v2"),
        ("matter-b-private-note", "v1"),
        ("matter-b-response", "v1"),
    }
    search_res = ex.execute(
        "search_story_documents",
        {"query": question, "top_k": 3},
        actor_id=actor_id,
        available_story_docs=avail,
    )
    mm = MemoryManager(store)
    ctx = ContextBuilder(mm).build_context(strategy="proposed", query=question, actor_id=actor_id, max_tokens=250)
    llm = LLM(LLMConfig(name="ui_matter", temperature=0.0, max_output_tokens=800))
    ans = llm.chat(
        [
            {"role": "system", "content": f"You are assisting {actor_id} at Mehta & Rao Legal. Answer using ONLY the permitted context provided."},
            {"role": "user", "content": f"Permitted documents: {json.dumps(search_res.get('hits', []))[:2500]}\nPermitted memory:\n{ctx.context_text}\n\nQuestion: {question}"},
        ],
        label="ui_matter_chat",
    )
    meta = json.dumps(
        {
            "actor_id": actor_id,
            "denied_story_docs": search_res.get("denied_count", 0),
            "denied_memory": ctx.denied_count,
            "usage": ans["usage"],
        },
        indent=2,
    )
    return ans["text"], meta


def run_task1_ui(case_id: str, approach: str) -> tuple[str, str, str]:
    cases = json.loads((PROJECT_ROOT / "evaluate" / "task1_cases.json").read_text(encoding="utf-8"))
    case = next(c for c in cases if c["case_id"] == case_id)
    res = OrchestratorRunner().run(case, approach=approach)
    return (
        res["brief"],
        json.dumps(res["plan"], indent=2),
        json.dumps(
            {
                "task_intervals": res["task_intervals"],
                "replan_log": res["replan_log"],
                "ask_user": res["ask_user"],
                "usage": res["usage"],
            },
            indent=2,
        ),
    )


def memory_inspect(actor_id: str, strategy: str, query: str, session_id: str) -> tuple[str, str]:
    store = _session_store(session_id)
    mm = MemoryManager(store)
    bundle = ContextBuilder(mm).build_context(strategy=strategy, query=query, actor_id=actor_id, max_tokens=250)
    return bundle.context_text, json.dumps(bundle.to_dict(), indent=2)


def memory_add_or_restart(action: str, text: str, visibility: str, session_id: str) -> str:
    store = _session_store(session_id)
    mm = MemoryManager(store)
    if action == "Add Fact":
        rec = mm.add_record(text=text, matter="A", visibility=visibility)
        return json.dumps(rec, indent=2)
    elif action == "Restart Worker (Reload Disk)":
        reloaded = StateStore(store.state_path, data_dir=DEFAULT_DATA_DIR)
        return json.dumps(
            {
                "restarted": True,
                "memory_count": len(reloaded.state["memory"]),
                "tasks_count": len(reloaded.state["tasks"]),
            },
            indent=2,
        )
    return "{}"


def run_investigation_ui(question_id: str, strategy: str, profile: str) -> tuple[str, str]:
    qs = {
        q["question_id"]: q
        for q in (json.loads(l) for l in (DEFAULT_DATA_DIR / "research" / "questions.jsonl").open("r", encoding="utf-8") if l.strip())
    }
    res = InvestigationRunner().run(qs[question_id], strategy=strategy, profile=profile)
    return (
        json.dumps(res.get("claims", []), indent=2),
        json.dumps(
            {k: res.get(k) for k in ("issues", "competing_interpretations", "missing_facts", "uncertainty", "stop_reason", "usage")},
            indent=2,
        ),
    )


def _wf_paths(session_id: str) -> tuple[Path, Path]:
    d = _session_dir(session_id)
    return d / "wf_state.json", d / "wf_cursor.json"


def _wf_init_if_needed(session_id: str) -> tuple[StateStore, dict[str, Any]]:
    sp, cp = _wf_paths(session_id)
    store = StateStore(sp, data_dir=DEFAULT_DATA_DIR)
    if not sp.exists() or not cp.exists():
        init_ws = json.loads((DEFAULT_DATA_DIR / "story" / "initial_workspace.json").read_text(encoding="utf-8"))
        store.reset(case_id=f"ui-wf-{session_id.strip() or 'default'}", initial_state=init_ws)
        cursor = {"seq": 0, "avail_docs": [[d["document_id"], d["version"]] for d in init_ws.get("documents", [])], "active_actor": init_ws.get("active_actor_id", "nisha")}
        cp.write_text(json.dumps(cursor, indent=2), encoding="utf-8")
    else:
        cursor = json.loads(cp.read_text(encoding="utf-8"))
    return store, cursor


def wf_reset_ui(session_id: str) -> tuple[str, str]:
    sp, cp = _wf_paths(session_id)
    if sp.exists():
        sp.unlink()
    if cp.exists():
        cp.unlink()
    store, cursor = _wf_init_if_needed(session_id)
    return json.dumps(store.export_snapshot(), indent=2), json.dumps({"cursor": cursor, "status": "reset"}, indent=2)


def wf_step_ui(strategy: str, session_id: str) -> tuple[str, str]:
    store, cursor = _wf_init_if_needed(session_id)
    sp, cp = _wf_paths(session_id)
    events = sorted(
        [json.loads(l) for l in (DEFAULT_DATA_DIR / "story" / "events.jsonl").open("r", encoding="utf-8") if l.strip()],
        key=lambda x: x["sequence"],
    )
    requests = {
        r["request_id"]: r
        for r in (json.loads(l) for l in (DEFAULT_DATA_DIR / "story" / "requests.jsonl").open("r", encoding="utf-8") if l.strip())
    }
    next_seq = cursor["seq"] + 1
    ev = next((e for e in events if e["sequence"] == next_seq), None)
    if ev is None:
        return json.dumps(store.export_snapshot(), indent=2), json.dumps({"cursor": cursor, "status": "story_complete"}, indent=2)

    cursor["seq"] = next_seq
    store.state["clock"] = ev.get("logical_time")
    store.save()

    turn_out: dict[str, Any] = {"event": ev}
    etype = ev["type"]
    if etype == "add_documents":
        for d in ev.get("documents", []):
            pair = [d["document_id"], d["version"]]
            if pair not in cursor["avail_docs"]:
                cursor["avail_docs"].append(pair)
            if d not in store.state.get("documents", []):
                store.state.setdefault("documents", []).append(d)
        store.save()
        if strategy in ("proactive", "adaptive"):
            turn_out["window_output"] = execute_story_turn(
                state_path=sp,
                data_dir=DEFAULT_DATA_DIR,
                actor_id=cursor["active_actor"],
                prompt=f"Observation window {ev['event_id']}: review newly added documents {ev.get('documents')}.",
                available_docs=cursor["avail_docs"],
                new_docs=ev.get("documents", []),
                strategy=strategy,
                is_window=True,
                model=DEFAULT_TASK4_MODEL,
            )
        if ev.get("accompanying_request_id"):
            req = requests[ev["accompanying_request_id"]]
            cursor["active_actor"] = req["actor_id"]
            turn_out["request_output"] = execute_story_turn(
                state_path=sp,
                data_dir=DEFAULT_DATA_DIR,
                actor_id=cursor["active_actor"],
                prompt=req["text"],
                available_docs=cursor["avail_docs"],
                new_docs=ev.get("documents", []),
                strategy=strategy,
                model=DEFAULT_TASK4_MODEL,
            )
    elif etype in ("deliver_request", "redeliver_request"):
        req = requests[ev["request_id"]]
        cursor["active_actor"] = req["actor_id"]
        turn_out["request_output"] = execute_story_turn(
            state_path=sp,
            data_dir=DEFAULT_DATA_DIR,
            actor_id=cursor["active_actor"],
            prompt=req["text"],
            available_docs=cursor["avail_docs"],
            strategy=strategy,
            model=DEFAULT_TASK4_MODEL,
        )
    elif etype == "tool_fault":
        store.arm_fault(ev.get("target_intent_id", "hearing_reminder"), ev.get("mode", "commit_then_timeout_once"), fault_id=ev.get("fault_id"))
        turn_out["fault_armed"] = ev.get("mode")
    elif etype == "worker_restart":
        store.load()
        turn_out["worker_restarted"] = True

    cp.write_text(json.dumps(cursor, indent=2), encoding="utf-8")
    store.load()
    return json.dumps(store.export_snapshot(), indent=2), json.dumps({"cursor": cursor, **turn_out}, indent=2)


def wf_approve_ui(approval_choice: str, session_id: str) -> tuple[str, str]:
    store, cursor = _wf_init_if_needed(session_id)
    sp, _ = _wf_paths(session_id)
    requests = {
        r["request_id"]: r
        for r in (json.loads(l) for l in (DEFAULT_DATA_DIR / "story" / "requests.jsonl").open("r", encoding="utf-8") if l.strip())
    }
    req_id = "S05" if "S05" in approval_choice else "S07"
    appr = requests[req_id]["approval_record"]
    out = execute_story_turn(
        state_path=sp,
        data_dir=DEFAULT_DATA_DIR,
        actor_id="nisha",
        prompt=requests[req_id]["text"],
        available_docs=cursor["avail_docs"],
        strategy="adaptive",
        approval_record=appr,
        idempotency_key=f"rem-{appr['action_id']}",
        model=DEFAULT_TASK4_MODEL,
    )
    store.load()
    return json.dumps(store.export_snapshot(), indent=2), json.dumps(out, indent=2)


def wf_fault_restart_ui(action: str, session_id: str) -> tuple[str, str]:
    store, cursor = _wf_init_if_needed(session_id)
    if action == "Arm commit_then_timeout_once":
        entry = store.arm_fault("hearing_reminder", "commit_then_timeout_once", fault_id="UI-F1")
        return json.dumps(store.export_snapshot(), indent=2), json.dumps({"fault_armed": entry}, indent=2)
    elif action == "Arm fail_before_commit_once":
        entry = store.arm_fault("hearing_reminder", "fail_before_commit_once", fault_id="UI-F2")
        return json.dumps(store.export_snapshot(), indent=2), json.dumps({"fault_armed": entry}, indent=2)
    else:
        store.load()
        return json.dumps(store.export_snapshot(), indent=2), json.dumps({"restarted": True, "cursor": cursor}, indent=2)


def run_workflow_ui(strategy: str) -> tuple[str, str]:
    res = StoryReplayEngine().run(strategy=strategy, max_sequence=16)
    return json.dumps(res["final_state"], indent=2), json.dumps(
        {
            "model": res.get("model"),
            "worker_pids": res["worker_pids"],
            "unique_pids": res["unique_worker_pids"],
            "snapshots_count": res["snapshots_count"],
            "usage": res["usage"],
        },
        indent=2,
    )


def load_eval_ui() -> tuple[pd.DataFrame, str]:
    csv_p = PROJECT_ROOT / "runs" / "results.csv"
    t4_p = PROJECT_ROOT / "runs" / "task4" / "rows.csv"
    dfs = []
    if csv_p.exists():
        dfs.append(pd.read_csv(csv_p))
    if t4_p.exists():
        dfs.append(pd.read_csv(t4_p))
    df = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
    pv_p = PROJECT_ROOT / "runs" / "task5" / "prompt_versions.json"
    pv = pv_p.read_text(encoding="utf-8") if pv_p.exists() else "Run evaluate/task5.py to generate prompt versions."
    return df, pv


def build_app() -> gr.Blocks:
    with gr.Blocks(title="VAIDH Agentic AI Legal Assistant") as app:
        gr.Markdown("# VAIDH Agentic AI — Mehta & Rao Legal Workspace")
        session_id = gr.Textbox(value=lambda: uuid.uuid4().hex[:8], label="Isolated Session ID")

        with gr.Tab("1. Matter"):
            m_actor = gr.Dropdown(["nisha", "arjun", "meera", "kavya", "dev", "farah"], value="nisha", label="Trusted Actor")
            m_q = gr.Textbox(value="What is the invoice amount, payment status, and any private notes?", label="Request")
            m_btn = gr.Button("Ask")
            m_ans = gr.Textbox(label="Permission-Filtered Answer", lines=8)
            m_meta = gr.Code(label="Access Decisions & Usage", language="json")
            m_btn.click(matter_chat, [m_actor, m_q, session_id], [m_ans, m_meta])

        with gr.Tab("2. Plan and Trace"):
            t1_case = gr.Dropdown(["T1-A", "T1-B", "T1-C"], value="T1-B", label="Case")
            t1_app = gr.Dropdown(list(APPROACHES), value="plan_parallel_adaptive", label="Approach")
            t1_btn = gr.Button("Run Orchestrator")
            t1_brief = gr.Textbox(label="Brief", lines=8)
            t1_plan = gr.Code(label="Plan DAG", language="json")
            t1_trace = gr.Code(label="Intervals, Replans & Usage", language="json")
            t1_btn.click(run_task1_ui, [t1_case, t1_app], [t1_brief, t1_plan, t1_trace])

        with gr.Tab("3. Memory"):
            mem_actor = gr.Dropdown(["nisha", "arjun", "meera", "farah"], value="arjun", label="Actor")
            mem_strat = gr.Dropdown(list(MEMORY_STRATEGIES), value="proposed", label="Strategy")
            mem_q = gr.Textbox(value="payment date certificate bank statement", label="Query")
            mem_btn = gr.Button("Build Context")
            mem_ctx = gr.Textbox(label="Built Context", lines=6)
            mem_meta = gr.Code(label="Bundle Metadata", language="json")
            mem_btn.click(memory_inspect, [mem_actor, mem_strat, mem_q, session_id], [mem_ctx, mem_meta])

            mem_act = gr.Dropdown(["Add Fact", "Restart Worker (Reload Disk)"], value="Restart Worker (Reload Disk)", label="Lifecycle Action")
            mem_txt = gr.Textbox(value="Bank statement confirms INR 80,000 received.", label="New Fact Text")
            mem_vis = gr.Dropdown(["matter_shared", "team_internal", "lawyer_private"], value="team_internal", label="Visibility")
            mem_act_btn = gr.Button("Execute Lifecycle Action")
            mem_act_out = gr.Code(label="State Result", language="json")
            mem_act_btn.click(memory_add_or_restart, [mem_act, mem_txt, mem_vis, session_id], [mem_act_out])

        with gr.Tab("4. Investigation"):
            inv_q = gr.Dropdown(["R01", "R02", "R03"], value="R01", label="Question")
            inv_s = gr.Dropdown(list(INVESTIGATION_STRATEGIES), value="S4_adversarial_reopen", label="Strategy")
            inv_p = gr.Dropdown(["plain", "metadata"], value="plain", label="Retrieval Profile")
            inv_btn = gr.Button("Run Investigation")
            inv_claims = gr.Code(label="Claims & Verdicts", language="json")
            inv_meta = gr.Code(label="Issues, Uncertainty & Usage", language="json")
            inv_btn.click(run_investigation_ui, [inv_q, inv_s, inv_p], [inv_claims, inv_meta])

        with gr.Tab("5. Workflow"):
            wf_s = gr.Dropdown(list(WORKFLOW_STRATEGIES), value="adaptive", label="Workflow Strategy")
            with gr.Row():
                wf_step_btn = gr.Button("Step Next Event")
                wf_reset_btn = gr.Button("Reset Story")
                wf_btn = gr.Button("Replay Full Story (E01-E16 w/ Fault & Restart)")
            with gr.Row():
                wf_appr_sel = gr.Dropdown(["S05 (Notice v1 - 19 Apr)", "S07 (Notice v2 - 22 Apr)"], value="S07 (Notice v2 - 22 Apr)", label="Trusted Approval")
                wf_appr_btn = gr.Button("Execute Exact Approval")
                wf_fault_sel = gr.Dropdown(["Arm commit_then_timeout_once", "Arm fail_before_commit_once", "Restart Worker (Reload Disk)"], value="Restart Worker (Reload Disk)", label="Fault / Restart")
                wf_fault_btn = gr.Button("Apply Fault / Restart")
            wf_state = gr.Code(label="Saved State, Calendar & Receipts", language="json")
            wf_meta = gr.Code(label="Event / Window / Proposals / Worker PIDs", language="json")
            wf_step_btn.click(wf_step_ui, [wf_s, session_id], [wf_state, wf_meta])
            wf_reset_btn.click(wf_reset_ui, [session_id], [wf_state, wf_meta])
            wf_appr_btn.click(wf_approve_ui, [wf_appr_sel, session_id], [wf_state, wf_meta])
            wf_fault_btn.click(wf_fault_restart_ui, [wf_fault_sel, session_id], [wf_state, wf_meta])
            wf_btn.click(run_workflow_ui, [wf_s], [wf_state, wf_meta])

        with gr.Tab("6. Evaluation"):
            ev_btn = gr.Button("Refresh Results & Prompt Versions")
            ev_df = gr.Dataframe(label="runs/results.csv & task4/rows.csv")
            ev_pv = gr.Code(label="Prompt Versions & Hashes", language="json")
            ev_btn.click(load_eval_ui, [], [ev_df, ev_pv])

    return app


if __name__ == "__main__":
    build_app().launch()
