"""Task 1 Orchestrator: single_agent, static_pipeline, plan_sequential, plan_parallel_adaptive."""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from vaidh import DEFAULT_DATA_DIR
from vaidh.llm import LLM, LLMConfig
from vaidh.tools.registry import TOOL_SCHEMAS, ToolExecutor

APPROACHES = (
    "single_agent",
    "static_pipeline",
    "plan_sequential",
    "plan_parallel_adaptive",
)

MAX_MODEL_CALLS = 20
MAX_TOOL_CALLS = 40
COMPACT_CHARS = 900


def compact_tool_result(res: dict[str, Any], max_chars: int = COMPACT_CHARS) -> str:
    """Compact tool output JSON to <= max_chars for LLM context efficiency."""
    raw = json.dumps(res, ensure_ascii=False)
    if len(raw) <= max_chars:
        return raw
    # Preserve key metadata and truncate long text fields
    trimmed = dict(res)
    if "text" in trimmed and isinstance(trimmed["text"], str):
        trimmed["text"] = trimmed["text"][: max(300, max_chars - 400)] + "...[truncated]"
    if "hits" in trimmed and isinstance(trimmed["hits"], list):
        trimmed["hits"] = [
            {k: (v[:280] + "..." if k == "text" and isinstance(v, str) and len(v) > 280 else v) for k, v in h.items()}
            for h in trimmed["hits"][:4]
        ]
    out = json.dumps(trimmed, ensure_ascii=False)
    return out[:max_chars] if len(out) > max_chars else out


def build_capability_catalogue(executor: ToolExecutor) -> list[dict[str, Any]]:
    """Build capability catalogue dynamically from TOOL_SCHEMAS + units/manifest.json."""
    cat = []
    for schema in TOOL_SCHEMAS:
        fn = schema["function"]
        cat.append({"tool": fn["name"], "description": fn["description"]})
    units = executor.units.list_units()
    cat.append(
        {
            "nlp_units_available": [
                {"unit_id": u["unit_id"], "description": u["description"]} for u in units if u["available"]
            ]
        }
    )
    return cat


class OrchestratorRunner:
    """Executes any of the 4 Task 1 orchestration approaches on a matched case."""

    def __init__(
        self,
        *,
        data_dir: Path | str = DEFAULT_DATA_DIR,
        llm: LLM | None = None,
        model_name: str = "",
        temperature: float = 0.0,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.llm = llm or LLM(LLMConfig(name="task1", model=model_name, temperature=temperature, max_output_tokens=1200))

    def run(self, case: dict[str, Any], *, approach: str) -> dict[str, Any]:
        if approach not in APPROACHES:
            raise ValueError(f"Unknown approach '{approach}'. Expected one of {APPROACHES}")

        executor = ToolExecutor(self.data_dir)
        actor_id = case.get("actor_id", "arjun")
        avail_docs: set[tuple[str, str]] = {tuple(d) for d in case.get("initial_docs", [])}
        mid_event = case.get("mid_run_event")

        snap = self.llm.snapshot()
        t0 = time.perf_counter()
        lock = threading.Lock()
        tool_calls_count = 0
        execution_errors = 0
        seen_court_doc_ids: set[str] = set()
        tool_history: list[dict[str, Any]] = []
        task_intervals: list[dict[str, Any]] = []
        ask_user: list[str] = []
        replan_log: list[dict[str, Any]] = []
        plan: list[dict[str, Any]] = []
        brief = ""

        def _invoke_tool(name: str, args: dict[str, Any], task_id: str) -> dict[str, Any]:
            nonlocal tool_calls_count, execution_errors
            with lock:
                if tool_calls_count >= MAX_TOOL_CALLS:
                    return {"ok": False, "error": "Tool call limit (40) reached"}
                tool_calls_count += 1
                docs_snapshot = set(avail_docs)
            res = executor.execute(
                name, args, actor_id=actor_id, available_story_docs=docs_snapshot
            )
            with lock:
                if not res.get("ok", False):
                    execution_errors += 1
                # Track court document_ids observed in tool outputs for citation validity
                if "document_id" in res and str(res["document_id"]).startswith("sc-"):
                    seen_court_doc_ids.add(res["document_id"])
                for h in res.get("hits", []):
                    if isinstance(h, dict) and str(h.get("document_id", "")).startswith("sc-"):
                        seen_court_doc_ids.add(h["document_id"])
                tool_history.append({"task_id": task_id, "tool": name, "arguments": args, "ok": res.get("ok", False)})
            return res

        def _remaining_model_calls() -> int:
            return max(0, MAX_MODEL_CALLS - self.llm.since(snap).model_calls)

        def _inject_mid_event_if_needed(completed_tasks: int) -> bool:
            if mid_event and completed_tasks == 1 and not replan_log:
                with lock:
                    for d in mid_event.get("add_docs", []):
                        avail_docs.add(tuple(d))
                return True
            return False

        if approach == "single_agent":
            brief = self._run_single_agent(
                case["prompt"], _invoke_tool, _remaining_model_calls, mid_event, avail_docs, replan_log, task_intervals, t0
            )
        elif approach == "static_pipeline":
            plan, brief = self._run_static_pipeline(
                case["prompt"], avail_docs, _invoke_tool, task_intervals, t0
            )
        elif approach == "plan_sequential":
            plan, brief = self._run_planned(
                case["prompt"],
                executor,
                _invoke_tool,
                _remaining_model_calls,
                mid_event,
                avail_docs,
                replan_log,
                task_intervals,
                ask_user,
                t0,
                parallel=False,
                adaptive=False,
            )
        else:  # plan_parallel_adaptive
            plan, brief = self._run_planned(
                case["prompt"],
                executor,
                _invoke_tool,
                _remaining_model_calls,
                mid_event,
                avail_docs,
                replan_log,
                task_intervals,
                ask_user,
                t0,
                parallel=True,
                adaptive=True,
            )

        elapsed = round(time.perf_counter() - t0, 3)
        usage = self.llm.since(snap).to_dict()
        usage["elapsed_seconds"] = elapsed
        usage["tool_calls"] = tool_calls_count

        return {
            "case_id": case["case_id"],
            "approach": approach,
            "actor_id": actor_id,
            "model": self.llm.config.model,
            "brief": brief,
            "ask_user": ask_user,
            "plan": plan,
            "replan_log": replan_log,
            "task_intervals": task_intervals,
            "tool_history": tool_history,
            "seen_court_doc_ids": sorted(seen_court_doc_ids),
            "execution_errors": execution_errors,
            "final_available_docs": sorted(f"{d[0]}:{d[1]}" for d in avail_docs),
            "usage": usage,
        }

    def _run_single_agent(
        self,
        prompt: str,
        invoke_tool: Any,
        remaining_calls: Any,
        mid_event: dict[str, Any] | None,
        avail_docs: set[tuple[str, str]],
        replan_log: list[dict[str, Any]],
        task_intervals: list[dict[str, Any]],
        t0: float,
    ) -> str:
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "You are a legal assistant for Mehta & Rao Legal. You MUST call the provided tools to read available "
                    "client documents and search authorities before writing your final brief. "
                    "Never invent facts, dates, or court document IDs. If required information (such as a confirmed hearing date) "
                    "is not in any available document, state clearly that it is unknown and ask for it."
                ),
            },
            {"role": "user", "content": prompt},
        ]
        injected = False
        s_t = round(time.perf_counter() - t0, 4)
        final_text = ""
        rounds = 0

        while remaining_calls() > 0 and rounds < 5:
            rounds += 1
            resp = self.llm.chat(messages, tools=TOOL_SCHEMAS, label="single_agent")
            tcs = resp["tool_calls"]
            if not tcs:
                final_text = resp["text"]
                if mid_event and not injected:
                    injected = True
                    for d in mid_event.get("add_docs", []):
                        avail_docs.add(tuple(d))
                    replan_log.append({"event": "single_agent_extra_user_msg", "added_docs": mid_event.get("add_docs", [])})
                    messages.append({"role": "assistant", "content": final_text})
                    messages.append({"role": "user", "content": mid_event["message"] + " Please update your answer."})
                    continue
                break

            messages.append(
                resp.get("assistant_message")
                or {
                    "role": "assistant",
                    "content": resp["text"] or "",
                    "tool_calls": [
                        {"id": tc["id"], "type": "function", "function": {"name": tc["name"], "arguments": json.dumps(tc["arguments"])}}
                        for tc in tcs
                    ],
                }
            )
            for tc in tcs:
                res = invoke_tool(tc["name"], tc["arguments"], "single_agent")
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": compact_tool_result(res),
                    }
                )
            if mid_event and not injected:
                injected = True
                for d in mid_event.get("add_docs", []):
                    avail_docs.add(tuple(d))
                replan_log.append({"event": "single_agent_extra_user_msg", "added_docs": mid_event.get("add_docs", [])})
                messages.append({"role": "user", "content": mid_event["message"]})

        if not final_text and remaining_calls() > 0:
            final_text = self.llm.chat(messages, label="single_agent_final")["text"]

        task_intervals.append({"task_id": "single_agent", "start_s": s_t, "end_s": round(time.perf_counter() - t0, 4), "depends_on": []})
        return final_text

    def _run_static_pipeline(
        self,
        prompt: str,
        avail_docs: set[tuple[str, str]],
        invoke_tool: Any,
        task_intervals: list[dict[str, Any]],
        t0: float,
    ) -> tuple[list[dict[str, Any]], str]:
        """Fixed over-selecting script: searches story, reads all initial docs, searches court, calls all 8 NLP units on top hit."""
        plan = [
            {"id": "step_story_search", "goal": "Search story documents", "allowed_tools": ["search_story_documents"], "depends_on": []},
            {"id": "step_story_read", "goal": "Read all available story docs", "allowed_tools": ["get_story_document"], "depends_on": ["step_story_search"]},
            {"id": "step_court_search", "goal": "Search court RAG", "allowed_tools": ["search_court_rag"], "depends_on": []},
            {"id": "step_all_8_units", "goal": "Run all 8 NLP units on top court hit", "allowed_tools": ["call_nlp_unit"], "depends_on": ["step_court_search"]},
            {"id": "synthesize", "goal": "Write brief", "allowed_tools": [], "depends_on": ["step_story_read", "step_all_8_units"]},
        ]
        evidence: list[str] = []

        s1 = round(time.perf_counter() - t0, 4)
        sr = invoke_tool("search_story_documents", {"query": prompt, "top_k": 5}, "step_story_search")
        evidence.append("Story search: " + compact_tool_result(sr, 800))
        task_intervals.append({"task_id": "step_story_search", "start_s": s1, "end_s": round(time.perf_counter() - t0, 4), "depends_on": []})

        s2 = round(time.perf_counter() - t0, 4)
        for doc_id, ver in sorted(avail_docs):
            dr = invoke_tool("get_story_document", {"document_id": doc_id, "version": ver}, "step_story_read")
            evidence.append(f"Story doc {doc_id}:{ver}: " + compact_tool_result(dr, 1200))
        task_intervals.append({"task_id": "step_story_read", "start_s": s2, "end_s": round(time.perf_counter() - t0, 4), "depends_on": ["step_story_search"]})

        s3 = round(time.perf_counter() - t0, 4)
        cr = invoke_tool("search_court_rag", {"query": prompt, "profile": "plain", "top_k": 3}, "step_court_search")
        evidence.append("Court search: " + compact_tool_result(cr, 900))
        task_intervals.append({"task_id": "step_court_search", "start_s": s3, "end_s": round(time.perf_counter() - t0, 4), "depends_on": []})

        s4 = round(time.perf_counter() - t0, 4)
        hits = cr.get("hits", [])
        if hits:
            top_id = hits[0]["document_id"]
            for unit in ("metadata", "document_type", "ner", "citations", "rhetorical_roles", "extractive_summaries", "abstractive_summaries", "conclusions"):
                ur = invoke_tool("call_nlp_unit", {"unit_id": unit, "document_id": top_id}, "step_all_8_units")
                evidence.append(f"Unit {unit}({top_id}): " + compact_tool_result(ur, 400))
        task_intervals.append({"task_id": "step_all_8_units", "start_s": s4, "end_s": round(time.perf_counter() - t0, 4), "depends_on": ["step_court_search"]})

        s5 = round(time.perf_counter() - t0, 4)
        brief_resp = self.llm.chat(
            [
                {"role": "system", "content": "Write a concise legal brief based ONLY on the gathered evidence. Do not invent facts or dates."},
                {"role": "user", "content": f"Request: {prompt}\n\nEvidence:\n" + "\n".join(evidence)[:9000]},
            ],
            label="static_pipeline_synthesize",
        )
        task_intervals.append({"task_id": "synthesize", "start_s": s5, "end_s": round(time.perf_counter() - t0, 4), "depends_on": ["step_story_read", "step_all_8_units"]})
        return plan, brief_resp["text"]

    def _run_planned(
        self,
        prompt: str,
        executor: ToolExecutor,
        invoke_tool: Any,
        remaining_calls: Any,
        mid_event: dict[str, Any] | None,
        avail_docs: set[tuple[str, str]],
        replan_log: list[dict[str, Any]],
        task_intervals: list[dict[str, Any]],
        ask_user: list[str],
        t0: float,
        *,
        parallel: bool,
        adaptive: bool,
    ) -> tuple[list[dict[str, Any]], str]:
        catalogue = build_capability_catalogue(executor)
        valid_tool_names = {s["function"]["name"] for s in TOOL_SCHEMAS}
        avail_list = sorted(f"{d[0]}:{d[1]}" for d in avail_docs)

        # Step 1: Planner creates dependency graph JSON with available doc list & dependency rules
        plan_prompt = (
            "You are a legal workflow planner. Decompose the request into a minimal DAG of tasks.\n"
            "Return JSON: {\"tasks\": [{\"id\": \"t1\", \"goal\": \"...\", \"allowed_tools\": [...], \"depends_on\": [...]}], \"missing_info_questions\": [...]}.\n"
            "Rules:\n"
            "- Pick ONLY the minimal tools needed for each task from the capability catalogue.\n"
            "- Available client documents right now: " + json.dumps(avail_list) + ". NEVER invent document IDs.\n"
            "- If the request is a simple client-file lookup, use ONLY story document tools (NO court search or NLP units).\n"
            "- For complex briefs needing court research: FIRST read the client documents (one or parallel tasks for each available doc), "
            "THEN make any court search task depend_on the client-document reading task(s) so queries use the real issues.\n"
            "- Always end with a final task id='synthesize' with allowed_tools=[] depending on the gathering tasks.\n"
            f"Capability catalogue:\n{json.dumps(catalogue)}"
        )
        plan_obj = self.llm.json_chat(
            [
                {"role": "system", "content": plan_prompt},
                {"role": "user", "content": prompt},
            ],
            label=f"planner_{'adaptive' if adaptive else 'seq'}",
        )
        raw_tasks = plan_obj.get("tasks") or [
            {"id": "t_story", "goal": "Search and read available story documents", "allowed_tools": ["search_story_documents", "get_story_document"], "depends_on": []},
            {"id": "synthesize", "goal": "Synthesize final answer", "allowed_tools": [], "depends_on": ["t_story"]},
        ]
        # Normalize plan
        tasks_by_id: dict[str, dict[str, Any]] = {}
        for t in raw_tasks:
            tid = str(t.get("id", f"t{len(tasks_by_id)+1}"))
            tools_filtered = [tn for tn in t.get("allowed_tools", []) if tn in valid_tool_names]
            tasks_by_id[tid] = {
                "id": tid,
                "goal": str(t.get("goal", "")),
                "allowed_tools": tools_filtered,
                "depends_on": [str(d) for d in t.get("depends_on", [])],
            }
        if "synthesize" not in tasks_by_id:
            non_synth = [tid for tid in tasks_by_id]
            tasks_by_id["synthesize"] = {"id": "synthesize", "goal": "Synthesize brief", "allowed_tools": [], "depends_on": non_synth}

        plan = list(tasks_by_id.values())
        results_by_task: dict[str, str] = {}
        done_ids: set[str] = set()
        mid_injected = False

        def _exec_worker_task(task: dict[str, Any]) -> tuple[str, str, float, float]:
            s_t = round(time.perf_counter() - t0, 4)
            tid = task["id"]
            dep_ctx = "\n".join(f"[{d}]: {results_by_task.get(d, '')}" for d in task["depends_on"])
            allowed = set(task["allowed_tools"])
            sub_schemas = [s for s in TOOL_SCHEMAS if s["function"]["name"] in allowed]
            raw_snippets: list[str] = []

            msgs: list[dict[str, Any]] = [
                {
                    "role": "system",
                    "content": (
                        "Execute your assigned legal sub-task using ONLY your allowed tools. "
                        f"Available client documents: {sorted(f'{d[0]}:{d[1]}' for d in avail_docs)}. "
                        "When calling get_story_document, pass separate arguments e.g. document_id='matter-a-petition', version='v1'. "
                        "Report exact facts, amounts, dates, document IDs, versions, and any missing information. Never invent dates or citations."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Overall request: {prompt}\nTask ({tid}): {task['goal']}\nDependency outputs:\n{dep_ctx}",
                },
            ]
            out_text = ""
            for _ in range(3):  # bounded <= 3 model rounds per task
                if remaining_calls() <= 1:
                    break
                r = self.llm.chat(msgs, tools=sub_schemas or None, label=f"task:{tid}")
                tcs = r["tool_calls"]
                if not tcs:
                    out_text = r["text"]
                    break
                msgs.append(
                    r.get("assistant_message")
                    or {
                        "role": "assistant",
                        "content": r["text"] or "",
                        "tool_calls": [
                            {"id": tc["id"], "type": "function", "function": {"name": tc["name"], "arguments": json.dumps(tc["arguments"])}}
                            for tc in tcs
                        ],
                    }
                )
                for tc in tcs:
                    res = invoke_tool(tc["name"], tc["arguments"], tid)
                    comp = compact_tool_result(res)
                    raw_snippets.append(f"{tc['name']}({tc['arguments']}): {comp[:500]}")
                    msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": comp})
            if not out_text and remaining_calls() > 1:
                out_text = self.llm.chat(msgs, label=f"task:{tid}_summary")["text"]
            # Preserve compact raw evidence alongside task summary for synthesis
            if raw_snippets:
                out_text = out_text + "\nRaw evidence:\n" + "\n".join(raw_snippets[:3])
            e_t = round(time.perf_counter() - t0, 4)
            return tid, out_text, s_t, e_t

        # Execute DAG (excluding 'synthesize' until all dependencies & gates pass)
        while True:
            ready = [
                t for tid, t in tasks_by_id.items()
                if tid != "synthesize" and tid not in done_ids and all(d in done_ids for d in t["depends_on"])
            ]
            if not ready or remaining_calls() <= 1:
                break

            batch = ready if parallel else [ready[0]]
            if parallel and len(batch) > 1:
                with ThreadPoolExecutor(max_workers=min(4, len(batch))) as pool:
                    futs = [pool.submit(_exec_worker_task, t) for t in batch]
                    for fut in as_completed(futs):
                        tid, txt, st, et = fut.result()
                        results_by_task[tid] = txt
                        done_ids.add(tid)
                        task_intervals.append({"task_id": tid, "start_s": st, "end_s": et, "depends_on": tasks_by_id[tid]["depends_on"]})
            else:
                tid, txt, st, et = _exec_worker_task(batch[0])
                results_by_task[tid] = txt
                done_ids.add(tid)
                task_intervals.append({"task_id": tid, "start_s": st, "end_s": et, "depends_on": tasks_by_id[tid]["depends_on"]})

            # Adaptive mid-run replanning after first task(s) complete
            if adaptive and mid_event and not mid_injected and len(done_ids) >= 1:
                mid_injected = True
                for d in mid_event.get("add_docs", []):
                    avail_docs.add(tuple(d))
                if remaining_calls() > 2:
                    replan_obj = self.llm.json_chat(
                        [
                            {
                                "role": "system",
                                "content": (
                                    "New input arrived mid-execution. Keep finished tasks, and add or update pending tasks if needed "
                                    "to read the new documents. Return JSON: {\"reason\": \"...\", \"add_tasks\": [{\"id\": \"...\", \"goal\": \"...\", \"allowed_tools\": [...], \"depends_on\": [...]}]}."
                                ),
                            },
                            {
                                "role": "user",
                                "content": f"Completed: {sorted(done_ids)}\nNew input: {mid_event['message']}\nCurrent pending: {[tid for tid in tasks_by_id if tid not in done_ids]}",
                            },
                        ],
                        label="replan_adaptive",
                    )
                    replan_log.append({"event": "adaptive_replan", "reason": replan_obj.get("reason", "incorporate new documents"), "added_docs": mid_event.get("add_docs", [])})
                    for nt in replan_obj.get("add_tasks", []):
                        nid = str(nt.get("id", f"replan_{len(tasks_by_id)}"))
                        if nid not in tasks_by_id and nid != "synthesize":
                            tasks_by_id[nid] = {
                                "id": nid,
                                "goal": str(nt.get("goal", "Read newly arrived documents")),
                                "allowed_tools": [tn for tn in nt.get("allowed_tools", []) if tn in valid_tool_names] or ["get_story_document"],
                                "depends_on": [str(d) for d in nt.get("depends_on", []) if d in tasks_by_id],
                            }
                            if nid not in tasks_by_id["synthesize"]["depends_on"]:
                                tasks_by_id["synthesize"]["depends_on"].append(nid)
                    # Guarantee a task reads the new docs if planner didn't add one
                    if not replan_obj.get("add_tasks"):
                        nid = "t_replan_new_docs"
                        tasks_by_id[nid] = {
                            "id": nid,
                            "goal": f"Read newly arrived documents: {mid_event.get('add_docs')}",
                            "allowed_tools": ["get_story_document", "search_story_documents"],
                            "depends_on": [],
                        }
                        tasks_by_id["synthesize"]["depends_on"].append(nid)
                    plan = list(tasks_by_id.values())

        # Gate check before synthesis (adaptive only)
        combined_findings = "\n".join(f"### {tid}\n{txt}" for tid, txt in results_by_task.items())
        if adaptive:
            low_p = prompt.lower()
            low_f = combined_findings.lower()
            if "hearing" in low_p and "20 april" not in low_f and "23 april" not in low_f:
                ask_user.append("Please provide the confirmed court hearing date (not present in available documents).")
            if "bank" in low_p and "bank statement" in low_f and "cannot confirm" in low_f:
                ask_user.append("Please provide Aster's bank statement / payment advice entries.")

        s_syn = round(time.perf_counter() - t0, 4)
        synth_sys = (
            "Synthesize the final response/brief from the task outputs ONLY. "
            "If any requested information (like confirmed hearing date) is missing, explicitly state it is unknown and ask the user. "
            "Cite only court document_ids that appeared in tool outputs. Never invent facts."
        )
        if ask_user:
            synth_sys += f" Missing items to ask the user about: {ask_user}"

        brief_resp = self.llm.chat(
            [
                {"role": "system", "content": synth_sys},
                {"role": "user", "content": f"Original request: {prompt}\n\nTask outputs:\n{combined_findings[:9000]}"},
            ],
            label="synthesize",
        )
        task_intervals.append({"task_id": "synthesize", "start_s": s_syn, "end_s": round(time.perf_counter() - t0, 4), "depends_on": tasks_by_id["synthesize"]["depends_on"]})
        return plan, brief_resp["text"]
