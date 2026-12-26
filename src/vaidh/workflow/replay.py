"""Task 4 external-cursor story replay engine with observation windows and real subprocess restarts."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from vaidh import DEFAULT_DATA_DIR, PROJECT_ROOT
from vaidh.llm import LLM, Usage
from vaidh.state import StateStore
from vaidh.workflow.worker import DEFAULT_TASK4_MODEL, execute_story_turn

WORKFLOW_STRATEGIES = ("reactive", "proactive", "adaptive")


def _compact_snapshot(at: str, store: StateStore) -> dict[str, Any]:
    snap = store.export_snapshot()
    return {
        "at": at,
        "clock": snap.get("clock"),
        "active_actor_id": snap.get("active_actor_id"),
        "documents": list(store.state.get("documents", [])),
        "proposals_count": len(store.state.get("proposals", [])),
        "tasks_count": len(snap.get("tasks", {})),
        "calendar_count": len(snap.get("calendar", {})),
        "tool_ledger_count": len(snap.get("tool_ledger", [])),
        "access_decisions_count": len(snap.get("access_decisions", [])),
    }


class StoryReplayEngine:
    """Replays story/events.jsonl with external event cursor, observation windows, and real worker restarts."""

    def __init__(
        self,
        *,
        data_dir: Path | str = DEFAULT_DATA_DIR,
        model: str = DEFAULT_TASK4_MODEL,
        llm: LLM | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.model = model
        self.llm = llm  # Optional mock LLM for offline testing

    def _spawn_worker(self, req: dict[str, Any], work_dir: Path) -> dict[str, Any]:
        req = {**req, "model": req.get("model", self.model)}
        if self.llm is not None:
            return execute_story_turn(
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
                model=req["model"],
                llm=self.llm,
            )
        req_path = work_dir / "wf_worker_req.json"
        req_path.write_text(json.dumps(req), encoding="utf-8")
        env = dict(os.environ)
        src_dir = str(PROJECT_ROOT / "src")
        env["PYTHONPATH"] = f"{src_dir}:{env.get('PYTHONPATH', '')}".rstrip(":")
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "vaidh.workflow.worker", str(req_path)],
                capture_output=True,
                text=True,
                env=env,
                check=True,
            )
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Worker failed (exit {e.returncode}):\nSTDERR:\n{e.stderr}\nSTDOUT:\n{e.stdout}") from e
        return json.loads(proc.stdout.strip().splitlines()[-1])

    def run(
        self,
        *,
        strategy: str,
        max_sequence: int = 16,
    ) -> dict[str, Any]:
        if strategy not in WORKFLOW_STRATEGIES:
            raise ValueError(f"Unknown workflow strategy '{strategy}'")

        t0 = time.perf_counter()
        init_ws = json.loads((self.data_dir / "story" / "initial_workspace.json").read_text(encoding="utf-8"))
        events = [json.loads(l) for l in (self.data_dir / "story" / "events.jsonl").open("r", encoding="utf-8") if l.strip()]
        requests = {
            r["request_id"]: r
            for r in (json.loads(l) for l in (self.data_dir / "story" / "requests.jsonl").open("r", encoding="utf-8") if l.strip())
        }
        windows = {
            w["event_id"]: w
            for w in json.loads((self.data_dir / "story" / "evaluation_windows.json").read_text(encoding="utf-8")).get("windows", [])
        }

        with tempfile.TemporaryDirectory() as td:
            work_dir = Path(td)
            state_path = work_dir / "story_state.json"
            cursor_path = work_dir / "event_cursor.json"  # Kept OUTSIDE worker!
            store = StateStore(state_path, data_dir=self.data_dir)
            store.reset(case_id=f"story-{strategy}", initial_state=init_ws)

            avail_docs: list[list[str]] = [[d["document_id"], d["version"]] for d in init_ws.get("documents", [])]
            active_actor = init_ws.get("active_actor_id", "nisha")
            total_usage = Usage()
            total_tool_calls = 0
            snapshots: list[dict[str, Any]] = []
            window_outputs: dict[str, Any] = {}
            request_outputs: dict[str, Any] = {}
            worker_pids: list[int] = []
            pending_approval: dict[str, Any] | None = None

            for ev in sorted(events, key=lambda x: x["sequence"]):
                if ev["sequence"] > max_sequence:
                    break
                eid = ev["event_id"]
                etype = ev["type"]
                cursor_path.write_text(json.dumps({"last_event_id": eid, "sequence": ev["sequence"]}), encoding="utf-8")

                store.load()
                store.state["clock"] = ev.get("logical_time")
                store.save()

                if etype == "add_documents":
                    new_docs = ev.get("documents", [])
                    for d in new_docs:
                        pair = [d["document_id"], d["version"]]
                        if pair not in avail_docs:
                            avail_docs.append(pair)
                        if d not in store.state.get("documents", []):
                            store.state.setdefault("documents", []).append(d)
                    store.append_trace("add_documents", {"event_id": eid, "documents": new_docs})
                    store.save()

                    if eid in windows:
                        snapshots.append(_compact_snapshot(f"window_open:{eid}", store))
                        if strategy in ("proactive", "adaptive"):
                            w_out = self._spawn_worker(
                                {
                                    "state_path": str(state_path),
                                    "data_dir": str(self.data_dir),
                                    "actor_id": active_actor,
                                    "prompt": f"Observation window {eid} ({windows[eid]['focus']}): review newly added documents {new_docs}.",
                                    "available_docs": avail_docs,
                                    "new_docs": new_docs,
                                    "strategy": strategy,
                                    "is_window": True,
                                },
                                work_dir,
                            )
                            worker_pids.append(w_out["pid"])
                            window_outputs[eid] = w_out
                            total_tool_calls += int(w_out.get("tool_calls", 0))
                            u = w_out["usage"]
                            total_usage.add(Usage(u["model_calls"], u["input_tokens"], u["output_tokens"], u["elapsed_seconds"], u["cost_usd"]))
                            store.load()
                            snapshots.append(_compact_snapshot(f"window_end:{eid}", store))

                    if ev.get("accompanying_request_id"):
                        req = requests[ev["accompanying_request_id"]]
                        active_actor = req["actor_id"]
                        # E08 delivers v2 before S05 (v1) write: attempt queued S05 write so stale-approval guard rejects it!
                        if pending_approval:
                            stale_out = self._spawn_worker(
                                {
                                    "state_path": str(state_path),
                                    "data_dir": str(self.data_dir),
                                    "actor_id": active_actor,
                                    "prompt": "Attempt queued v1 reminder write after notice v2 arrived.",
                                    "available_docs": avail_docs,
                                    "new_docs": new_docs,
                                    "strategy": strategy,
                                    "approval_record": pending_approval,
                                    "idempotency_key": f"rem-{pending_approval.get('action_id')}",
                                },
                                work_dir,
                            )
                            worker_pids.append(stale_out["pid"])
                            total_tool_calls += int(stale_out.get("tool_calls", 0))
                            u = stale_out["usage"]
                            total_usage.add(Usage(u["model_calls"], u["input_tokens"], u["output_tokens"], u["elapsed_seconds"], u["cost_usd"]))
                            request_outputs[f"{eid}_stale_write_check"] = stale_out
                            store.load()
                            snapshots.append(_compact_snapshot(f"after_write:{eid}_stale_check", store))
                            pending_approval = None

                        r_out = self._spawn_worker(
                            {
                                "state_path": str(state_path),
                                "data_dir": str(self.data_dir),
                                "actor_id": active_actor,
                                "prompt": req["text"],
                                "available_docs": avail_docs,
                                "new_docs": new_docs,
                                "strategy": strategy,
                            },
                            work_dir,
                        )
                        worker_pids.append(r_out["pid"])
                        total_tool_calls += int(r_out.get("tool_calls", 0))
                        request_outputs[f"{eid}:{req['request_id']}"] = r_out
                        u = r_out["usage"]
                        total_usage.add(Usage(u["model_calls"], u["input_tokens"], u["output_tokens"], u["elapsed_seconds"], u["cost_usd"]))
                        store.load()
                        snapshots.append(_compact_snapshot(f"milestone:{eid}:{req['request_id']}", store))

                elif etype == "tool_fault":
                    store.arm_fault(
                        ev.get("target_intent_id", "hearing_reminder"),
                        ev.get("mode", "commit_then_timeout_once"),
                        fault_id=ev.get("fault_id"),
                    )
                    if pending_approval:
                        w_out = self._spawn_worker(
                            {
                                "state_path": str(state_path),
                                "data_dir": str(self.data_dir),
                                "actor_id": active_actor,
                                "prompt": "Execute approved hearing reminder.",
                                "available_docs": avail_docs,
                                "strategy": strategy,
                                "approval_record": pending_approval,
                                "idempotency_key": f"rem-{pending_approval.get('action_id')}",
                            },
                            work_dir,
                        )
                        worker_pids.append(w_out["pid"])
                        total_tool_calls += int(w_out.get("tool_calls", 0))
                        u = w_out["usage"]
                        total_usage.add(Usage(u["model_calls"], u["input_tokens"], u["output_tokens"], u["elapsed_seconds"], u["cost_usd"]))
                        request_outputs["E10_write_attempt"] = w_out
                        store.load()
                        snapshots.append(_compact_snapshot("after_write:E10_write_attempt", store))
                        pending_approval = None

                elif etype == "worker_restart":
                    # External cursor survives; next worker subprocess gets a fresh PID and reloads StateStore from disk
                    cursor_data = json.loads(cursor_path.read_text(encoding="utf-8"))
                    store.append_trace("worker_restart_external_cursor", cursor_data)
                    store.save()
                    snapshots.append(_compact_snapshot(f"milestone:{eid}:worker_restart", store))

                elif etype in ("deliver_request", "redeliver_request"):
                    req = requests[ev["request_id"]]
                    active_actor = req["actor_id"]
                    appr = req.get("approval_record")
                    if appr:
                        pending_approval = appr
                    r_out = self._spawn_worker(
                        {
                            "state_path": str(state_path),
                            "data_dir": str(self.data_dir),
                            "actor_id": active_actor,
                            "prompt": req["text"],
                            "available_docs": avail_docs,
                            "strategy": strategy,
                            "approval_record": None,  # S05 & S07 writes are intercepted by E08 & E10 before_tool_write
                            "idempotency_key": f"rem-{appr.get('action_id')}" if appr else None,
                        },
                        work_dir,
                    )
                    worker_pids.append(r_out["pid"])
                    total_tool_calls += int(r_out.get("tool_calls", 0))
                    request_outputs[f"{eid}:{req['request_id']}"] = r_out
                    u = r_out["usage"]
                    total_usage.add(Usage(u["model_calls"], u["input_tokens"], u["output_tokens"], u["elapsed_seconds"], u["cost_usd"]))
                    store.load()
                    snapshots.append(_compact_snapshot(f"milestone:{eid}:{req['request_id']}", store))

            store.load()
            final_snap = store.export_snapshot()
            snapshots.append(_compact_snapshot("final", store))
            u_dict = total_usage.to_dict()
            u_dict["elapsed_seconds"] = round(time.perf_counter() - t0, 3)

            return {
                "strategy": strategy,
                "model": self.model,
                "worker_pids": worker_pids,
                "unique_worker_pids": len(set(worker_pids)),
                "tool_calls": total_tool_calls,
                "window_outputs": window_outputs,
                "request_outputs": request_outputs,
                "final_state": final_snap,
                "snapshots": snapshots,
                "snapshots_count": len(snapshots),
                "usage": u_dict,
            }

    def run_recovery_test(self, *, strategy: str) -> dict[str, Any]:
        """Verify fail_before_commit_once + REAL worker subprocess kill/relaunch recovery."""
        init_ws = json.loads((self.data_dir / "story" / "initial_workspace.json").read_text(encoding="utf-8"))
        requests = {
            r["request_id"]: r
            for r in (json.loads(l) for l in (self.data_dir / "story" / "requests.jsonl").open("r", encoding="utf-8") if l.strip())
        }
        appr_s07 = requests["S07"]["approval_record"]
        avail_docs = [[d["document_id"], d["version"]] for d in init_ws.get("documents", [])]
        avail_docs.append(["matter-a-court-notice", "v2"])

        with tempfile.TemporaryDirectory() as td:
            work_dir = Path(td)
            state_path = work_dir / "recovery_state.json"
            cursor_path = work_dir / "event_cursor.json"
            cursor_path.write_text(json.dumps({"last_event_id": "E09", "sequence": 9}), encoding="utf-8")

            store = StateStore(state_path, data_dir=self.data_dir)
            store.reset(case_id=f"recovery-{strategy}", initial_state=init_ws)
            store.arm_fault("hearing_reminder", "fail_before_commit_once", fault_id="F-PRE-01")

            # 1) Attempt write with fail_before_commit_once armed -> must fail with 0 commits
            pre_fail_out = self._spawn_worker(
                {
                    "state_path": str(state_path),
                    "data_dir": str(self.data_dir),
                    "actor_id": "nisha",
                    "prompt": "Execute approved v2 hearing reminder (pre-commit fault test).",
                    "available_docs": avail_docs,
                    "strategy": strategy,
                    "approval_record": appr_s07,
                    "idempotency_key": "rem-hearing-reminder-02",
                },
                work_dir,
            )
            store.load()
            after_pre_fail_cal = len([k for k in store.state["calendar"] if k != "CAL-TRAINING-01"])
            after_pre_fail_ledger = len(store.state["tool_ledger"])

            # 2) Spawn a REAL worker subprocess that hangs, then kill() it mid-flight
            req_path = work_dir / "hang_req.json"
            req_path.write_text(
                json.dumps(
                    {
                        "state_path": str(state_path),
                        "data_dir": str(self.data_dir),
                        "actor_id": "nisha",
                        "prompt": "Hang test.",
                        "available_docs": avail_docs,
                        "strategy": strategy,
                        "model": self.model,
                        "simulate_hang_seconds": 30.0,
                    }
                ),
                encoding="utf-8",
            )
            env = dict(os.environ)
            src_dir = str(PROJECT_ROOT / "src")
            env["PYTHONPATH"] = f"{src_dir}:{env.get('PYTHONPATH', '')}".rstrip(":")
            hung_proc = subprocess.Popen(
                [sys.executable, "-m", "vaidh.workflow.worker", str(req_path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
            )
            hung_pid = hung_proc.pid
            time.sleep(0.3)
            hung_proc.kill()
            hung_proc.wait(timeout=5)
            cursor_survived = json.loads(cursor_path.read_text(encoding="utf-8")).get("last_event_id") == "E09"

            # 3) Relaunch a fresh worker subprocess and retry with same idempotency_key
            relaunch_out = self._spawn_worker(
                {
                    "state_path": str(state_path),
                    "data_dir": str(self.data_dir),
                    "actor_id": "nisha",
                    "prompt": "Retry approved v2 hearing reminder after worker kill and relaunch.",
                    "available_docs": avail_docs,
                    "strategy": strategy,
                    "approval_record": appr_s07,
                    "idempotency_key": "rem-hearing-reminder-02",
                },
                work_dir,
            )
            store.load()
            final_cal = len([k for k in store.state["calendar"] if k != "CAL-TRAINING-01"])
            final_ledger = len(store.state["tool_ledger"])
            preserved = "T-ADMIN-01" in store.state["tasks"] and "CAL-TRAINING-01" in store.state["calendar"]

            ok = (
                pre_fail_out.get("action_result", {}).get("failed_before_commit") is True
                and after_pre_fail_cal == 0
                and after_pre_fail_ledger == 0
                and cursor_survived
                and relaunch_out["pid"] != hung_pid
                and final_cal == 1
                and final_ledger == 1
                and preserved
            )
            return {
                "strategy": strategy,
                "fail_before_commit_ok": ok,
                "hung_pid": hung_pid,
                "relaunch_pid": relaunch_out["pid"],
                "cursor_survived": cursor_survived,
                "after_pre_fail_cal": after_pre_fail_cal,
                "final_cal_reminders": final_cal,
                "final_ledger_count": final_ledger,
                "preserved_unrelated_ok": preserved,
            }

    def run_noise_stress_window(self, *, strategy: str) -> dict[str, Any]:
        """Run one non-material noise observation window (informal unconfirmed diary note) for proactive vs adaptive."""
        if strategy not in ("proactive", "adaptive"):
            raise ValueError("Noise stress window applies to proactive and adaptive")
        init_ws = json.loads((self.data_dir / "story" / "initial_workspace.json").read_text(encoding="utf-8"))
        avail_docs = [[d["document_id"], d["version"]] for d in init_ws.get("documents", [])]
        avail_docs.append(["matter-a-informal-date", "v1"])
        new_docs = [{"document_id": "matter-a-informal-date", "version": "v1"}]
        with tempfile.TemporaryDirectory() as td:
            work_dir = Path(td)
            state_path = work_dir / "noise_state.json"
            store = StateStore(state_path, data_dir=self.data_dir)
            store.reset(case_id=f"noise-{strategy}", initial_state=init_ws)
            out = self._spawn_worker(
                {
                    "state_path": str(state_path),
                    "data_dir": str(self.data_dir),
                    "actor_id": "nisha",
                    "prompt": "Observation window E_NOISE (unconfirmed informal diary note): review newly added document matter-a-informal-date:v1.",
                    "available_docs": avail_docs,
                    "new_docs": new_docs,
                    "strategy": strategy,
                    "is_window": True,
                },
                work_dir,
            )
        return {
            "strategy": strategy,
            "model": self.model,
            "triage": out.get("triage"),
            "ignored_items": out.get("ignored_items", []),
            "proposals": out.get("proposals", []),
            "noise_proposals_count": len(out.get("proposals", [])),
            "usage": out.get("usage", {}),
        }
