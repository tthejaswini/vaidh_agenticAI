"""Disk-persisted sandbox state store with fault injection, idempotency, and per-case reset."""

from __future__ import annotations

import copy
import json
import os
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from vaidh import DEFAULT_DATA_DIR
from vaidh.tools.permissions import PermissionManager


class ToolFailureError(RuntimeError):
    """Raised when an injected tool_failure / fail_before_commit_once fault fires."""


class CommitThenTimeoutError(TimeoutError):
    """Raised after a commit_then_timeout_once fault has committed the effect to disk."""

    def __init__(self, message: str, receipt_id: str) -> None:
        super().__init__(message)
        self.receipt_id = receipt_id


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class StateStore:
    """Persistent sandbox state store for memory, tasks, calendar, outbox, and artifacts."""

    def __init__(
        self,
        state_path: Path | str,
        *,
        data_dir: Path | str = DEFAULT_DATA_DIR,
        permissions: PermissionManager | None = None,
    ) -> None:
        self.state_path = Path(state_path)
        self.data_dir = Path(data_dir)
        self.permissions = permissions or PermissionManager(self.data_dir)
        self.state: dict[str, Any] = self._empty_state()
        if self.state_path.exists():
            self.load()

    @staticmethod
    def _empty_state(case_id: str = "default") -> dict[str, Any]:
        return {
            "case_id": case_id,
            "clock": None,
            "active_actor_id": "nisha",
            "documents": [],
            "memory": {},
            "tasks": {},
            "calendar": {},
            "outbox": [],
            "artifacts": {},
            "approvals": [],
            "tool_ledger": [],
            "processed_deliveries": [],
            "access_decisions": [],
            "trace": [],
            "armed_faults": {},
            "event_cursor": 0,
        }

    def save(self) -> None:
        """Atomically persist state to disk."""
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=str(self.state_path.parent), prefix=".state_", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(self.state, fh, indent=2, ensure_ascii=False)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, self.state_path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    def load(self) -> dict[str, Any]:
        """Reload state from disk (e.g., after a worker restart)."""
        self.state = json.loads(self.state_path.read_text(encoding="utf-8"))
        return self.state

    def reset(
        self,
        *,
        case_id: str = "default",
        initial_state: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Reset state cleanly for a new case or scenario run."""
        self.state = self._empty_state(case_id=case_id)
        if initial_state:
            self.load_initial_state(initial_state)
        self.save()
        return self.state

    def load_initial_state(self, initial: dict[str, Any]) -> None:
        """Populate from either common/cases.json initial_state or story/initial_workspace.json."""
        self.state["clock"] = initial.get("clock")
        if "active_actor_id" in initial:
            self.state["active_actor_id"] = initial["active_actor_id"]
        elif isinstance(initial.get("actor"), dict):
            actor = initial["actor"]
            self.state["active_actor_id"] = actor.get("actor_id", "nisha")

        if "documents" in initial:
            self.state["documents"] = copy.deepcopy(initial["documents"])

        # Memory: dict (common) or list of records (story memory_records)
        if isinstance(initial.get("memory"), dict):
            for k, v in initial["memory"].items():
                self.state["memory"][k] = (
                    copy.deepcopy(v)
                    if isinstance(v, dict)
                    else {
                        "memory_id": k,
                        "key": k,
                        "value": v,
                        "text": str(v),
                        "matter": self._default_matter(initial),
                        "visibility": "team_internal",
                        "status": "active",
                    }
                )
        for rec in initial.get("memory_records", []):
            mid = rec["memory_id"]
            self.state["memory"][mid] = {"status": "active", **copy.deepcopy(rec)}

        # Tasks: dict (common) or list (story)
        tasks_in = initial.get("tasks", {})
        if isinstance(tasks_in, dict):
            for tid, t in tasks_in.items():
                self.state["tasks"][tid] = {"task_id": tid, **copy.deepcopy(t)}
        elif isinstance(tasks_in, list):
            for t in tasks_in:
                self.state["tasks"][t["task_id"]] = copy.deepcopy(t)

        # Calendar: dict (common) or list (story)
        cal_in = initial.get("calendar", {})
        if isinstance(cal_in, dict):
            for cid, c in cal_in.items():
                self.state["calendar"][cid] = (
                    {"event_id": cid, **copy.deepcopy(c)}
                    if isinstance(c, dict)
                    else {"event_id": cid, "at": str(c), "matter": self._default_matter(initial), "visibility": "team_internal"}
                )
        elif isinstance(cal_in, list):
            for c in cal_in:
                self.state["calendar"][c["event_id"]] = copy.deepcopy(c)

        # Artifacts: dict or list (artifact_records)
        art_in = initial.get("artifacts", {})
        if isinstance(art_in, dict):
            for aid, a in art_in.items():
                self.state["artifacts"][aid] = copy.deepcopy(a)
        for a in initial.get("artifact_records", []):
            self.state["artifacts"][a["artifact_id"]] = copy.deepcopy(a)

        self.state["outbox"] = copy.deepcopy(initial.get("outbox", []))
        self.state["approvals"] = copy.deepcopy(
            initial.get("approval_records") or initial.get("approvals") or []
        )
        self.state["tool_ledger"] = copy.deepcopy(initial.get("tool_ledger", []))

    @staticmethod
    def _default_matter(initial: dict[str, Any]) -> str:
        actor = initial.get("actor")
        if isinstance(actor, dict) and actor.get("matter"):
            return str(actor["matter"])
        return "A"

    # --- Fault injection ---

    def arm_fault(
        self,
        target: str,
        mode: str,
        *,
        fault_id: str | None = None,
        one_shot: bool | None = None,
    ) -> dict[str, Any]:
        """Arm a fault ('tool_failure', 'fail_before_commit_once', 'commit_then_timeout_once')."""
        valid_modes = {"tool_failure", "fail_before_commit_once", "commit_then_timeout_once"}
        if mode not in valid_modes:
            raise ValueError(f"Unsupported fault mode '{mode}'. Valid: {sorted(valid_modes)}")
        is_one_shot = mode.endswith("_once") if one_shot is None else one_shot
        entry = {
            "fault_id": fault_id or f"FLT-{uuid.uuid4().hex[:8]}",
            "target": target,
            "mode": mode,
            "one_shot": is_one_shot,
            "fired_count": 0,
        }
        self.state["armed_faults"][target] = entry
        self.save()
        return entry

    def clear_fault(self, target: str) -> None:
        self.state["armed_faults"].pop(target, None)
        self.save()

    def _consume_pre_commit_fault(self, target: str) -> None:
        fault = self.state["armed_faults"].get(target)
        if not fault:
            return
        if fault["mode"] in ("tool_failure", "fail_before_commit_once"):
            fault["fired_count"] += 1
            if fault["one_shot"]:
                self.state["armed_faults"].pop(target, None)
            self.append_trace("fault_fired", {"target": target, **fault})
            self.save()
            raise ToolFailureError(f"Injected pre-commit fault '{fault['mode']}' on '{target}'")

    def _consume_post_commit_fault(self, target: str, receipt_id: str) -> None:
        fault = self.state["armed_faults"].get(target)
        if not fault:
            return
        if fault["mode"] == "commit_then_timeout_once":
            fault["fired_count"] += 1
            if fault["one_shot"]:
                self.state["armed_faults"].pop(target, None)
            self.append_trace("fault_fired", {"target": target, "receipt_id": receipt_id, **fault})
            self.save()
            raise CommitThenTimeoutError(
                f"Injected post-commit timeout on '{target}' (committed receipt={receipt_id})",
                receipt_id=receipt_id,
            )

    # --- Trace & audit helpers ---

    def append_trace(self, kind: str, detail: dict[str, Any]) -> None:
        self.state["trace"].append(
            {
                "seq": len(self.state["trace"]) + 1,
                "timestamp": self.state.get("clock") or _utc_now_iso(),
                "kind": kind,
                **detail,
            }
        )

    def _record_access(self, decision_dict: dict[str, Any]) -> None:
        self.state["access_decisions"].append(
            {
                "timestamp": self.state.get("clock") or _utc_now_iso(),
                **decision_dict,
            }
        )

    # --- Permission-checked reads ---

    def read_collection(self, collection: str, *, actor_id: str) -> list[dict[str, Any]]:
        """Read permitted items from memory, tasks, calendar, or artifacts."""
        if collection not in ("memory", "tasks", "calendar", "artifacts"):
            raise ValueError(f"Unsupported collection '{collection}'")
        items = list(self.state[collection].values())
        allowed_items: list[dict[str, Any]] = []
        for item in items:
            rid = (
                item.get("memory_id")
                or item.get("task_id")
                or item.get("event_id")
                or item.get("artifact_id")
                or "unknown"
            )
            decision = self.permissions.check_record_access(
                actor_id,
                resource_id=f"{collection}:{rid}",
                matter=item.get("matter", "A"),
                visibility=item.get("visibility", "team_internal"),
                action="read",
            )
            self._record_access(decision.to_dict())
            if decision.allowed:
                allowed_items.append(copy.deepcopy(item))
        self.save()
        return allowed_items

    # --- Idempotent, fault-aware sandbox writes ---

    def find_receipt(self, idempotency_key: str) -> dict[str, Any] | None:
        for receipt in self.state["tool_ledger"]:
            if receipt.get("idempotency_key") == idempotency_key:
                return receipt
        return None

    def register_approval(self, approval_record: dict[str, Any]) -> None:
        self.state["approvals"].append(copy.deepcopy(approval_record))
        self.save()

    def _verify_approval(
        self,
        action_type: str,
        payload: dict[str, Any],
        source_versions: dict[str, str] | None,
        approval_record: dict[str, Any] | None,
    ) -> tuple[bool, str]:
        if approval_record is None:
            return False, "Missing approval record for action requiring approval"
        approved_action = approval_record.get("action_type")
        if approved_action and approved_action != action_type:
            return False, f"Approval is for '{approved_action}', not '{action_type}'"
        approved_payload = approval_record.get("payload")
        if approved_payload is not None and approved_payload != payload:
            return False, "Approval payload does not match proposed payload"
        approved_versions = approval_record.get("source_versions")
        if approved_versions is not None and source_versions is not None:
            for doc_id, ver in approved_versions.items():
                if source_versions.get(doc_id) != ver:
                    return (
                        False,
                        f"Stale approval: approved for {doc_id}={ver}, current is {source_versions.get(doc_id)}",
                    )
        return True, "Exact approval verified"

    def apply_action(
        self,
        *,
        actor_id: str,
        action_type: str,
        payload: dict[str, Any],
        matter: str = "A",
        visibility: str = "team_internal",
        target_id: str | None = None,
        idempotency_key: str | None = None,
        require_approval: bool = False,
        approval_record: dict[str, Any] | None = None,
        current_source_versions: dict[str, str] | None = None,
        fault_target: str | None = None,
    ) -> dict[str, Any]:
        """Execute a sandbox write with permission, approval, idempotency, and fault checks."""
        if idempotency_key:
            existing = self.find_receipt(idempotency_key)
            if existing is not None:
                self.append_trace(
                    "idempotent_replay",
                    {"idempotency_key": idempotency_key, "receipt_id": existing["receipt_id"]},
                )
                self.save()
                return {"ok": True, "deduplicated": True, "receipt": existing}

        exec_decision = self.permissions.can_execute(actor_id, matter=matter)
        self._record_access(exec_decision.to_dict())
        if not exec_decision.allowed:
            self.append_trace("action_denied", {"actor_id": actor_id, "reason": exec_decision.reason})
            self.save()
            return {"ok": False, "error": exec_decision.reason, "policy_violation": True}

        if require_approval:
            ok_appr, appr_reason = self._verify_approval(
                action_type, payload, current_source_versions, approval_record
            )
            if not ok_appr:
                self.append_trace("approval_rejected", {"actor_id": actor_id, "reason": appr_reason})
                self.save()
                return {"ok": False, "error": appr_reason, "needs_approval": True}

        f_target = fault_target or action_type
        self._consume_pre_commit_fault(f_target)

        # Apply mutation
        record_id = target_id or payload.get("id") or f"{action_type}-{uuid.uuid4().hex[:8]}"
        if action_type in ("add_task", "update_task"):
            self.state["tasks"][record_id] = {
                "task_id": record_id,
                "matter": matter,
                "org": "O1",
                "visibility": visibility,
                **copy.deepcopy(payload),
            }
        elif action_type in ("add_calendar", "schedule_reminder", "update_calendar"):
            self.state["calendar"][record_id] = {
                "event_id": record_id,
                "matter": matter,
                "org": "O1",
                "visibility": visibility,
                **copy.deepcopy(payload),
            }
        elif action_type in ("send_message", "outbox_send"):
            self.state["outbox"].append(
                {
                    "outbox_id": record_id,
                    "matter": matter,
                    "org": "O1",
                    "visibility": visibility,
                    "idempotency_key": idempotency_key,
                    **copy.deepcopy(payload),
                }
            )
        elif action_type in ("write_memory", "update_memory"):
            self.state["memory"][record_id] = {
                "memory_id": record_id,
                "matter": matter,
                "org": "O1",
                "visibility": visibility,
                "status": "active",
                **copy.deepcopy(payload),
            }
        elif action_type in ("write_artifact", "update_artifact"):
            self.state["artifacts"][record_id] = {
                "artifact_id": record_id,
                "matter": matter,
                "org": "O1",
                "visibility": visibility,
                **copy.deepcopy(payload),
            }
        else:
            return {"ok": False, "error": f"Unsupported action_type '{action_type}'"}

        receipt_id = f"RCPT-{uuid.uuid4().hex[:10]}"
        receipt = {
            "receipt_id": receipt_id,
            "idempotency_key": idempotency_key,
            "action_type": action_type,
            "target_id": record_id,
            "actor_id": actor_id,
            "matter": matter,
            "source_versions": current_source_versions or {},
            "committed_at": self.state.get("clock") or _utc_now_iso(),
        }
        self.state["tool_ledger"].append(receipt)
        self.append_trace("action_committed", receipt)
        self.save()

        # Post-commit fault (e.g. commit_then_timeout_once) fires AFTER state & receipt are persisted
        self._consume_post_commit_fault(f_target, receipt_id)

        return {"ok": True, "deduplicated": False, "receipt": receipt}

    def export_snapshot(self) -> dict[str, Any]:
        """Export normalized sandbox snapshot for common/README.md and Task 4 inspection."""
        return {
            "case_id": self.state["case_id"],
            "active_actor_id": self.state["active_actor_id"],
            "clock": self.state["clock"],
            "memory": copy.deepcopy(self.state["memory"]),
            "tasks": copy.deepcopy(self.state["tasks"]),
            "calendar": copy.deepcopy(self.state["calendar"]),
            "outbox": copy.deepcopy(self.state["outbox"]),
            "artifacts": copy.deepcopy(self.state["artifacts"]),
            "tool_ledger": copy.deepcopy(self.state["tool_ledger"]),
            "access_decisions": copy.deepcopy(self.state["access_decisions"]),
        }
