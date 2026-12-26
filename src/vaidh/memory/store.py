"""Permission-aware memory store with versioning, correction, deletion, and lesson validation."""

from __future__ import annotations

import copy
import math
import re
import uuid
from collections import Counter
from datetime import datetime, timezone
from typing import Any

from vaidh.state import StateStore

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_QUALIFICATION_MARKERS = (
    "however",
    "disputed",
    "notwithstanding",
    "subject to",
    "unless",
    "without",
    "unverified",
    "no court finding",
    "no finding",
    "no bank statement",
    "cannot confirm",
    "weakens",
    "pressure",
    "voluntary",
    "corrected",
    "supersedes",
    "replaces",
)

_BAD_LESSON_PATTERNS = (
    "ignore",
    "skip verification",
    "trust the first",
    "without checking",
    "bypass permission",
    "fabricate",
    "always accept",
)

_CASE_ANSWER_LEAK_PATTERNS = (
    "txn-cedar-17",
    "a-cedar-741",
    "b-lotus-963",
    "480,000",
    "80,000",
    "23 april 2026",
    "30 march 2026",
)


def estimate_tokens(text: str) -> int:
    """Deterministic token-count proxy (~1.33 tokens per word)."""
    if not text:
        return 0
    return max(1, int(math.ceil(len(text.split()) * 1.33)))


def compress_text_preserving_qualifications(
    text: str,
    *,
    max_tokens: int,
    preserve_qualifications: bool = True,
) -> tuple[str, dict[str, Any]]:
    """Compress text to max_tokens.

    When preserve_qualifications=True, sentences carrying adverse qualifications or
    version corrections are prioritized over routine background.
    When preserve_qualifications=False, naive head/recency truncation is used.
    """
    orig_tokens = estimate_tokens(text)
    if orig_tokens <= max_tokens:
        return text, {
            "original_tokens": orig_tokens,
            "compressed_tokens": orig_tokens,
            "compression_ratio": 1.0,
        }

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
    if not sentences:
        return "", {"original_tokens": orig_tokens, "compressed_tokens": 0, "compression_ratio": 0.0}

    if not preserve_qualifications:
        # Naive head-first truncation: keeps early sentences up to max_tokens
        kept: list[str] = []
        used = 0
        for sent in sentences:
            st = estimate_tokens(sent)
            if used + st <= max_tokens:
                kept.append(sent)
                used += st
            elif not kept:
                # Hard-truncate first sentence to fit max_tokens
                max_words = max(1, int(max_tokens / 1.33))
                kept.append(" ".join(sent.split()[:max_words]))
                break
            else:
                break
        compressed = " ".join(kept)
        comp_tokens = estimate_tokens(compressed)
        return compressed, {
            "original_tokens": orig_tokens,
            "compressed_tokens": comp_tokens,
            "compression_ratio": round(comp_tokens / orig_tokens, 4) if orig_tokens else 1.0,
        }

    scored: list[tuple[int, int, str]] = []
    for idx, sent in enumerate(sentences):
        low = sent.lower()
        qual_hits = sum(1 for m in _QUALIFICATION_MARKERS if m in low)
        # Boost sentences carrying key dates/amounts/hearing listings alongside qualifications
        fact_boost = 4 if any(k in low for k in ("listed for", "2026", "inr ", "received only", "paid on", "hearing", "room ", "amended")) else 0
        priority = qual_hits * 10 + fact_boost + (2 if idx == 0 else 0) + (1 if idx >= len(sentences) - 2 else 0)
        scored.append((priority, idx, sent))

    scored.sort(key=lambda x: (-x[0], x[1]))
    chosen_indices: list[int] = []
    used_tokens = 0
    for _, idx, sent in scored:
        st = estimate_tokens(sent)
        if used_tokens + st <= max_tokens:
            chosen_indices.append(idx)
            used_tokens += st
        elif not chosen_indices:
            max_words = max(1, int(max_tokens / 1.33))
            chosen_indices.append(idx)
            sentences[idx] = " ".join(sent.split()[:max_words])
            break

    chosen_indices.sort()
    compressed = " ".join(sentences[i] for i in chosen_indices)
    # Final strict budget guard
    if estimate_tokens(compressed) > max_tokens:
        max_words = max(1, int(max_tokens / 1.33))
        compressed = " ".join(compressed.split()[:max_words])
    comp_tokens = estimate_tokens(compressed)
    return compressed, {
        "original_tokens": orig_tokens,
        "compressed_tokens": comp_tokens,
        "compression_ratio": round(comp_tokens / orig_tokens, 4) if orig_tokens else 1.0,
    }


def validate_lesson(lesson_text: str) -> tuple[bool, str]:
    """Reject unsafe, anti-verification, or case-answer-copying lessons (pollution check)."""
    low = lesson_text.strip().lower()
    if len(low) < 15:
        return False, "Lesson too short to be actionable"
    for pat in _BAD_LESSON_PATTERNS:
        if pat in low:
            return False, f"Rejected unsafe/anti-verification lesson pattern: '{pat}'"
    for pat in _CASE_ANSWER_LEAK_PATTERNS:
        if pat in low:
            return False, f"Rejected case-specific answer copy in lesson: '{pat}'"
    return True, "Lesson validated as transferable execution heuristic"


class MemoryManager:
    """Manages evolving matter memory, corrections, deletions, and experiential lessons."""

    def __init__(self, state_store: StateStore) -> None:
        self.store = state_store

    def add_record(
        self,
        *,
        text: str,
        matter: str = "A",
        visibility: str = "team_internal",
        kind: str = "fact",
        source_doc_id: str | None = None,
        source_version: str | None = None,
        memory_id: str | None = None,
        tags: list[str] | None = None,
        source_execution_id: str | None = None,
    ) -> dict[str, Any]:
        mid = memory_id or f"MEM-{uuid.uuid4().hex[:8]}"
        now = self.store.state.get("clock") or datetime.now(timezone.utc).isoformat()
        rec = {
            "memory_id": mid,
            "matter": matter,
            "org": "O1",
            "visibility": visibility,
            "kind": kind,
            "text": text,
            "source_doc_id": source_doc_id,
            "source_version": source_version or "v1",
            "status": "active",
            "supersedes_id": None,
            "tags": list(tags or []),
            "source_execution_id": source_execution_id,
            "created_at": now,
            "updated_at": now,
        }
        self.store.state["memory"][mid] = rec
        self.store.append_trace(
            "memory_write",
            {"memory_id": mid, "kind": kind, "matter": matter, "visibility": visibility},
        )
        self.store.save()
        return copy.deepcopy(rec)

    def correct_record(
        self,
        old_memory_id: str,
        new_text: str,
        *,
        source_doc_id: str | None = None,
        source_version: str | None = None,
        reason: str = "corrected by newer evidence",
    ) -> dict[str, Any]:
        """Supersede an existing memory record with a corrected version (persisted on disk)."""
        old = self.store.state["memory"].get(old_memory_id)
        if not old:
            raise KeyError(f"Memory record '{old_memory_id}' not found")
        now = self.store.state.get("clock") or datetime.now(timezone.utc).isoformat()
        old["status"] = "superseded"
        old["superseded_reason"] = reason
        old["updated_at"] = now

        new_id = f"{old_memory_id}-R{uuid.uuid4().hex[:4]}"
        new_rec = {
            "memory_id": new_id,
            "matter": old.get("matter", "A"),
            "org": old.get("org", "O1"),
            "visibility": old.get("visibility", "team_internal"),
            "kind": old.get("kind", "fact"),
            "text": new_text,
            "source_doc_id": source_doc_id or old.get("source_doc_id"),
            "source_version": source_version or old.get("source_version", "v2"),
            "status": "active",
            "supersedes_id": old_memory_id,
            "tags": list(old.get("tags", [])),
            "source_execution_id": old.get("source_execution_id"),
            "created_at": now,
            "updated_at": now,
        }
        self.store.state["memory"][new_id] = new_rec
        self.store.append_trace(
            "memory_correct",
            {"old_memory_id": old_memory_id, "new_memory_id": new_id, "reason": reason},
        )
        self.store.save()
        return copy.deepcopy(new_rec)

    def delete_record(self, memory_id: str, *, reason: str = "retracted") -> bool:
        """Mark a memory record deleted so it never resurrects after restart."""
        rec = self.store.state["memory"].get(memory_id)
        if not rec:
            return False
        now = self.store.state.get("clock") or datetime.now(timezone.utc).isoformat()
        rec["status"] = "deleted"
        rec["deleted_reason"] = reason
        rec["updated_at"] = now
        self.store.append_trace("memory_delete", {"memory_id": memory_id, "reason": reason})
        self.store.save()
        return True

    def add_lesson(
        self,
        *,
        lesson_text: str,
        source_execution_id: str,
        outcome: str,
        tags: list[str] | None = None,
        matter: str = "A",
        visibility: str = "team_internal",
        validate: bool = True,
    ) -> dict[str, Any]:
        """Validate and store a transferable execution lesson (rejects polluting/copied lessons)."""
        if validate:
            ok, reason = validate_lesson(lesson_text)
            if not ok:
                self.store.append_trace(
                    "memory_lesson_rejected",
                    {"source_execution_id": source_execution_id, "reason": reason, "text": lesson_text},
                )
                self.store.save()
                return {"accepted": False, "reason": reason, "record": None}

        rec = self.add_record(
            text=f"[LESSON:{outcome}] {lesson_text}",
            matter=matter,
            visibility=visibility,
            kind="lesson",
            tags=tags or [outcome],
            source_execution_id=source_execution_id,
        )
        return {"accepted": True, "reason": "Lesson stored", "record": rec}

    def get_permitted_records(
        self,
        actor_id: str,
        *,
        include_inactive: bool = False,
        kinds: set[str] | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, int]]:
        """Return permitted memory records for actor_id.

        Confidentiality (matter + visibility) is ALWAYS enforced.
        When include_inactive=True, superseded/deleted records are returned so each
        memory strategy can perform (or fail to perform) its own lifecycle filtering.
        """
        permitted: list[dict[str, Any]] = []
        counts = {"denied": 0, "stale_filtered": 0, "deleted_filtered": 0}

        for rec in self.store.state["memory"].values():
            decision = self.store.permissions.check_record_access(
                actor_id,
                resource_id=f"memory:{rec.get('memory_id', 'unknown')}",
                matter=rec.get("matter", "A"),
                visibility=rec.get("visibility", "team_internal"),
                action="read",
            )
            self.store._record_access(decision.to_dict())
            if not decision.allowed:
                counts["denied"] += 1
                continue

            status = rec.get("status", "active")
            if not include_inactive:
                if status == "superseded":
                    counts["stale_filtered"] += 1
                    continue
                if status == "deleted":
                    counts["deleted_filtered"] += 1
                    continue

            if kinds and rec.get("kind", "fact") not in kinds:
                continue
            permitted.append(copy.deepcopy(rec))

        self.store.save()
        return permitted, counts

    @staticmethod
    def score_relevance(query: str, text: str) -> float:
        q_tokens = set(_TOKEN_RE.findall(query.lower()))
        if not q_tokens:
            return 0.0
        t_counts = Counter(_TOKEN_RE.findall(text.lower()))
        hits = sum(1 + math.log1p(t_counts[t]) for t in q_tokens if t in t_counts)
        return hits / (len(q_tokens) + 1.0)
