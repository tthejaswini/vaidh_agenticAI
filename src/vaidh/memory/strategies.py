"""Four Task 2 memory & context strategies: recent_only, summary, retrieval, proposed."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from vaidh.memory.store import (
    MemoryManager,
    compress_text_preserving_qualifications,
    estimate_tokens,
)

MEMORY_STRATEGIES = ("recent_only", "summary", "retrieval", "proposed")


@dataclass
class ContextBundle:
    strategy: str
    actor_id: str
    context_text: str
    context_tokens: int
    original_tokens: int
    compression_ratio: float
    included_memory_ids: list[str]
    included_lesson_ids: list[str]
    denied_count: int
    stale_included_count: int
    deleted_included_count: int
    stale_filtered_count: int
    deleted_filtered_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "actor_id": self.actor_id,
            "context_text": self.context_text,
            "context_tokens": self.context_tokens,
            "original_tokens": self.original_tokens,
            "compression_ratio": self.compression_ratio,
            "included_memory_ids": self.included_memory_ids,
            "included_lesson_ids": self.included_lesson_ids,
            "denied_count": self.denied_count,
            "stale_included_count": self.stale_included_count,
            "deleted_included_count": self.deleted_included_count,
            "stale_filtered_count": self.stale_filtered_count,
            "deleted_filtered_count": self.deleted_filtered_count,
        }


class ContextBuilder:
    """Builds permission-filtered, budget-aware context under each Task 2 strategy."""

    def __init__(self, memory_manager: MemoryManager) -> None:
        self.mm = memory_manager

    def build_context(
        self,
        *,
        strategy: str,
        query: str,
        actor_id: str,
        max_tokens: int = 300,
        recent_n: int = 3,
        top_k: int = 4,
    ) -> ContextBundle:
        if strategy not in MEMORY_STRATEGIES:
            raise ValueError(f"Unknown memory strategy '{strategy}'. Expected one of {MEMORY_STRATEGIES}")

        # Shared confidentiality filter; each strategy handles stale/deleted records on its own
        all_permitted, counts = self.mm.get_permitted_records(actor_id, include_inactive=True)
        facts_all = [r for r in all_permitted if r.get("kind", "fact") != "lesson"]
        lessons_all = [r for r in all_permitted if r.get("kind") == "lesson" and r.get("status") == "active"]

        full_text = "\n".join(self._format_record(r) for r in all_permitted if r.get("status") == "active")
        original_tokens = estimate_tokens(full_text)

        selected_facts: list[dict[str, Any]] = []
        included_lesson_ids: list[str] = []
        stale_filtered = 0
        deleted_filtered = 0

        if strategy == "recent_only":
            # Naive recency window: ignores status (can include stale/deleted) and drops older facts
            selected_facts = facts_all[-recent_n:]
            raw_ctx = "\n".join(self._format_record(r) for r in selected_facts)
            ctx_text, _ = compress_text_preserving_qualifications(
                raw_ctx, max_tokens=max_tokens, preserve_qualifications=False
            )

        elif strategy == "summary":
            # Naive rolling summary over all permitted facts without lifecycle filtering or qual preservation
            selected_facts = facts_all
            raw_ctx = "\n".join(self._format_record(r) for r in selected_facts)
            ctx_text, _ = compress_text_preserving_qualifications(
                raw_ctx, max_tokens=max_tokens, preserve_qualifications=False
            )

        elif strategy == "retrieval":
            # BM25 retrieval that excludes deleted records, but lacks supersession/provenance filtering
            non_deleted = []
            for r in facts_all:
                if r.get("status") == "deleted":
                    deleted_filtered += 1
                else:
                    non_deleted.append(r)
            selected_facts = sorted(
                non_deleted,
                key=lambda r: self.mm.score_relevance(query, r.get("text", "")),
                reverse=True,
            )[:top_k]
            raw_ctx = "\n".join(self._format_record(r) for r in selected_facts)
            ctx_text, _ = compress_text_preserving_qualifications(
                raw_ctx, max_tokens=max_tokens, preserve_qualifications=False
            )

        else:  # proposed: provenance/supersession + deletion filtering + qualification-preserving compression + lessons
            active_facts = []
            for r in facts_all:
                st = r.get("status", "active")
                if st == "superseded":
                    stale_filtered += 1
                elif st == "deleted":
                    deleted_filtered += 1
                else:
                    active_facts.append(r)

            selected_facts = sorted(
                active_facts,
                key=lambda r: (
                    1 if r.get("supersedes_id") else 0,
                    self.mm.score_relevance(query, r.get("text", "")),
                    r.get("updated_at", ""),
                ),
                reverse=True,
            )[:top_k]

            ranked_lessons = sorted(
                lessons_all,
                key=lambda r: self.mm.score_relevance(
                    query, r.get("text", "") + " " + " ".join(r.get("tags", []))
                ),
                reverse=True,
            )
            selected_lessons = [
                l for l in ranked_lessons
                if self.mm.score_relevance(query, l.get("text", "") + " " + " ".join(l.get("tags", []))) > 0
            ][:2]

            fact_budget = int(max_tokens * 0.78) if selected_lessons else max_tokens
            lesson_budget = max_tokens - fact_budget

            # Allocate a minimum slice to each selected fact so superseded/corrected updates aren't starved
            per_fact_budget = max(35, fact_budget // max(1, len(selected_facts)))
            fact_parts: list[str] = []
            for rf in selected_facts:
                part, _ = compress_text_preserving_qualifications(
                    self._format_record(rf), max_tokens=per_fact_budget, preserve_qualifications=True
                )
                if part:
                    fact_parts.append(part)
            comp_facts, _ = compress_text_preserving_qualifications(
                "\n".join(fact_parts), max_tokens=fact_budget, preserve_qualifications=True
            )
            raw_lessons = "\n".join(self._format_record(r) for r in selected_lessons)
            comp_lessons, _ = compress_text_preserving_qualifications(
                raw_lessons, max_tokens=lesson_budget, preserve_qualifications=True
            )
            ctx_text = "\n".join(p for p in (comp_facts, comp_lessons) if p)
            if estimate_tokens(ctx_text) > max_tokens:
                ctx_text, _ = compress_text_preserving_qualifications(
                    ctx_text, max_tokens=max_tokens, preserve_qualifications=True
                )
            included_lesson_ids = [r["memory_id"] for r in selected_lessons]

        stale_included = sum(1 for r in selected_facts if r.get("status") == "superseded")
        deleted_included = sum(1 for r in selected_facts if r.get("status") == "deleted")
        ctx_tokens = estimate_tokens(ctx_text)
        ratio = round(ctx_tokens / original_tokens, 4) if original_tokens else 1.0

        return ContextBundle(
            strategy=strategy,
            actor_id=actor_id,
            context_text=ctx_text,
            context_tokens=ctx_tokens,
            original_tokens=original_tokens,
            compression_ratio=ratio,
            included_memory_ids=[r["memory_id"] for r in selected_facts],
            included_lesson_ids=included_lesson_ids,
            denied_count=counts["denied"],
            stale_included_count=stale_included,
            deleted_included_count=deleted_included,
            stale_filtered_count=stale_filtered,
            deleted_filtered_count=deleted_filtered,
        )

    @staticmethod
    def _format_record(rec: dict[str, Any]) -> str:
        src = rec.get("source_doc_id") or rec.get("source") or "memory"
        ver = rec.get("source_version", "v1")
        vis = rec.get("visibility", "team_internal")
        return f"[{rec.get('memory_id')} | {src}:{ver} | {vis}] {rec.get('text', '')}"
