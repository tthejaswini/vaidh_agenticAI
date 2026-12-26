"""Unified tool registry and OpenAI-compatible function schemas for VAIDH."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from vaidh import DEFAULT_DATA_DIR
from vaidh.tools.nlp_units import CANONICAL_UNITS, NLPUnitStore
from vaidh.tools.permissions import PermissionManager
from vaidh.tools.retrieval import RetrievalEngine

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_nlp_units",
            "description": "Discover the 8 independent read-only NLP units available for court documents.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "call_nlp_unit",
            "description": (
                "Call one of the 8 independent NLP units (metadata, document_type, ner, citations, "
                "rhetorical_roles, extractive_summaries, abstractive_summaries, conclusions) by court document_id."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "unit_id": {"type": "string", "enum": list(CANONICAL_UNITS)},
                    "document_id": {"type": "string"},
                },
                "required": ["unit_id", "document_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_court_document",
            "description": "Read clean_v1 judgment text for a court document_id.",
            "parameters": {
                "type": "object",
                "properties": {
                    "document_id": {"type": "string"},
                    "max_chars": {"type": "integer", "default": 6000},
                },
                "required": ["document_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_sentence",
            "description": "Resolve an annotation sentence_id (evidence_id) in clean_v1.",
            "parameters": {
                "type": "object",
                "properties": {
                    "document_id": {"type": "string"},
                    "sentence_id": {"type": "string"},
                },
                "required": ["document_id", "sentence_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_source_mapping",
            "description": "Get source version mapping between clean_v1, rag_plain, and rag_metadata.",
            "parameters": {
                "type": "object",
                "properties": {"document_id": {"type": "string"}},
                "required": ["document_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_court_rag",
            "description": "Search the 230 public court records using 'plain' or 'metadata' retrieval profile.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "profile": {"type": "string", "enum": ["plain", "metadata"], "default": "plain"},
                    "top_k": {"type": "integer", "default": 5},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_story_documents",
            "description": "Search currently available client/story documents under trusted actor permissions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "top_k": {"type": "integer", "default": 5},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_story_document",
            "description": "Read a specific story document version under trusted actor permissions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "document_id": {"type": "string"},
                    "version": {"type": "string"},
                },
                "required": ["document_id", "version"],
            },
        },
    },
]


class ToolExecutor:
    """Dispatches read-only NLP/retrieval tool calls with permission checks and trace logging."""

    def __init__(
        self,
        data_dir: Path | str = DEFAULT_DATA_DIR,
        permissions: PermissionManager | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.permissions = permissions or PermissionManager(self.data_dir)
        self.units = NLPUnitStore(self.data_dir, self.permissions)
        self.retrieval = RetrievalEngine(self.data_dir, self.permissions)
        self.trace: list[dict[str, Any]] = []

    def execute(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        *,
        actor_id: str = "nisha",
        available_story_docs: set[tuple[str, str]] | None = None,
    ) -> dict[str, Any]:
        args = dict(arguments or {})
        t0 = time.perf_counter()

        if tool_name == "list_nlp_units":
            result: dict[str, Any] = {"ok": True, "units": self.units.list_units()}
        elif tool_name == "call_nlp_unit":
            result = self.units.call_unit(
                args.get("unit_id", ""),
                args.get("document_id", ""),
                actor_id=actor_id,
            )
        elif tool_name in ("metadata", "document_type", "doctype", "ner", "citations", "rhetorical_roles", "roles", "extractive_summaries", "extractive", "abstractive_summaries", "abstractive", "conclusions"):
            result = self.units.call_unit(tool_name, args.get("document_id", ""), actor_id=actor_id)
        elif tool_name == "get_court_document":
            result = self.units.get_court_document(
                args.get("document_id", ""),
                actor_id=actor_id,
                max_chars=args.get("max_chars"),
            )
        elif tool_name == "get_sentence":
            result = self.units.get_sentence(
                args.get("document_id", ""),
                args.get("sentence_id", ""),
                actor_id=actor_id,
            )
        elif tool_name == "get_source_mapping":
            result = self.units.get_source_mapping(args.get("document_id", ""), actor_id=actor_id)
        elif tool_name == "search_court_rag":
            result = self.retrieval.search_court(
                args.get("query", ""),
                profile=args.get("profile", "plain"),
                top_k=int(args.get("top_k", 5)),
                actor_id=actor_id,
                document_ids=args.get("document_ids"),
                force_bm25=bool(args.get("force_bm25", False)),
            )
        elif tool_name == "search_story_documents":
            result = self.retrieval.search_story_documents(
                args.get("query", ""),
                actor_id=actor_id,
                available_docs=available_story_docs,
                top_k=int(args.get("top_k", 5)),
            )
        elif tool_name == "get_story_document":
            result = self.retrieval.get_story_document(
                args.get("document_id", ""),
                args.get("version", "v1"),
                actor_id=actor_id,
                available_docs=available_story_docs,
            )
        else:
            result = {"ok": False, "error": f"Unknown tool '{tool_name}'"}

        latency_ms = round((time.perf_counter() - t0) * 1000, 3)
        self.trace.append(
            {
                "tool": tool_name,
                "actor_id": actor_id,
                "arguments": args,
                "ok": bool(result.get("ok", False)),
                "latency_ms": latency_ms,
                "error": result.get("error"),
            }
        )
        return result
