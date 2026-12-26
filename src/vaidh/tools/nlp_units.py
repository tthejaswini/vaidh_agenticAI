"""Independent callable interfaces for the 8 precomputed NLP units and court texts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from vaidh import DEFAULT_DATA_DIR
from vaidh.tools.permissions import PermissionManager

UNIT_ALIASES: dict[str, str] = {
    "metadata": "metadata",
    "document_type": "document_type",
    "doctype": "document_type",
    "ner": "ner",
    "citations": "citations",
    "rhetorical_roles": "rhetorical_roles",
    "roles": "rhetorical_roles",
    "extractive_summaries": "extractive_summaries",
    "extractive": "extractive_summaries",
    "abstractive_summaries": "abstractive_summaries",
    "abstractive": "abstractive_summaries",
    "conclusions": "conclusions",
}

CANONICAL_UNITS: tuple[str, ...] = (
    "metadata",
    "document_type",
    "ner",
    "citations",
    "rhetorical_roles",
    "extractive_summaries",
    "abstractive_summaries",
    "conclusions",
)


class NLPUnitStore:
    """Lazy-loading, read-only store for the 8 independent NLP units and court texts."""

    def __init__(
        self,
        data_dir: Path | str = DEFAULT_DATA_DIR,
        permissions: PermissionManager | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.permissions = permissions or PermissionManager(self.data_dir)
        self._manifest: dict[str, Any] | None = None
        self._unit_meta: dict[str, dict[str, Any]] = {}
        self._unit_cache: dict[str, dict[str, dict[str, Any]]] = {}
        self._judgments: dict[str, dict[str, Any]] | None = None
        self._source_mappings: dict[str, dict[str, Any]] | None = None
        self._sentences: dict[str, dict[str, dict[str, Any]]] | None = None
        self._unavailable_units: set[str] = set()
        self._load_manifest()

    def _load_manifest(self) -> None:
        manifest_path = self.data_dir / "units" / "manifest.json"
        if not manifest_path.exists():
            return
        self._manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for unit in self._manifest.get("units", []):
            self._unit_meta[unit["unit_id"]] = unit

    def set_unit_unavailable(self, unit_id: str, unavailable: bool = True) -> None:
        """Simulate an unavailable unit (for fault/resilience testing)."""
        canonical = UNIT_ALIASES.get(unit_id, unit_id)
        if unavailable:
            self._unavailable_units.add(canonical)
        else:
            self._unavailable_units.discard(canonical)

    def list_units(self) -> list[dict[str, Any]]:
        """Return metadata for all 8 independent NLP units."""
        return [
            {
                "unit_id": uid,
                "name": self._unit_meta.get(uid, {}).get("name", uid),
                "description": self._unit_meta.get(uid, {}).get("description", ""),
                "source_version": self._unit_meta.get(uid, {}).get("source_version", "clean_v1"),
                "read_only": True,
                "scope": "shared_public_research",
                "available": uid not in self._unavailable_units,
            }
            for uid in CANONICAL_UNITS
        ]

    def _load_unit(self, canonical_unit: str) -> dict[str, dict[str, Any]]:
        if canonical_unit in self._unit_cache:
            return self._unit_cache[canonical_unit]
        meta = self._unit_meta.get(canonical_unit)
        if not meta:
            raise KeyError(f"Unknown unit '{canonical_unit}'")
        path = self.data_dir / meta["source_file"]
        records: dict[str, dict[str, Any]] = {}
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    records[rec["document_id"]] = rec
        self._unit_cache[canonical_unit] = records
        return records

    def call_unit(
        self,
        unit_id: str,
        document_id: str,
        *,
        actor_id: str = "nisha",
    ) -> dict[str, Any]:
        """Independently invoke one NLP unit by document_id."""
        canonical = UNIT_ALIASES.get(unit_id)
        if not canonical or canonical not in CANONICAL_UNITS:
            return {
                "ok": False,
                "unit_id": unit_id,
                "document_id": document_id,
                "error": f"Unknown NLP unit '{unit_id}'. Valid units: {list(CANONICAL_UNITS)}",
            }

        decision = self.permissions.check_public_research(actor_id, f"unit:{canonical}:{document_id}")
        if not decision.allowed:
            return {
                "ok": False,
                "unit_id": canonical,
                "document_id": document_id,
                "error": decision.reason,
                "access_decision": decision.to_dict(),
            }

        if canonical in self._unavailable_units:
            return {
                "ok": False,
                "unit_id": canonical,
                "document_id": document_id,
                "error": f"Unit '{canonical}' is currently unavailable",
            }

        records = self._load_unit(canonical)
        rec = records.get(document_id)
        if rec is None:
            return {
                "ok": False,
                "unit_id": canonical,
                "document_id": document_id,
                "error": f"Document '{document_id}' not found in unit '{canonical}'",
            }

        return {
            "ok": True,
            "unit_id": canonical,
            "document_id": rec["document_id"],
            "source_version": rec.get("source_version", "clean_v1"),
            "source_text_sha256": rec.get("source_text_sha256"),
            "annotation_status": rec.get("annotation_status", "model_generated"),
            "read_only": True,
            "scope": "shared_public_research",
            "data": rec.get("data"),
        }

    # --- 8 direct callable unit methods ---

    def metadata(self, document_id: str, *, actor_id: str = "nisha") -> dict[str, Any]:
        return self.call_unit("metadata", document_id, actor_id=actor_id)

    def document_type(self, document_id: str, *, actor_id: str = "nisha") -> dict[str, Any]:
        return self.call_unit("document_type", document_id, actor_id=actor_id)

    def doctype(self, document_id: str, *, actor_id: str = "nisha") -> dict[str, Any]:
        return self.call_unit("document_type", document_id, actor_id=actor_id)

    def ner(self, document_id: str, *, actor_id: str = "nisha") -> dict[str, Any]:
        return self.call_unit("ner", document_id, actor_id=actor_id)

    def citations(self, document_id: str, *, actor_id: str = "nisha") -> dict[str, Any]:
        return self.call_unit("citations", document_id, actor_id=actor_id)

    def rhetorical_roles(self, document_id: str, *, actor_id: str = "nisha") -> dict[str, Any]:
        return self.call_unit("rhetorical_roles", document_id, actor_id=actor_id)

    def roles(self, document_id: str, *, actor_id: str = "nisha") -> dict[str, Any]:
        return self.call_unit("rhetorical_roles", document_id, actor_id=actor_id)

    def extractive_summaries(self, document_id: str, *, actor_id: str = "nisha") -> dict[str, Any]:
        return self.call_unit("extractive_summaries", document_id, actor_id=actor_id)

    def extractive(self, document_id: str, *, actor_id: str = "nisha") -> dict[str, Any]:
        return self.call_unit("extractive_summaries", document_id, actor_id=actor_id)

    def abstractive_summaries(self, document_id: str, *, actor_id: str = "nisha") -> dict[str, Any]:
        return self.call_unit("abstractive_summaries", document_id, actor_id=actor_id)

    def abstractive(self, document_id: str, *, actor_id: str = "nisha") -> dict[str, Any]:
        return self.call_unit("abstractive_summaries", document_id, actor_id=actor_id)

    def conclusions(self, document_id: str, *, actor_id: str = "nisha") -> dict[str, Any]:
        return self.call_unit("conclusions", document_id, actor_id=actor_id)

    # --- Source text, sentence anchor, and mapping helpers ---

    def _ensure_judgments(self) -> dict[str, dict[str, Any]]:
        if self._judgments is None:
            path = self.data_dir / "documents" / "judgments.jsonl"
            self._judgments = {}
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        rec = json.loads(line)
                        self._judgments[rec["document_id"]] = rec
        return self._judgments

    def _ensure_source_mappings(self) -> dict[str, dict[str, Any]]:
        if self._source_mappings is None:
            path = self.data_dir / "documents" / "source_mapping.jsonl"
            self._source_mappings = {}
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        rec = json.loads(line)
                        self._source_mappings[rec["document_id"]] = rec
        return self._source_mappings

    def _ensure_sentences(self) -> dict[str, dict[str, dict[str, Any]]]:
        if self._sentences is None:
            path = self.data_dir / "documents" / "sentences.jsonl"
            self._sentences = {}
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        rec = json.loads(line)
                        doc_id = rec["document_id"]
                        self._sentences.setdefault(doc_id, {})[rec["sentence_id"]] = rec
        return self._sentences

    def get_court_document(
        self,
        document_id: str,
        *,
        actor_id: str = "nisha",
        max_chars: int | None = None,
    ) -> dict[str, Any]:
        """Return clean_v1 judgment record (optionally truncated for context efficiency)."""
        decision = self.permissions.check_public_research(actor_id, f"judgment:{document_id}")
        if not decision.allowed:
            return {"ok": False, "document_id": document_id, "error": decision.reason}

        docs = self._ensure_judgments()
        rec = docs.get(document_id)
        if rec is None:
            return {"ok": False, "document_id": document_id, "error": f"Document '{document_id}' not found"}

        text = rec["text"]
        truncated = False
        if max_chars is not None and len(text) > max_chars:
            text = text[:max_chars]
            truncated = True

        return {
            "ok": True,
            "document_id": rec["document_id"],
            "case_family_id": rec.get("case_family_id"),
            "title": rec.get("title"),
            "decision_date": rec.get("decision_date"),
            "source_version": rec.get("source_version", "clean_v1"),
            "text_sha256": rec.get("text_sha256"),
            "word_count": rec.get("word_count"),
            "truncated": truncated,
            "text": text,
        }

    def get_sentence(
        self,
        document_id: str,
        sentence_id: str,
        *,
        actor_id: str = "nisha",
    ) -> dict[str, Any]:
        """Resolve an annotation evidence_id against documents/sentences.jsonl (clean_v1)."""
        decision = self.permissions.check_public_research(
            actor_id, f"sentence:{document_id}:{sentence_id}"
        )
        if not decision.allowed:
            return {"ok": False, "error": decision.reason}
        doc_sents = self._ensure_sentences().get(document_id)
        if not doc_sents:
            return {"ok": False, "error": f"No sentences found for '{document_id}'"}
        sent = doc_sents.get(sentence_id)
        if not sent:
            return {"ok": False, "error": f"Sentence '{sentence_id}' not found in '{document_id}'"}
        return {"ok": True, "source_version": "clean_v1", **sent}

    def get_source_mapping(self, document_id: str, *, actor_id: str = "nisha") -> dict[str, Any]:
        """Return cross-version source mapping for a court document_id."""
        decision = self.permissions.check_public_research(actor_id, f"mapping:{document_id}")
        if not decision.allowed:
            return {"ok": False, "error": decision.reason}
        rec = self._ensure_source_mappings().get(document_id)
        if not rec:
            return {"ok": False, "error": f"No source mapping for '{document_id}'"}
        return {"ok": True, **rec}

    def list_court_document_ids(self) -> list[str]:
        return list(self._ensure_judgments().keys())
