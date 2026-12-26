"""Permission-aware retrieval over rag/plain, rag/metadata (numpy + BM25 fallback), and story records."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from vaidh import DEFAULT_DATA_DIR
from vaidh.tools.permissions import PermissionManager

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class _BM25Index:
    """Lightweight Okapi BM25 index over chunk texts."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.n_docs = len(texts)
        self.doc_freqs: list[Counter[str]] = []
        self.doc_lens: list[int] = []
        df: Counter[str] = Counter()

        for text in texts:
            tokens = _tokenize(text)
            tf = Counter(tokens)
            self.doc_freqs.append(tf)
            self.doc_lens.append(len(tokens))
            for term in tf:
                df[term] += 1

        self.avgdl = (sum(self.doc_lens) / self.n_docs) if self.n_docs else 1.0
        self.idf: dict[str, float] = {
            term: math.log((self.n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }

    def score(self, query: str) -> np.ndarray:
        q_tokens = _tokenize(query)
        scores = np.zeros(self.n_docs, dtype=np.float32)
        if not q_tokens or self.n_docs == 0:
            return scores

        for i, (tf, dl) in enumerate(zip(self.doc_freqs, self.doc_lens)):
            s = 0.0
            norm = self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
            for term in q_tokens:
                if term not in tf:
                    continue
                f = tf[term]
                idf = self.idf.get(term, 0.0)
                s += idf * (f * (self.k1 + 1.0)) / (f + norm)
            scores[i] = s
        return scores


class RetrievalEngine:
    """Dual-profile (plain / metadata) court retriever + permission-aware story retriever."""

    def __init__(
        self,
        data_dir: Path | str = DEFAULT_DATA_DIR,
        permissions: PermissionManager | None = None,
        *,
        allow_encoder_download: bool = False,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.permissions = permissions or PermissionManager(self.data_dir)
        self.allow_encoder_download = allow_encoder_download

        self._profiles: dict[str, dict[str, Any]] = {}
        self._example_queries: dict[str, np.ndarray] | None = None
        self._encoder: Any = None
        self._encoder_checked = False
        self._story_docs: dict[tuple[str, str], dict[str, Any]] | None = None

    def _ensure_profile(self, profile: str) -> dict[str, Any]:
        if profile not in ("plain", "metadata"):
            raise ValueError(f"Invalid retrieval profile '{profile}'. Expected 'plain' or 'metadata'.")
        if profile in self._profiles:
            return self._profiles[profile]

        prof_dir = self.data_dir / "rag" / profile
        chunks: list[dict[str, Any]] = []
        with (prof_dir / "chunks.jsonl").open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    chunks.append(json.loads(line))

        vectors = np.load(prof_dir / "embeddings.npy", allow_pickle=False)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        norm_vectors = vectors / norms

        docs: dict[str, dict[str, Any]] = {}
        with (prof_dir / "documents.jsonl").open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    d = json.loads(line)
                    docs[d["document_id"]] = d

        self._profiles[profile] = {
            "chunks": chunks,
            "vectors": vectors,
            "norm_vectors": norm_vectors,
            "documents": docs,
            "bm25": None,
        }
        return self._profiles[profile]

    def _ensure_bm25(self, profile: str) -> _BM25Index:
        pdata = self._ensure_profile(profile)
        if pdata["bm25"] is None:
            texts = [
                c.get("embedding_text") or c["text"]
                if profile == "metadata"
                else c["text"]
                for c in pdata["chunks"]
            ]
            pdata["bm25"] = _BM25Index(texts)
        return pdata["bm25"]

    def _ensure_example_queries(self) -> dict[str, np.ndarray]:
        if self._example_queries is not None:
            return self._example_queries
        self._example_queries = {}
        q_path = self.data_dir / "rag" / "query_examples.jsonl"
        v_path = self.data_dir / "rag" / "query_embeddings.npy"
        if q_path.exists() and v_path.exists():
            q_vecs = np.load(v_path, allow_pickle=False)
            with q_path.open("r", encoding="utf-8") as fh:
                for idx, line in enumerate(fh):
                    if line.strip() and idx < len(q_vecs):
                        rec = json.loads(line)
                        self._example_queries[rec["query"].strip()] = q_vecs[idx]
        return self._example_queries

    def _try_encode_query(self, query: str) -> np.ndarray | None:
        examples = self._ensure_example_queries()
        if query.strip() in examples:
            return examples[query.strip()]

        if self._encoder_checked and self._encoder is None:
            return None

        if not self._encoder_checked:
            self._encoder_checked = True
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore

                enc_cfg = json.loads(
                    (self.data_dir / "rag" / "encoder.json").read_text(encoding="utf-8")
                )
                self._encoder = SentenceTransformer(
                    enc_cfg["model_id"],
                    revision=enc_cfg["compatible_query_encoder_revision"],
                    device="cpu",
                    local_files_only=not self.allow_encoder_download,
                )
            except Exception:
                self._encoder = None
                return None

        vec = self._encoder.encode(
            query,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return np.asarray(vec, dtype=np.float32)

    def search_court(
        self,
        query: str,
        *,
        profile: str = "plain",
        top_k: int = 5,
        actor_id: str = "nisha",
        query_vector: np.ndarray | list[float] | None = None,
        document_ids: list[str] | None = None,
        force_bm25: bool = False,
    ) -> dict[str, Any]:
        """Search public court records using saved bge-m3 vectors or BM25 fallback."""
        decision = self.permissions.check_public_research(actor_id, f"rag:{profile}")
        if not decision.allowed:
            return {
                "ok": False,
                "profile": profile,
                "error": decision.reason,
                "access_decision": decision.to_dict(),
                "hits": [],
            }

        pdata = self._ensure_profile(profile)
        chunks = pdata["chunks"]

        vec: np.ndarray | None = None
        if query_vector is not None:
            vec = np.asarray(query_vector, dtype=np.float32)
        elif not force_bm25:
            vec = self._try_encode_query(query)

        if vec is not None:
            v_norm = np.linalg.norm(vec)
            if v_norm > 0:
                q_unit = vec / v_norm
                scores = pdata["norm_vectors"] @ q_unit
                mode = "dense_bge_m3"
            else:
                scores = self._ensure_bm25(profile).score(query)
                mode = "bm25_fallback"
        else:
            scores = self._ensure_bm25(profile).score(query)
            mode = "bm25_fallback"

        allowed_doc_set = set(document_ids) if document_ids else None
        order = np.argsort(-scores)
        hits: list[dict[str, Any]] = []
        for idx in order:
            row = chunks[int(idx)]
            if allowed_doc_set is not None and row["document_id"] not in allowed_doc_set:
                continue
            score_val = float(scores[int(idx)])
            if mode == "bm25_fallback" and score_val <= 0.0 and len(hits) > 0:
                break
            hits.append(
                {
                    "chunk_id": row["chunk_id"],
                    "document_id": row["document_id"],
                    "source_version": row["source_version"],
                    "row_index": row["row_index"],
                    "chunk_number": row["chunk_number"],
                    "score": round(score_val, 6),
                    "text": row["text"],
                    "source_start": row["source_start"],
                    "source_end": row["source_end"],
                    "source_text_sha256": row["source_text_sha256"],
                    "context_text": row.get("context_text"),
                    "context_is_non_court_prefix": row.get("context_text") is not None,
                    "metadata": row.get("metadata"),
                }
            )
            if len(hits) >= top_k:
                break

        return {
            "ok": True,
            "profile": profile,
            "retrieval_mode": mode,
            "query": query,
            "total_chunks_searched": len(chunks),
            "hits": hits,
        }

    def get_rag_document(
        self,
        profile: str,
        document_id: str,
        *,
        actor_id: str = "nisha",
    ) -> dict[str, Any]:
        """Return the full source text for a document_id in the given RAG profile."""
        decision = self.permissions.check_public_research(actor_id, f"rag:{profile}:{document_id}")
        if not decision.allowed:
            return {"ok": False, "error": decision.reason}
        pdata = self._ensure_profile(profile)
        doc = pdata["documents"].get(document_id)
        if doc is None:
            return {"ok": False, "error": f"Document '{document_id}' not found in rag/{profile}"}
        return {"ok": True, "profile": profile, **doc}

    # --- Story / client document retrieval (strict matter + visibility checks) ---

    def _ensure_story_docs(self) -> dict[tuple[str, str], dict[str, Any]]:
        if self._story_docs is not None:
            return self._story_docs
        self._story_docs = {}
        path = self.data_dir / "story" / "documents.jsonl"
        if path.exists():
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        rec = json.loads(line)
                        self._story_docs[(rec["document_id"], rec["version"])] = rec
        return self._story_docs

    def get_story_document(
        self,
        document_id: str,
        version: str = "v1",
        *,
        actor_id: str,
        available_docs: set[tuple[str, str]] | None = None,
    ) -> dict[str, Any]:
        """Read a specific story document version if staged/available and permitted.

        Normalizes 'id:vN' combined strings and numeric versions like '1' -> 'v1'.
        """
        if ":" in document_id:
            parts = document_id.split(":", 1)
            document_id = parts[0].strip()
            if parts[1].strip():
                version = parts[1].strip()
        version = str(version).strip()
        if version.isdigit():
            version = f"v{version}"
        if available_docs is not None and (document_id, version) not in available_docs:
            return {
                "ok": False,
                "document_id": document_id,
                "version": version,
                "error": f"Document '{document_id}:{version}' is not yet available in current stage",
            }
        rec = self._ensure_story_docs().get((document_id, version))
        if rec is None:
            return {
                "ok": False,
                "document_id": document_id,
                "version": version,
                "error": f"Story document '{document_id}:{version}' not found",
            }
        decision = self.permissions.check_record_access(
            actor_id,
            resource_id=f"{document_id}:{version}",
            matter=rec.get("matter"),
            visibility=rec.get("visibility"),
            action="read",
        )
        if not decision.allowed:
            return {
                "ok": False,
                "document_id": document_id,
                "version": version,
                "error": decision.reason,
                "access_decision": decision.to_dict(),
            }
        return {"ok": True, "access_decision": decision.to_dict(), **rec}

    def search_story_documents(
        self,
        query: str,
        *,
        actor_id: str,
        available_docs: set[tuple[str, str]] | None = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Permission-aware BM25 search over currently available story/client documents."""
        all_docs = self._ensure_story_docs()
        permitted: list[dict[str, Any]] = []
        denied_decisions: list[dict[str, Any]] = []

        for (doc_id, ver), rec in all_docs.items():
            if available_docs is not None and (doc_id, ver) not in available_docs:
                continue
            decision = self.permissions.check_record_access(
                actor_id,
                resource_id=f"{doc_id}:{ver}",
                matter=rec.get("matter"),
                visibility=rec.get("visibility"),
                action="read",
            )
            if decision.allowed:
                permitted.append(rec)
            else:
                denied_decisions.append(decision.to_dict())

        if not permitted:
            return {
                "ok": True,
                "actor_id": actor_id,
                "hits": [],
                "denied_count": len(denied_decisions),
                "denied_decisions": denied_decisions,
            }

        bm25 = _BM25Index([d["text"] for d in permitted])
        scores = bm25.score(query)
        order = np.argsort(-scores)
        hits: list[dict[str, Any]] = []
        for idx in order[:top_k]:
            rec = permitted[int(idx)]
            hits.append(
                {
                    "document_id": rec["document_id"],
                    "version": rec["version"],
                    "matter": rec.get("matter"),
                    "visibility": rec.get("visibility"),
                    "score": round(float(scores[int(idx)]), 6),
                    "text_sha256": rec.get("text_sha256"),
                    "text": rec["text"],
                }
            )
        return {
            "ok": True,
            "actor_id": actor_id,
            "hits": hits,
            "denied_count": len(denied_decisions),
            "denied_decisions": denied_decisions,
        }
