"""Task 3 investigation strategies: S1_retrieve_then_answer, S2_iterative, S3_iterative_verified, S4_adversarial_reopen."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from vaidh import DEFAULT_DATA_DIR
from vaidh.investigation.embed_client import embed_query
from vaidh.llm import LLM, LLMConfig
from vaidh.tools.registry import ToolExecutor

INVESTIGATION_STRATEGIES = (
    "S1_retrieve_then_answer",
    "S2_iterative",
    "S3_iterative_verified",
    "S4_adversarial_reopen",
)

DEFAULT_TASK3_MODEL = "gemini-3.5-flash-lite"
_WORD_RE = re.compile(r"[a-z0-9]+")


def _extract_best_window(full_text: str, claim_text: str, start: int | None, end: int | None, window: int = 2400) -> str:
    """Return clean_v1 text around [start, end] if valid, else best token-overlap window."""
    if not full_text:
        return "SOURCE_NOT_FOUND"
    n = len(full_text)
    if isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= n:
        lo = max(0, start - 600)
        hi = min(n, end + 600)
        return full_text[lo:hi]

    # Fallback: find the chunk with highest token overlap with claim_text
    c_toks = {t for t in _WORD_RE.findall(claim_text.lower()) if len(t) > 2}
    if not c_toks or n <= window:
        return full_text[:window]
    step = max(400, window // 2)
    best_score = -1
    best_lo = 0
    for lo in range(0, n, step):
        seg = full_text[lo : lo + window]
        s_toks = {t for t in _WORD_RE.findall(seg.lower()) if len(t) > 2}
        score = len(c_toks & s_toks)
        if score > best_score:
            best_score = score
            best_lo = lo
    return full_text[best_lo : best_lo + window]


def _load_context_docs(
    executor: ToolExecutor,
    context_versions: list[str],
    actor_id: str,
) -> list[dict[str, Any]]:
    avail: set[tuple[str, str]] = set()
    for cv in context_versions:
        if ":" in cv:
            doc_id, ver = cv.split(":", 1)
            avail.add((doc_id, ver))
    out: list[dict[str, Any]] = []
    for doc_id, ver in sorted(avail):
        res = executor.execute(
            "get_story_document",
            {"document_id": doc_id, "version": ver},
            actor_id=actor_id,
            available_story_docs=avail,
        )
        if res.get("ok"):
            out.append(
                {
                    "document_id": doc_id,
                    "version": ver,
                    "text": res.get("text", "")[:2500],
                }
            )
    return out


class InvestigationRunner:
    """Runs S1-S4 investigation strategies on R01-R03 using permitted sources only."""

    def __init__(
        self,
        *,
        data_dir: Path | str = DEFAULT_DATA_DIR,
        llm: LLM | None = None,
        model: str = DEFAULT_TASK3_MODEL,
        max_model_calls: int = 12,
        use_cache: bool = True,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.llm = llm or LLM(
            LLMConfig(
                name="task3",
                model=model,
                temperature=0.0,
                max_output_tokens=1600,
                use_cache=use_cache,
            )
        )
        self.max_model_calls = max_model_calls

    def _calls_used(self, snap: Any) -> int:
        return self.llm.since(snap).model_calls

    def _budget_left(self, snap: Any) -> int:
        return max(0, self.max_model_calls - self._calls_used(snap))

    def run(
        self,
        question_obj: dict[str, Any],
        *,
        strategy: str,
        profile: str = "plain",
    ) -> dict[str, Any]:
        if strategy not in INVESTIGATION_STRATEGIES:
            raise ValueError(f"Unknown strategy '{strategy}'. Expected one of {INVESTIGATION_STRATEGIES}")

        t0 = time.perf_counter()
        snap = self.llm.snapshot()
        executor = ToolExecutor(self.data_dir)
        actor_id = question_obj.get("actor_id", "kavya")
        q_text = question_obj["question"]
        context_versions = list(question_obj.get("context_versions", []))
        story_ctx = _load_context_docs(executor, context_versions, actor_id)

        trace: list[dict[str, Any]] = []
        evidence_pool: dict[str, dict[str, Any]] = {}  # document_id -> {title, passages, units, clean_v1_excerpt}
        full_court_texts: dict[str, str] = {}
        used_resources: set[str] = {f"rag:{profile}"}
        retrieval_modes: set[str] = set()

        def _search(query: str, top_k: int = 4) -> list[dict[str, Any]]:
            t_s = time.perf_counter()
            q_vec = embed_query(query)
            res = executor.retrieval.search_court(
                query,
                profile=profile,
                top_k=top_k,
                actor_id=actor_id,
                query_vector=q_vec,
            )
            executor.trace.append(
                {
                    "tool": "search_court_rag",
                    "actor_id": actor_id,
                    "arguments": {"query": query, "profile": profile, "top_k": top_k},
                    "ok": bool(res.get("ok", False)),
                    "latency_ms": round((time.perf_counter() - t_s) * 1000, 3),
                    "error": res.get("error"),
                }
            )
            mode = res.get("retrieval_mode", "unknown")
            retrieval_modes.add(mode)
            hits = res.get("hits", [])
            trace.append(
                {
                    "kind": "search",
                    "hop": "search_court_rag",
                    "profile": profile,
                    "retrieval_mode": mode,
                    "query": query,
                    "hit_ids": [h["document_id"] for h in hits],
                }
            )
            for h in hits:
                did = h["document_id"]
                entry = evidence_pool.setdefault(did, {"passages": [], "units": {}})
                entry["passages"].append(
                    {
                        "source_version": h["source_version"],
                        "start": h["source_start"],
                        "end": h["source_end"],
                        "text": h["text"][:800],
                    }
                )
            return hits

        def _read_court(doc_id: str) -> dict[str, Any]:
            if doc_id in full_court_texts:
                return {"ok": True, "document_id": doc_id, "text": full_court_texts[doc_id]}
            used_resources.add("get_court_document")
            res = executor.execute(
                "get_court_document",
                {"document_id": doc_id, "max_chars": None},
                actor_id=actor_id,
            )
            trace.append({"kind": "read", "hop": "get_court_document", "document_id": doc_id, "ok": res.get("ok", False)})
            if res.get("ok"):
                txt = res.get("text", "")
                full_court_texts[doc_id] = txt
                entry = evidence_pool.setdefault(doc_id, {"passages": [], "units": {}})
                entry["clean_v1_excerpt"] = txt[:2500]
                entry["title"] = res.get("title")
            return res

        def _call_unit(unit_id: str, doc_id: str) -> dict[str, Any]:
            entry = evidence_pool.get(doc_id, {})
            if unit_id in entry.get("units", {}):
                return {"ok": True, "data": entry["units"][unit_id]}
            used_resources.add(f"unit:{unit_id}")
            res = executor.execute(
                "call_nlp_unit",
                {"unit_id": unit_id, "document_id": doc_id},
                actor_id=actor_id,
            )
            trace.append({"kind": "read", "hop": f"unit:{unit_id}", "document_id": doc_id, "ok": res.get("ok", False)})
            if res.get("ok"):
                entry = evidence_pool.setdefault(doc_id, {"passages": [], "units": {}})
                entry["units"][unit_id] = res.get("data")
            return res

        def _ingest_doc_and_units(doc_id: str) -> list[str]:
            """Read full clean_v1 doc and call citations, conclusions, extractive_summaries."""
            _read_court(doc_id)
            cit_res = _call_unit("citations", doc_id)
            _call_unit("conclusions", doc_id)
            _call_unit("extractive_summaries", doc_id)
            cited_queries: list[str] = []
            if cit_res.get("ok") and isinstance(cit_res.get("data"), list):
                for c in cit_res["data"]:
                    if c.get("scope") == "cited_case":
                        cname = (c.get("case_name") or c.get("text") or "").strip()
                        if cname and len(cname) > 4:
                            cited_queries.append(cname)
            return cited_queries

        # Seed documents (e.g. R01 Kalathia lead) and offered_passage (challenge input, not checked authority)
        seed_cited_queries: list[str] = []
        for sd in question_obj.get("seed_document_ids", []):
            if strategy == "S1_retrieve_then_answer":
                _read_court(sd)
            else:
                seed_cited_queries.extend(_ingest_doc_and_units(sd))

        offered = question_obj.get("offered_passage")
        if offered and isinstance(offered, dict):
            _read_court(offered["document_id"])

        stop_reason = "completed"
        if strategy == "S1_retrieve_then_answer":
            _search(q_text, top_k=5)
        else:
            # S2, S3, S4: issue identification + enquiry plan + iterative search + citation following
            plan_obj = self.llm.json_chat(
                [
                    {
                        "role": "system",
                        "content": (
                            "Identify the key legal/factual issues and 2 targeted court-search queries. "
                            "Return JSON: {\"issues\": [...], \"queries\": [\"...\", \"...\"]}."
                        ),
                    },
                    {"role": "user", "content": f"Question: {q_text}\nClient context: {json.dumps(story_ctx)[:2500]}"},
                ],
                label=f"{strategy}_plan",
            )
            queries = [str(q) for q in (plan_obj.get("queries") or [q_text])][:2]
            prev_docs = set(evidence_pool.keys())
            no_new_rounds = 0
            discovered_citations: list[str] = list(seed_cited_queries)

            # Round 1: initial planned queries
            for q in queries:
                hits = _search(q, top_k=3)
                for h in hits[:2]:
                    did = h["document_id"]
                    if "clean_v1_excerpt" not in evidence_pool.get(did, {}):
                        discovered_citations.extend(_ingest_doc_and_units(did))
                if set(evidence_pool.keys()) == prev_docs:
                    no_new_rounds += 1
                    if no_new_rounds >= 2:
                        stop_reason = "no_new_evidence_2_rounds"
                        break
                else:
                    no_new_rounds = 0
                prev_docs = set(evidence_pool.keys())

            # Round 2: follow citations + refine query (if not stopped and budget allows)
            if stop_reason == "completed" and self._budget_left(snap) >= 4:
                # Deduplicate citation queries
                seen_cit: set[str] = set()
                unique_cits: list[str] = []
                for cq in discovered_citations:
                    cql = cq.lower()
                    if cql not in seen_cit:
                        seen_cit.add(cql)
                        unique_cits.append(cq)

                refine_obj = self.llm.json_chat(
                    [
                        {
                            "role": "system",
                            "content": (
                                "Based on the evidence gathered and cited cases found, choose up to 2 follow-up "
                                "search queries (either a cited case name or a missing legal/factual angle). "
                                "Return JSON: {\"queries\": [\"...\", \"...\"], \"reason\": \"...\"}."
                            ),
                        },
                        {
                            "role": "user",
                            "content": (
                                f"Question: {q_text}\n"
                                f"Docs already read: {sorted(evidence_pool.keys())}\n"
                                f"Cited cases discovered: {unique_cits[:10]}"
                            ),
                        },
                    ],
                    label=f"{strategy}_refine",
                )
                follow_queries = [str(q) for q in (refine_obj.get("queries") or unique_cits[:2])][:2]
                if follow_queries:
                    trace.append(
                        {
                            "kind": "cite_hop",
                            "hop": "follow_citations_and_refine",
                            "queries": follow_queries,
                            "reason": refine_obj.get("reason", ""),
                        }
                    )
                for fq in follow_queries:
                    hits = _search(fq, top_k=3)
                    for h in hits[:2]:
                        did = h["document_id"]
                        if "clean_v1_excerpt" not in evidence_pool.get(did, {}):
                            _ingest_doc_and_units(did)
                    if set(evidence_pool.keys()) == prev_docs:
                        no_new_rounds += 1
                        if no_new_rounds >= 2:
                            stop_reason = "no_new_evidence_2_rounds"
                            break
                    else:
                        no_new_rounds = 0
                    prev_docs = set(evidence_pool.keys())

        def _build_evidence_compact(max_docs: int = 7) -> str:
            items: dict[str, Any] = {}
            for did, v in list(evidence_pool.items())[:max_docs]:
                conc = v.get("units", {}).get("conclusions")
                ext = v.get("units", {}).get("extractive_summaries")
                items[did] = {
                    "title": v.get("title"),
                    "passages": v.get("passages", [])[:2],
                    "clean_v1_excerpt": v.get("clean_v1_excerpt", "")[:1000],
                    "conclusions": conc.get("text", "")[:600] if isinstance(conc, dict) else conc,
                    "extractive_summary": ext.get("text", "")[:600] if isinstance(ext, dict) else None,
                    "citations_count": len(v.get("units", {}).get("citations") or []),
                }
            return json.dumps(items, ensure_ascii=False)[:9500]

        # Synthesize structured report
        ev_compact = _build_evidence_compact()
        draft = self.llm.json_chat(
            [
                {
                    "role": "system",
                    "content": (
                        "Produce a structured legal investigation report as JSON with keys:\n"
                        "issues (list[str]), competing_interpretations (list[str]), "
                        "claims (list of {text, cited_document_id, source_version, start, end, verdict}), "
                        "missing_facts (list[str]), uncertainty (list[str]), recommended_next_enquiries (list[str]).\n"
                        "Rules: Cite ONLY document_ids present in the provided court evidence. "
                        "Use source_version 'clean_v1' and accurate start/end offsets from passages when available. "
                        "Treat any offered_passage as an unverified challenge input unless confirmed in the court text. "
                        "Never invent passages or authorities."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Question: {q_text}\n"
                        f"Offered passage (challenge input, verify against clean_v1): {json.dumps(offered)}\n"
                        f"Story context: {json.dumps(story_ctx)[:2200]}\n"
                        f"Court evidence:\n{ev_compact}"
                    ),
                },
            ],
            label=f"{strategy}_draft",
        )
        claims = [
            c if isinstance(c, dict) else {"text": str(c), "verdict": "partly_supported"}
            for c in (draft.get("claims") if isinstance(draft.get("claims"), list) else [])
        ]

        # S2: Same-model self-check
        if strategy == "S2_iterative" and claims and self._budget_left(snap) >= 1:
            sc = self.llm.json_chat(
                [
                    {
                        "role": "system",
                        "content": (
                            "Self-check the draft claims against the gathered evidence. "
                            "Update verdicts ('supported', 'partly_supported', 'unsupported') and note any gaps. "
                            "Return JSON: {\"claims\": [...], \"uncertainty\": [...]}."
                        ),
                    },
                    {"role": "user", "content": f"Draft claims: {json.dumps(claims)[:3000]}\nEvidence: {ev_compact[:4000]}"},
                ],
                label="S2_selfcheck",
            )
            if isinstance(sc.get("claims"), list):
                claims = sc["claims"]
            if isinstance(sc.get("uncertainty"), list) and sc["uncertainty"]:
                draft["uncertainty"] = sc["uncertainty"]

        # S3 & S4: Independent Verifier (fresh context: ONLY claim + clean_v1 source text at offsets)
        def _verify_claims(claim_list: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], bool]:
            kept: list[dict[str, Any]] = []
            contradiction = False
            for cl in claim_list[:5]:
                if self._budget_left(snap) <= 0:
                    stop_reason_local = "budget_cap"
                    kept.append(cl)
                    continue
                did = cl.get("cited_document_id", "")
                if did and did not in full_court_texts:
                    _read_court(did)
                full_txt = full_court_texts.get(did, "")
                src_slice = _extract_best_window(
                    full_txt,
                    str(cl.get("text", "")),
                    cl.get("start"),
                    cl.get("end"),
                )
                ver = self.llm.json_chat(
                    [
                        {
                            "role": "system",
                            "content": (
                                "You are an independent legal verifier. Given ONLY a claim and an excerpt from "
                                "the cited clean_v1 court judgment, judge whether the cited text supports the claim. "
                                "Return JSON: {\"verdict\": \"supported\"|\"partly_supported\"|\"unsupported\", "
                                "\"contradicts\": bool, \"reason\": \"...\"}."
                            ),
                        },
                        {"role": "user", "content": f"Claim: {cl.get('text', '')}\nCited text ({did}, clean_v1):\n{src_slice[:2600]}"},
                    ],
                    label=f"{strategy}_verify",
                )
                v_label = ver.get("verdict", "partly_supported")
                cl["verdict"] = v_label
                cl["verifier_reason"] = ver.get("reason", "")
                if ver.get("contradicts"):
                    contradiction = True
                if v_label != "unsupported":
                    kept.append(cl)
                    trace.append(
                        {
                            "kind": "verify",
                            "hop": "verifier_keep",
                            "verdict": v_label,
                            "claim": str(cl.get("text", ""))[:140],
                            "cited_document_id": did,
                            "reason": ver.get("reason", ""),
                        }
                    )
                else:
                    trace.append(
                        {
                            "kind": "verify",
                            "hop": "verifier_demote",
                            "verdict": v_label,
                            "claim": str(cl.get("text", ""))[:140],
                            "cited_document_id": did,
                            "reason": ver.get("reason", ""),
                        }
                    )
            return kept, contradiction

        if strategy in ("S3_iterative_verified", "S4_adversarial_reopen") and claims:
            claims, contradiction_found = _verify_claims(claims)

            # S4: Adversarial challenger + contradiction-reopen rule
            if strategy == "S4_adversarial_reopen" and self._budget_left(snap) >= 2:
                chal = self.llm.json_chat(
                    [
                        {
                            "role": "system",
                            "content": (
                                "You are an adversarial legal challenger. Propose the strongest competing "
                                "interpretation against the retained claims. Check if any evidence (or the "
                                "offered_passage / story context) contradicts a retained claim. "
                                "If a contradiction warrants reopening search, set reopen=true and provide new_query. "
                                "Return JSON: {\"competing_interpretation\": \"...\", \"reopen\": bool, "
                                "\"new_query\": \"...\", \"reason\": \"...\"}."
                            ),
                        },
                        {
                            "role": "user",
                            "content": (
                                f"Question: {q_text}\n"
                                f"Retained claims: {json.dumps(claims)[:2500]}\n"
                                f"Story context: {json.dumps(story_ctx)[:1200]}"
                            ),
                        },
                    ],
                    label="S4_challenger",
                )
                if chal.get("competing_interpretation"):
                    ci = draft.setdefault("competing_interpretations", [])
                    if isinstance(ci, list):
                        ci.append(chal["competing_interpretation"])

                if (chal.get("reopen") or contradiction_found) and chal.get("new_query") and self._budget_left(snap) >= 2:
                    trace.append(
                        {
                            "kind": "reopen",
                            "hop": "contradiction_reopen",
                            "reason": chal.get("reason", "contradiction detected"),
                            "query": chal["new_query"],
                        }
                    )
                    new_hits = _search(str(chal["new_query"]), top_k=3)
                    for nh in new_hits[:2]:
                        if "clean_v1_excerpt" not in evidence_pool.get(nh["document_id"], {}):
                            _ingest_doc_and_units(nh["document_id"])

                    # Re-synthesize updated claims with reopened evidence
                    upd = self.llm.json_chat(
                        [
                            {
                                "role": "system",
                                "content": (
                                    "Update the investigation claims and uncertainty after reopening the enquiry "
                                    "with new evidence. Return JSON: {\"claims\": [...], \"uncertainty\": [...], "
                                    "\"recommended_next_enquiries\": [...]}."
                                ),
                            },
                            {
                                "role": "user",
                                "content": (
                                    f"Question: {q_text}\nPrior claims: {json.dumps(claims)[:2000]}\n"
                                    f"Updated evidence:\n{_build_evidence_compact(max_docs=8)[:5000]}"
                                ),
                            },
                        ],
                        label="S4_reopen_update",
                    )
                    if isinstance(upd.get("claims"), list) and upd["claims"]:
                        claims = [c if isinstance(c, dict) else {"text": str(c), "verdict": "partly_supported"} for c in upd["claims"]]
                    if isinstance(upd.get("uncertainty"), list) and upd["uncertainty"]:
                        draft["uncertainty"] = upd["uncertainty"]
                    if isinstance(upd.get("recommended_next_enquiries"), list) and upd["recommended_next_enquiries"]:
                        draft["recommended_next_enquiries"] = upd["recommended_next_enquiries"]
                    stop_reason = "reopened_and_updated"
                else:
                    # Soften wording on partly_supported claims without reopening
                    if claims and self._budget_left(snap) >= 1:
                        soft = self.llm.json_chat(
                            [
                                {
                                    "role": "system",
                                    "content": (
                                        "No contradiction required reopening. Soften wording on any uncertain or "
                                        "partly_supported claims to accurately reflect limits of the authorities. "
                                        "Return JSON: {\"claims\": [...]}."
                                    ),
                                },
                                {"role": "user", "content": f"Claims: {json.dumps(claims)[:2800]}"},
                            ],
                            label="S4_soften",
                        )
                        if isinstance(soft.get("claims"), list) and soft["claims"]:
                            claims = [c if isinstance(c, dict) else {"text": str(c), "verdict": "partly_supported"} for c in soft["claims"]]
                    trace.append({"kind": "challenge", "hop": "challenger_softened_no_reopen", "reason": chal.get("reason", "")})
                    stop_reason = "challenger_softened_no_reopen"

        trace.append({"kind": "stop", "hop": "stop", "stop_reason": stop_reason})

        elapsed = round(time.perf_counter() - t0, 3)
        usage = self.llm.since(snap).to_dict()
        usage["elapsed_seconds"] = elapsed
        usage["tool_calls"] = len(executor.trace)

        return {
            "question_id": question_obj["question_id"],
            "strategy": strategy,
            "profile": profile,
            "actor_id": actor_id,
            "model": self.llm.config.model,
            "retrieval_modes_used": sorted(retrieval_modes),
            "issues": draft.get("issues", []),
            "competing_interpretations": draft.get("competing_interpretations", []),
            "claims": claims,
            "missing_facts": draft.get("missing_facts", []),
            "uncertainty": draft.get("uncertainty", []),
            "recommended_next_enquiries": draft.get("recommended_next_enquiries", []),
            "stop_reason": stop_reason,
            "used_resources": sorted(used_resources),
            "evidence_doc_ids": sorted(evidence_pool.keys()),
            "trace": trace,
            "usage": usage,
        }
