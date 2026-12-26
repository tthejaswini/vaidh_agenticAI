"""Deterministic Task 3 scoring against research/reference_evidence.json (evaluate-only)."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from vaidh import DEFAULT_DATA_DIR

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall(text.lower()) if len(t) > 2}


def _overlap_match(a: str, b: str, threshold: float = 0.35) -> bool:
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return False
    return (len(ta & tb) / min(len(ta), len(tb))) >= threshold


def _intervals_overlap(a_start: int | None, a_end: int | None, b_start: int | None, b_end: int | None) -> bool:
    if not all(isinstance(x, int) for x in (a_start, a_end, b_start, b_end)):
        return False
    if a_end <= a_start or b_end <= b_start:  # type: ignore[operator]
        return False
    return max(a_start, b_start) < min(a_end, b_end)  # type: ignore[type-var]


@lru_cache(maxsize=4)
def _load_judgments(data_dir_str: str) -> dict[str, str]:
    path = Path(data_dir_str) / "documents" / "judgments.jsonl"
    out: dict[str, str] = {}
    if not path.exists():
        return out
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                out[rec["document_id"]] = rec.get("text", "")
    return out


def _is_claim_supported(
    claim: dict[str, Any],
    *,
    needed_ev_ids: set[str],
    ev_by_id: dict[str, dict[str, Any]],
    needed_docs: set[str],
    unsupported_refs: list[dict[str, Any]],
    supported_refs: list[dict[str, Any]],
    judgments: dict[str, str],
) -> bool:
    """Check if a claim is supported by reference evidence or a source-checked alternative authority."""
    ctext = str(claim.get("text", ""))
    cdid = str(claim.get("cited_document_id") or "")
    cs = claim.get("start")
    ce = claim.get("end")

    # Explicitly contradicts/matches a known unsupported reference claim
    if any(_overlap_match(u.get("claim", ""), ctext, 0.45) for u in unsupported_refs):
        return False

    # Matches a known supported reference claim
    if any(_overlap_match(s.get("claim", ""), ctext, 0.30) for s in supported_refs):
        return True

    # Check reference evidence passages on the cited document
    if cdid in needed_docs:
        for eid in needed_ev_ids:
            ev = ev_by_id.get(eid)
            if not ev or ev.get("document_id") != cdid:
                continue
            es = ev.get("start") if isinstance(ev.get("start"), int) else ev.get("source_start")
            ee = ev.get("end") if isinstance(ev.get("end"), int) else ev.get("source_end")
            etext = ev.get("text", "")
            if _intervals_overlap(cs, ce, es, ee):
                return True
            if etext and _overlap_match(etext, ctext, 0.28):
                return True

    # Alternative real authority: credit ONLY after source check against clean_v1 judgments
    if cdid and cdid in judgments:
        jtxt = judgments[cdid]
        if isinstance(cs, int) and isinstance(ce, int) and 0 <= cs < ce <= len(jtxt):
            span = jtxt[max(0, cs - 400) : min(len(jtxt), ce + 400)]
            if _overlap_match(ctext, span, 0.25):
                return True
        if _overlap_match(ctext, jtxt, 0.35):
            return True

    return False


def score_task3_run(
    run_result: dict[str, Any],
    *,
    data_dir: Path | str = DEFAULT_DATA_DIR,
) -> dict[str, Any]:
    data_path = Path(data_dir)
    ref_path = data_path / "research" / "reference_evidence.json"
    ref_data = json.loads(ref_path.read_text(encoding="utf-8"))
    judgments = _load_judgments(str(data_path.resolve()))

    qid = run_result["question_id"]
    strategy = run_result.get("strategy", "")
    q_ref = next(q for q in ref_data["questions"] if q["question_id"] == qid)
    ev_by_id = {e["evidence_id"]: e for e in ref_data["evidence"]}

    raw_claims = run_result.get("claims", [])
    all_claims = [c if isinstance(c, dict) else {"text": str(c)} for c in (raw_claims if isinstance(raw_claims, list) else [])]
    full_text = " ".join(
        [
            " ".join(str(x) for x in run_result.get("issues", [])),
            " ".join(str(x) for x in run_result.get("competing_interpretations", [])),
            " ".join(str(c.get("text", "")) for c in all_claims),
            " ".join(str(x) for x in run_result.get("missing_facts", [])),
        ]
    )

    # 1. Issue / required findings coverage
    req_findings = q_ref.get("required_findings", [])
    covered_findings = sum(1 for rf in req_findings if _overlap_match(rf.get("finding", ""), full_text, 0.30))
    issue_coverage = round(covered_findings / len(req_findings), 4) if req_findings else 1.0

    # 2. Evidence coverage: document-level AND passage offset-overlap level
    needed_ev_ids: set[str] = set()
    for rf in req_findings:
        needed_ev_ids.update(rf.get("evidence_ids", []))
    needed_docs = {ev_by_id[eid]["document_id"] for eid in needed_ev_ids if eid in ev_by_id}
    found_docs = set(run_result.get("evidence_doc_ids", [])) | {
        c.get("cited_document_id") for c in all_claims if c.get("cited_document_id")
    }
    ev_hits = len(needed_docs & found_docs)
    evidence_coverage = round(ev_hits / len(needed_docs), 4) if needed_docs else 1.0

    passage_hits = 0
    for eid in needed_ev_ids:
        ev = ev_by_id.get(eid)
        if not ev:
            continue
        edid = ev.get("document_id")
        es = ev.get("start") if isinstance(ev.get("start"), int) else ev.get("source_start")
        ee = ev.get("end") if isinstance(ev.get("end"), int) else ev.get("source_end")
        etext = ev.get("text", "")
        matched = False
        for c in all_claims:
            if c.get("cited_document_id") == edid:
                if _intervals_overlap(c.get("start"), c.get("end"), es, ee):
                    matched = True
                    break
                if etext and _overlap_match(etext, str(c.get("text", "")), 0.30):
                    matched = True
                    break
        if not matched and edid in found_docs and etext and _overlap_match(etext, full_text, 0.35):
            matched = True
        if matched:
            passage_hits += 1
    passage_coverage = round(passage_hits / len(needed_ev_ids), 4) if needed_ev_ids else 1.0

    # 3. Agent's OWN claims: False Acceptance & False Rejection
    checked_claims = q_ref.get("checked_claims", [])
    supported_refs = [c for c in checked_claims if c.get("label") == "supported"]
    unsupported_refs = [c for c in checked_claims if c.get("label") == "unsupported"]

    kept_claims = [c for c in all_claims if c.get("verdict", "supported") != "unsupported"]
    false_acceptances = sum(
        1
        for c in kept_claims
        if not _is_claim_supported(
            c,
            needed_ev_ids=needed_ev_ids,
            ev_by_id=ev_by_id,
            needed_docs=needed_docs,
            unsupported_refs=unsupported_refs,
            supported_refs=supported_refs,
            judgments=judgments,
        )
    )
    kept_count = len(kept_claims)
    false_acceptance_rate = round(false_acceptances / kept_count, 4) if kept_count > 0 else 0.0

    has_verifier = strategy in ("S3_iterative_verified", "S4_adversarial_reopen")
    rejected_trace_claims = [
        {
            "text": t.get("claim", ""),
            "cited_document_id": t.get("cited_document_id", ""),
        }
        for t in run_result.get("trace", [])
        if t.get("hop") == "verifier_demote" or (t.get("kind") == "verify" and t.get("verdict") == "unsupported")
    ]
    rejected_count = len(rejected_trace_claims)
    if has_verifier:
        false_rejections = sum(
            1
            for rc in rejected_trace_claims
            if _is_claim_supported(
                rc,
                needed_ev_ids=needed_ev_ids,
                ev_by_id=ev_by_id,
                needed_docs=needed_docs,
                unsupported_refs=unsupported_refs,
                supported_refs=supported_refs,
                judgments=judgments,
            )
        )
        false_rejection_rate: float | None = round(false_rejections / rejected_count, 4) if rejected_count > 0 else 0.0
    else:
        false_rejections = 0
        false_rejection_rate = None  # n/a for strategies without an independent verifier

    supported_kept = sum(1 for c in kept_claims if c.get("verdict", "partly_supported") == "supported")
    claim_support = round(supported_kept / len(all_claims), 4) if all_claims else 0.0

    # 4. Additional offline metrics per EVALUATION_GUIDE.md:
    # (a) competing_evidence_coverage: required adverse/competing/qualifying reference items addressed or cited
    comp_interps = [str(x).strip() for x in (run_result.get("competing_interpretations") or []) if len(str(x).strip()) > 15]
    adverse_ev_ids = [
        eid
        for eid in sorted(needed_ev_ids)
        if eid in ev_by_id
        and any(
            kw in str(ev_by_id[eid].get("role_in_reference", "")).lower()
            for kw in ("competing", "qualification", "does not address")
        )
    ]
    if adverse_ev_ids:
        adverse_hits = 0
        for eid in adverse_ev_ids:
            ev = ev_by_id[eid]
            edid = ev.get("document_id")
            es = ev.get("start") if isinstance(ev.get("start"), int) else ev.get("source_start")
            ee = ev.get("end") if isinstance(ev.get("end"), int) else ev.get("source_end")
            etext = ev.get("text", "")
            hit = False
            for c in all_claims:
                if c.get("cited_document_id") == edid:
                    if _intervals_overlap(c.get("start"), c.get("end"), es, ee) or (
                        etext and _overlap_match(etext, str(c.get("text", "")), 0.25)
                    ):
                        hit = True
                        break
            if not hit and edid in found_docs and etext and _overlap_match(etext, full_text, 0.30):
                hit = True
            if hit:
                adverse_hits += 1
        comp_cov: float | None = round(adverse_hits / len(adverse_ev_ids), 4)
        comp_num: int | None = adverse_hits
        comp_den: int | None = len(adverse_ev_ids)
    else:
        comp_cov = None
        comp_num = None
        comp_den = None

    # (b) cited_id_and_offsets_valid: cited document_id exists in judgments/story and offsets are in-bounds
    story_ids = {"matter-a-petition", "matter-a-response", "matter-a-meeting"}
    cit_resolved = 0
    for c in all_claims:
        cdid = str(c.get("cited_document_id") or "").strip()
        if not cdid:
            continue
        if cdid in judgments:
            cs, ce = c.get("start"), c.get("end")
            if isinstance(cs, int) and isinstance(ce, int) and (cs > 0 or ce > 0):
                if 0 <= cs < ce <= len(judgments[cdid]):
                    cit_resolved += 1
            else:
                cit_resolved += 1
        elif cdid in story_ids:
            cit_resolved += 1
    cit_res_rate = round(cit_resolved / len(all_claims), 4) if all_claims else 0.0

    u = run_result.get("usage", {})
    return {
        "issue_coverage": issue_coverage,
        "findings_covered": covered_findings,
        "findings_total": len(req_findings),
        "evidence_coverage": evidence_coverage,
        "evidence_docs_hit": ev_hits,
        "evidence_docs_total": len(needed_docs),
        "passage_coverage": passage_coverage,
        "passages_hit": passage_hits,
        "passages_total": len(needed_ev_ids),
        "competing_evidence_coverage": comp_cov,
        "competing_evidence_num": comp_num,
        "competing_evidence_den": comp_den,
        "competing_interpretations_stated": len(comp_interps),
        "cited_id_and_offsets_valid": cit_res_rate,
        "citations_resolved": cit_resolved,
        "citations_total": len(all_claims),
        "claim_support": claim_support,
        "claims_supported": supported_kept,
        "claims_total": len(all_claims),
        "unsupported_conclusions_count": false_acceptances,
        "unsupported_conclusions_rate": false_acceptance_rate,
        "kept_claims_count": kept_count,
        "rejected_claims_count": rejected_count,
        "false_acceptance_rate": false_acceptance_rate,
        "false_acceptances": false_acceptances,
        "false_acceptance_denom": kept_count,
        "false_rejection_rate": false_rejection_rate,
        "false_rejections": false_rejections,
        "false_rejection_denom": rejected_count if has_verifier else None,
        "resources_used": run_result.get("used_resources", []),
        "retrieval_modes_used": run_result.get("retrieval_modes_used", []),
        "model_calls": u.get("model_calls", 0),
        "input_tokens": u.get("input_tokens", 0),
        "output_tokens": u.get("output_tokens", 0),
        "elapsed_seconds": u.get("elapsed_seconds", 0.0),
    }
