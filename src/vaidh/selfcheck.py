"""Packaging & integrity selfcheck: python -m vaidh.selfcheck"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from vaidh import DEFAULT_DATA_DIR, PROJECT_ROOT
from vaidh.core.runner import run_common_case
from vaidh.llm import LLM, LLMConfig


def main() -> int:
    checks: list[tuple[str, bool, str]] = []

    # 1. verify_data.py
    proc = subprocess.run(
        [sys.executable, str(DEFAULT_DATA_DIR / "verify_data.py")],
        cwd=str(DEFAULT_DATA_DIR),
        capture_output=True,
        text=True,
    )
    checks.append(("verify_data.py", proc.returncode == 0, f"rc={proc.returncode}"))

    # 2. Grep src/ and adapter/ for evaluation-only filenames
    forbidden = ("expected.json", "reference_evidence.json")
    leaks: list[str] = []
    for folder in (PROJECT_ROOT / "src", PROJECT_ROOT / "adapter"):
        if not folder.exists():
            continue
        for py in folder.rglob("*.py"):
            if py.name == "selfcheck.py":
                continue
            txt = py.read_text(encoding="utf-8")
            for f in forbidden:
                if f in txt:
                    leaks.append(f"{py.relative_to(PROJECT_ROOT)}:{f}")
    checks.append(("no_eval_files_in_src_adapter", len(leaks) == 0, ", ".join(leaks) or "clean"))

    # 3. Adapter schema check on 2 cases (mock mode)
    cases = json.loads((DEFAULT_DATA_DIR / "common" / "cases.json").read_text(encoding="utf-8"))[:2]
    mock_llm = LLM(
        LLMConfig(provider="mock"),
        mock_fn=lambda m, t: {"text": json.dumps({"outcome": "success", "facts": {"ok": True}}), "tool_calls": []},
    )
    schema_ok = True
    for c in cases:
        res = run_common_case(c, mode="proposed", llm=mock_llm)
        for k in ("outcome", "facts", "state", "evidence_ids", "trace", "usage"):
            if k not in res:
                schema_ok = False
    checks.append(("adapter_schema_2_cases", schema_ok, "2/2 valid"))

    all_ok = all(ok for _, ok, _ in checks)
    print("\n=== VAIDH SELFCHECK ===")
    for name, ok, detail in checks:
        tag = "GREEN PASS" if ok else "RED FAIL  "
        print(f"[{tag}] {name:30s} ({detail})")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
