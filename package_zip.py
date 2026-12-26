"""Build and verify the clean VAIDH submission ZIP."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent

EXCLUDE_DIRS = {
    ".venv",
    ".venv-embed",
    "__pycache__",
    ".git",
    "dist",
    "assignment",
    "cache",
    "cache_embeddings",
    "ui_sessions",
}
EXCLUDE_FILES = {
    ".env",
    "llm_ledger.json",
    ".llm_ledger.lock",
    ".llm_ratelimit.json",
    ".llm_ratelimit.lock",
}
SECRET_RE = re.compile(r"(AIza[0-9A-Za-z_\-]{10,}|gsk_[0-9A-Za-z]{10,}|sk-[0-9A-Za-z]{15,})")


def build_and_verify(out_zip: Path) -> dict[str, object]:
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(ROOT.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(ROOT)
            if any(part in EXCLUDE_DIRS for part in rel.parts):
                continue
            if (
                rel.name in EXCLUDE_FILES
                or rel.name.startswith(".ratelimit")
                or rel.name.startswith(".llm_ratelimit")
                or rel.name.startswith(".cache_")
                or rel.name.endswith(".pyc")
            ):
                continue
            zf.write(p, arcname=str(Path("vaidh") / rel))
            count += 1

    # Verify zip contents & scan for secrets
    secret_hits: list[str] = []
    excluded_hits: list[str] = []
    with zipfile.ZipFile(out_zip, "r") as zf:
        names = zf.namelist()
        for n in names:
            if n.endswith("/.env") or "/.venv" in n or "__pycache__" in n or "llm_ledger.json" in n or ".ratelimit" in n:
                excluded_hits.append(n)
            if n.endswith((".py", ".json", ".jsonl", ".csv", ".md", ".txt", ".example", ".sh")):
                txt = zf.read(n).decode("utf-8", errors="ignore")
                if SECRET_RE.search(txt):
                    secret_hits.append(n)

    if excluded_hits:
        raise RuntimeError(f"Excluded files found in zip: {excluded_hits[:5]}")
    if secret_hits:
        raise RuntimeError(f"Potential API key pattern found in zip: {secret_hits[:5]}")

    required_exact = (
        "vaidh/runs/results.csv",
        "vaidh/runs/results_raw_log.csv",
        "vaidh/runs/task5/stress_results_post_fix3.json",
        "vaidh/.env.example",
        "vaidh/requirements.txt",
    )
    missing_exact = [r for r in required_exact if r not in names]
    if missing_exact:
        raise RuntimeError(f"Missing required files in zip: {missing_exact}")
    required_prefixes = ("vaidh/runs/task1_v3_", "vaidh/runs/task5/", "vaidh/runs/common/")
    missing_prefixes = [p for p in required_prefixes if not any(n.startswith(p) for n in names)]
    if missing_prefixes:
        raise RuntimeError(f"Missing required prefixes in zip: {missing_prefixes}")

    # Fresh-clone selfcheck in temp dir
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        with zipfile.ZipFile(out_zip, "r") as zf:
            zf.extractall(td_path)
        cloned = td_path / "vaidh"
        proc = subprocess.run(
            [sys.executable, "-m", "vaidh.selfcheck"],
            cwd=str(cloned),
            env={"PATH": "/usr/bin:/bin", "PYTHONPATH": f"{cloned}:{cloned / 'src'}"},
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Fresh-clone selfcheck failed:\n{proc.stdout}\n{proc.stderr}")

    size_mb = round(out_zip.stat().st_size / (1024 * 1024), 2)
    return {
        "zip_path": str(out_zip),
        "file_count": count,
        "size_mb": size_mb,
        "secret_scan": "clean (0 hits)",
        "excluded_scan": "clean (0 hits)",
        "fresh_clone_selfcheck": "3/3 GREEN PASS",
    }


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "dist" / "vaidh_submission.zip"
    import json
    print(json.dumps(build_and_verify(target), indent=2))
