"""Cached bge-m3 query embedding client delegating encoding to .venv-embed."""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from vaidh import PROJECT_ROOT

DEFAULT_CACHE_DIR = PROJECT_ROOT / "runs" / "cache_embeddings"
EMBED_PYTHON = PROJECT_ROOT / ".venv-embed" / "bin" / "python"
WORKER_SCRIPT = Path(__file__).resolve().with_name("embed_worker.py")


def query_hash(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()[:24]


def embed_queries_batch(
    texts: list[str],
    *,
    cache_dir: Path | None = None,
) -> dict[str, np.ndarray]:
    """Return {text: float32_vector} for all texts, encoding missing ones via .venv-embed."""
    cdir = Path(cache_dir) if cache_dir else DEFAULT_CACHE_DIR
    cdir.mkdir(parents=True, exist_ok=True)

    result: dict[str, np.ndarray] = {}
    missing: list[dict[str, str]] = []
    seen_keys: set[str] = set()

    for raw in texts:
        q = raw.strip()
        if not q:
            continue
        k = query_hash(q)
        npy_path = cdir / f"{k}.npy"
        if npy_path.exists():
            result[raw] = np.load(npy_path, allow_pickle=False)
        elif k not in seen_keys:
            seen_keys.add(k)
            missing.append({"key": k, "text": q})

    if missing and EMBED_PYTHON.exists() and WORKER_SCRIPT.exists():
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
            json.dump(missing, tf, ensure_ascii=False)
            tmp_path = Path(tf.name)
        try:
            subprocess.run(
                [str(EMBED_PYTHON), str(WORKER_SCRIPT), "--input-json", str(tmp_path), "--cache-dir", str(cdir)],
                check=True,
                timeout=300,
                capture_output=True,
                text=True,
            )
        except Exception:
            pass
        finally:
            tmp_path.unlink(missing_ok=True)

        for raw in texts:
            if raw not in result and raw.strip():
                npy_path = cdir / f"{query_hash(raw)}.npy"
                if npy_path.exists():
                    result[raw] = np.load(npy_path, allow_pickle=False)

    return result


def embed_query(text: str, *, cache_dir: Path | None = None) -> np.ndarray | None:
    """Return cached or freshly encoded bge-m3 vector for a single query, or None if unavailable."""
    res = embed_queries_batch([text], cache_dir=cache_dir)
    return res.get(text)
