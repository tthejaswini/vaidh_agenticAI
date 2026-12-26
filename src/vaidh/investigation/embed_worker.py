"""Standalone bge-m3 query encoder worker executed inside .venv-embed."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

MODEL_ID = "BAAI/bge-m3"
REVISION = "5617a9f61b028005a4858fdac845db406aefb181"


def main() -> None:
    parser = argparse.ArgumentParser(description="Encode queries with BAAI/bge-m3 into .npy cache.")
    parser.add_argument("--input-json", required=True, help="Path to JSON list of {key, text} objects.")
    parser.add_argument("--cache-dir", required=True, help="Directory to write <key>.npy files.")
    args = parser.parse_args()

    items = json.loads(Path(args.input_json).read_text(encoding="utf-8"))
    if not items:
        return

    from sentence_transformers import SentenceTransformer  # type: ignore

    model = SentenceTransformer(MODEL_ID, revision=REVISION, device="cpu")
    texts = [it["text"] for it in items]
    vecs = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
    vecs = np.asarray(vecs, dtype=np.float32)

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    for it, vec in zip(items, vecs):
        out_path = cache_dir / f"{it['key']}.npy"
        np.save(out_path, vec, allow_pickle=False)


if __name__ == "__main__":
    main()
