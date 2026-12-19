"""Pre-compute BGE-M3 embeddings for a large corpus in resumable shards.

    python scripts/encode_corpus.py --data_dir data/processed

Useful on a CPU-only machine: if it is interrupted, re-running it continues
from the last finished shard. The final matrix is written to the same cache
file that DenseRetriever looks for, so main.py picks it up automatically.
On a GPU you can skip this script; main.py encodes the corpus itself.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from medquery.data import load_corpus  # noqa: E402
from medquery.retrievers import DenseRetriever  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/processed")
    ap.add_argument("--cache_dir", default="outputs/cache")
    ap.add_argument("--model", default="BAAI/bge-m3")
    ap.add_argument("--shard_size", type=int, default=250)
    ap.add_argument("--batch_size", type=int, default=8)
    a = ap.parse_args()

    docs = load_corpus(ROOT / a.data_dir)
    r = DenseRetriever(a.model, batch_size=a.batch_size, cache_dir=ROOT / a.cache_dir)
    final = r._cache_path(docs)
    if final.exists():
        print("already done:", final)
        return
    shard_dir = final.with_suffix("")
    shard_dir.mkdir(parents=True, exist_ok=True)
    n_shards = (len(docs) + a.shard_size - 1) // a.shard_size
    for s in range(n_shards):
        out = shard_dir / f"{s:04d}.npy"
        if out.exists():
            continue
        t = time.time()
        chunk = docs[s * a.shard_size:(s + 1) * a.shard_size]
        np.save(out, r.encode([f"{d.title} {d.text}".strip() for d in chunk]))
        print(f"shard {s + 1}/{n_shards} done in {time.time() - t:.0f}s", flush=True)
    emb = np.concatenate([np.load(shard_dir / f"{s:04d}.npy") for s in range(n_shards)])
    np.save(final, emb)
    print("saved", final, emb.shape)


if __name__ == "__main__":
    main()
