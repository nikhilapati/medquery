"""Choose retriever hyper-parameters on the 200-question dev split.

    python scripts/tune.py --data_dir data/processed

Grid-searches BM25 (k1, b, stop-word removal) and the RRF constant k of the
hybrid, selecting by dev MRR. Test questions are never used here.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from medquery.data import load_corpus, load_questions  # noqa: E402
from medquery.metrics import retrieval_report  # noqa: E402
from medquery.pipeline import run_retrieval  # noqa: E402
from medquery.retrievers import BM25Retriever, DenseRetriever, HybridRRFRetriever  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/processed")
    ap.add_argument("--output", default="outputs/tuning.json")
    ap.add_argument("--skip_dense", action="store_true")
    a = ap.parse_args()

    docs = load_corpus(ROOT / a.data_dir)
    dev = load_questions(ROOT / a.data_dir, "dev")
    print(f"Tuning on {len(dev)} dev questions, {len(docs)} abstracts")
    results = {"bm25": [], "rrf": []}

    best = None
    for k1, b, sw in itertools.product([0.9, 1.2, 1.5, 2.0], [0.4, 0.6, 0.75, 0.9], [True, False]):
        r = BM25Retriever(k1=k1, b=b, remove_stopwords=sw).index(docs)
        m = retrieval_report(run_retrieval(r, dev)[1])
        results["bm25"].append({"k1": k1, "b": b, "remove_stopwords": sw, **m})
        if best is None or m["mrr"] > best[1]["mrr"]:
            best = ({"k1": k1, "b": b, "remove_stopwords": sw}, m)
    print("best BM25:", best)
    results["best_bm25"] = best[0]

    if not a.skip_dense:
        bm25 = BM25Retriever(**best[0]).index(docs)
        dense = DenseRetriever(cache_dir=ROOT / "outputs/cache").index(docs)
        results["dense_dev"] = retrieval_report(run_retrieval(dense, dev)[1])
        print("BGE-M3 dev:", results["dense_dev"])
        for k in [5, 10, 20, 30, 60, 100]:
            h = HybridRRFRetriever([bm25, dense], k=k).index(docs)
            m = retrieval_report(run_retrieval(h, dev)[1])
            results["rrf"].append({"k": k, **m})
            print(f"RRF k={k}: {m}")

    out = ROOT / a.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print("saved", out)


if __name__ == "__main__":
    main()
