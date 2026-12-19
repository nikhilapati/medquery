"""Error analysis and figures from a full run's retrieval files.

    python scripts/analyze.py --run_dir outputs/test --data_dir data/processed

Produces:
* recall_at_k.png        - Recall@k curves (k = 1..20) for each retriever
* overlap_buckets.png    - Recall@1 grouped by word overlap between question and abstract
* analysis.json          - win/loss counts and example questions
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from medquery.data import load_corpus, load_questions  # noqa: E402
from medquery.retrievers.bm25 import tokenize  # noqa: E402

COLORS = {"bm25": "#2F6DB5", "bge-m3": "#D9822B", "hybrid": "#3A9E6B"}
LABELS = {"bm25": "BM25", "bge-m3": "BGE-M3", "hybrid": "Hybrid (RRF)"}


def load_ranks(run_dir: Path) -> dict[str, dict[str, int | None]]:
    out = {}
    for name in ("bm25", "bge-m3", "hybrid"):
        p = run_dir / f"retrieval_{name}.jsonl"
        if p.exists():
            with open(p) as f:
                out[name] = {r["qid"]: r["gold_rank"] for r in map(json.loads, f)}
    return out


def overlap(question: str, abstract: str) -> float:
    """Share of the question's content words that also appear in the abstract."""
    q = set(tokenize(question))
    return len(q & set(tokenize(abstract))) / (len(q) or 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", default="outputs/test")
    ap.add_argument("--data_dir", default="data/processed")
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    run = ROOT / a.run_dir
    ranks = load_ranks(run)
    docs = {d.doc_id: d for d in load_corpus(ROOT / a.data_dir)}
    qs = {q.qid: q for q in load_questions(ROOT / a.data_dir, a.split)}
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

    # Recall@k curves
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    ks = list(range(1, 21))
    for n, r in ranks.items():
        vals = list(r.values())
        ax.plot(ks, [sum(1 for x in vals if x and x <= k) / len(vals) for k in ks],
                marker="o", ms=3, lw=1.6, color=COLORS[n], label=LABELS[n])
    ax.set_xlabel("k (number of abstracts retrieved)")
    ax.set_ylabel("Recall@k")
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.grid(alpha=.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(run / "recall_at_k.png", dpi=200)

    # Recall@1 by lexical overlap bucket
    ov = {qid: overlap(q.question, docs[q.gold_doc_id].text) for qid, q in qs.items()}
    edges = [0, .5, .7, .85, 1.01]
    names = ["<50%", "50-70%", "70-85%", ">=85%"]
    buckets = {nm: [qid for qid, v in ov.items() if lo <= v < hi]
               for nm, lo, hi in zip(names, edges, edges[1:])}
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    w = 0.8 / max(len(ranks), 1)
    bucket_stats = {}
    for i, (n, r) in enumerate(ranks.items()):
        ys = []
        for nm in names:
            ids = buckets[nm]
            ys.append(sum(1 for q in ids if r[q] == 1) / len(ids) if ids else 0)
        bucket_stats[n] = dict(zip(names, ys))
        ax.bar([j + (i - (len(ranks) - 1) / 2) * w for j in range(len(names))], ys, w,
               color=COLORS[n], label=LABELS[n])
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([f"{nm}\n(n={len(buckets[nm])})" for nm in names])
    ax.set_xlabel("Question words found in the gold abstract")
    ax.set_ylabel("Recall@1")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(run / "overlap_buckets.png", dpi=200)

    # Wins / losses and examples
    res = {"overlap_buckets": {nm: len(v) for nm, v in buckets.items()},
           "recall1_by_bucket": bucket_stats}
    if "bm25" in ranks and "bge-m3" in ranks:
        b, d = ranks["bm25"], ranks["bge-m3"]
        hit = lambda x: x is not None and x <= 5  # noqa: E731
        res["top5"] = {
            "both": sum(hit(b[q]) and hit(d[q]) for q in qs),
            "bm25_only": sum(hit(b[q]) and not hit(d[q]) for q in qs),
            "bge_only": sum(hit(d[q]) and not hit(b[q]) for q in qs),
            "neither": sum(not hit(b[q]) and not hit(d[q]) for q in qs),
        }
        res["top1"] = {
            "bm25_better": sum((b[q] or 999) < (d[q] or 999) for q in qs),
            "bge_better": sum((d[q] or 999) < (b[q] or 999) for q in qs),
            "tie": sum((b[q] or 999) == (d[q] or 999) for q in qs),
        }

        def ex(cond, n=4):
            rows = [q for q in qs if cond(q)]
            rows.sort(key=lambda q: ov[q])
            return [{"qid": q, "question": qs[q].question, "bm25_rank": b[q], "bge_rank": d[q],
                     "overlap": round(ov[q], 2), "abstract_start": docs[qs[q].gold_doc_id].text[:200]}
                    for q in rows[:n]]
        res["examples_bge_wins"] = ex(lambda q: hit(d[q]) and not hit(b[q]))
        res["examples_bm25_wins"] = ex(lambda q: hit(b[q]) and not hit(d[q]))
        res["examples_both_fail"] = ex(lambda q: not hit(b[q]) and not hit(d[q]))
    (run / "analysis.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if not k.startswith("examples")}, indent=2))


if __name__ == "__main__":
    main()
