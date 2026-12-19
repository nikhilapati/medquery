"""End-to-end pipeline: retrieve -> evaluate -> (optionally) generate answers."""

from __future__ import annotations

import csv
import json
import logging
import time
from pathlib import Path

from medquery.data import Document, Question, write_jsonl
from medquery.generator import Generator
from medquery.metrics import gold_rank, label_report, retrieval_report
from medquery.retrievers import (BM25Retriever, DenseRetriever,
                                 HybridRRFRetriever, Retriever)

log = logging.getLogger(__name__)

# Defaults chosen on the 200-question dev split (see scripts/tune.py and the report).
DEFAULTS = {
    "bm25": {"k1": 2.0, "b": 0.75, "remove_stopwords": False},
    "dense": {"model_name": "BAAI/bge-m3", "max_length": 512},
    "rrf_k": 60,
}


def build_retrievers(names: list[str], cache_dir: Path, dense_model: str | None = None,
                     bm25_params: dict | None = None, rrf_k: int | None = None,
                     batch_size: int = 16) -> dict[str, Retriever]:
    """Create the requested retrievers, sharing BM25 / dense with the hybrid."""
    out: dict[str, Retriever] = {}
    bm25 = dense = None
    if {"bm25", "hybrid"} & set(names):
        bm25 = BM25Retriever(**(bm25_params or DEFAULTS["bm25"]))
    if {"bge-m3", "hybrid"} & set(names):
        dense = DenseRetriever(model_name=dense_model or DEFAULTS["dense"]["model_name"],
                               max_length=DEFAULTS["dense"]["max_length"],
                               batch_size=batch_size, cache_dir=cache_dir)
    for n in names:
        if n == "bm25":
            out[n] = bm25
        elif n == "bge-m3":
            out[n] = dense
        elif n == "hybrid":
            out[n] = HybridRRFRetriever([bm25, dense], k=rrf_k or DEFAULTS["rrf_k"])
        else:
            raise ValueError(f"unknown retriever {n}")
    return out


def run_retrieval(retriever: Retriever, questions: list[Question], top_k: int = 100):
    hits = retriever.search([q.question for q in questions], top_k=top_k)
    ranks = [gold_rank(h, q.gold_doc_id) for h, q in zip(hits, questions)]
    return hits, ranks


def run_pipeline(docs: list[Document], questions: list[Question], retriever_names: list[str],
                 output_dir: Path, generator: Generator | None = None, top_k: int = 5,
                 n_generate: int | None = None, dense_model: str | None = None,
                 batch_size: int = 16, rrf_k: int | None = None) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    retrievers = build_retrievers(retriever_names, output_dir.parent / "cache",
                                  dense_model=dense_model, batch_size=batch_size,
                                  rrf_k=rrf_k)
    doc_by_id = {d.doc_id: d for d in docs}
    summary: dict[str, dict] = {}

    for name, r in retrievers.items():
        t0 = time.time()
        if r.doc_ids != [d.doc_id for d in docs]:
            r.index(docs)
        hits, ranks = run_retrieval(r, questions, top_k=100)
        metrics = retrieval_report(ranks)
        metrics["seconds"] = round(time.time() - t0, 1)
        summary[name] = metrics
        log.info("%-7s %s", name, {k: round(v, 3) for k, v in metrics.items()})

        write_jsonl(({"qid": q.qid, "question": q.question, "gold_doc_id": q.gold_doc_id,
                      "gold_rank": rk,
                      "top_k": [{"doc_id": x.doc_id, "score": round(x.score, 4)}
                                for x in h[:top_k]]}
                     for q, h, rk in zip(questions, hits, ranks)),
                    output_dir / f"retrieval_{name}.jsonl")

        if generator is not None:
            sel = questions if n_generate is None else questions[:n_generate]
            rows, preds, golds = [], [], []
            for q, h in zip(sel, hits):
                ctx = [doc_by_id[x.doc_id] for x in h[:top_k]]
                ans = generator.generate(q.question, ctx)
                rows.append({"qid": q.qid, "question": q.question,
                             "retrieved": [d.doc_id for d in ctx],
                             "gold_in_top_k": q.gold_doc_id in [d.doc_id for d in ctx],
                             "answer": ans.text, "pred_label": ans.label,
                             "gold_label": q.label, "reference_answer": q.long_answer,
                             "cited": ans.cited_doc_ids})
                preds.append(ans.label)
                golds.append(q.label)
            write_jsonl(rows, output_dir / f"answers_{name}_{generator.name}.jsonl")
            if any(p not in ("n/a",) for p in preds):
                summary[name]["answers"] = label_report(preds, golds)

    with open(output_dir / "metrics.json", "w") as f:
        json.dump(summary, f, indent=2)
    with open(output_dir / "metrics.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["retriever", "recall@1", "recall@5", "recall@10", "mrr"])
        for n, m in summary.items():
            w.writerow([n] + [f"{m[k]:.4f}" for k in ("recall@1", "recall@5", "recall@10", "mrr")])
    return summary
