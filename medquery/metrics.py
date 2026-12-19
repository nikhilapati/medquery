"""Evaluation metrics for retrieval and for yes/no/maybe answers."""

from __future__ import annotations

from collections import Counter

from medquery.retrievers.base import Hit


def gold_rank(hits: list[Hit], gold_doc_id: str) -> int | None:
    """1-based rank of the gold abstract, or None if it was not retrieved."""
    for h in hits:
        if h.doc_id == gold_doc_id:
            return h.rank
    return None


def recall_at_k(ranks: list[int | None], k: int) -> float:
    """Share of questions whose gold abstract is in the top-k results."""
    return sum(1 for r in ranks if r is not None and r <= k) / max(len(ranks), 1)


def mean_reciprocal_rank(ranks: list[int | None]) -> float:
    """Average of 1/rank of the gold abstract (0 when it was not retrieved)."""
    return sum(1.0 / r for r in ranks if r is not None) / max(len(ranks), 1)


def retrieval_report(ranks: list[int | None], ks=(1, 5, 10)) -> dict[str, float]:
    out = {f"recall@{k}": recall_at_k(ranks, k) for k in ks}
    out["mrr"] = mean_reciprocal_rank(ranks)
    return out


def label_report(pred: list[str], gold: list[str]) -> dict[str, float]:
    """Accuracy and macro-F1 over yes / no / maybe (unparsed predictions count as wrong)."""
    labels = ["yes", "no", "maybe"]
    n = max(len(gold), 1)
    acc = sum(p == g for p, g in zip(pred, gold)) / n
    f1s = []
    for lab in labels:
        tp = sum(p == lab and g == lab for p, g in zip(pred, gold))
        fp = sum(p == lab and g != lab for p, g in zip(pred, gold))
        fn = sum(p != lab and g == lab for p, g in zip(pred, gold))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return {"accuracy": acc, "macro_f1": sum(f1s) / len(f1s),
            "n": len(gold), "pred_dist": dict(Counter(pred))}
