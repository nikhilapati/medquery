"""Hybrid retrieval: Reciprocal Rank Fusion (RRF) of several retrievers.

score(d) = sum over retrievers r of 1 / (k + rank_r(d))
Documents that are ranked highly by either retriever rise to the top.
"""

from __future__ import annotations

import numpy as np

from medquery.data import Document
from medquery.retrievers.base import Retriever


def ranks_from_scores(scores: np.ndarray) -> np.ndarray:
    """1-based rank of every document for every query (ties broken by order)."""
    order = np.argsort(-scores, axis=1, kind="stable")
    ranks = np.empty_like(order)
    rows = np.arange(scores.shape[0])[:, None]
    ranks[rows, order] = np.arange(1, scores.shape[1] + 1)
    return ranks


class HybridRRFRetriever(Retriever):
    name = "hybrid"

    def __init__(self, retrievers: list[Retriever], k: int = 60) -> None:
        super().__init__()
        self.retrievers = retrievers
        self.k = k

    def _build(self, docs: list[Document]) -> None:
        for r in self.retrievers:
            if r.doc_ids != self.doc_ids:  # not yet indexed on this corpus
                r.index(docs)

    def score_all(self, queries: list[str]) -> np.ndarray:
        fused = np.zeros((len(queries), len(self.doc_ids)), dtype=np.float64)
        for r in self.retrievers:
            fused += 1.0 / (self.k + ranks_from_scores(r.score_all(queries)))
        return fused.astype(np.float32)
