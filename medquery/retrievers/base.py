"""Common interface for all retrievers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from medquery.data import Document


@dataclass
class Hit:
    doc_id: str
    score: float
    rank: int  # 1-based


class Retriever(ABC):
    """Index a list of documents once, then rank them for each query."""

    name: str = "base"

    def __init__(self) -> None:
        self.doc_ids: list[str] = []
        self.docs: dict[str, Document] = {}

    def index(self, docs: list[Document]) -> "Retriever":
        self.doc_ids = [d.doc_id for d in docs]
        self.docs = {d.doc_id: d for d in docs}
        self._build(docs)
        return self

    @abstractmethod
    def _build(self, docs: list[Document]) -> None:
        ...

    @abstractmethod
    def score_all(self, queries: list[str]) -> np.ndarray:
        """Return a (n_queries, n_docs) score matrix, higher = more relevant."""

    def search(self, queries: list[str], top_k: int = 100) -> list[list[Hit]]:
        scores = self.score_all(queries)
        k = min(top_k, scores.shape[1])
        results = []
        for row in scores:
            idx = np.argpartition(-row, k - 1)[:k]
            idx = idx[np.argsort(-row[idx], kind="stable")]
            results.append([Hit(self.doc_ids[j], float(row[j]), r + 1)
                            for r, j in enumerate(idx)])
        return results
