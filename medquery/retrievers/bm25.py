"""Keyword retrieval with Okapi BM25 (rank_bm25)."""

from __future__ import annotations

import re

import numpy as np
from rank_bm25 import BM25Okapi

from medquery.data import Document
from medquery.retrievers.base import Retriever

_TOKEN = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")

# Small English stop-word list (kept in code so there is no NLTK download).
STOPWORDS = set("""
a about above after again against all am an and any are as at be because been
before being below between both but by can could did do does doing down during
each few for from further had has have having he her here hers herself him
himself his how i if in into is it its itself just me more most my myself no nor
not of off on once only or other our ours ourselves out over own same she should
so some such than that the their theirs them themselves then there these they
this those through to too under until up very was we were what when where which
while who whom why will with would you your yours yourself yourselves
""".split())


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    """Lower-case, split on non-alphanumerics, optionally drop stop words."""
    toks = _TOKEN.findall(text.lower())
    if remove_stopwords:
        toks = [t for t in toks if t not in STOPWORDS]
    return toks


class BM25Retriever(Retriever):
    name = "bm25"

    def __init__(self, k1: float = 1.2, b: float = 0.75,
                 remove_stopwords: bool = True) -> None:
        super().__init__()
        self.k1, self.b, self.remove_stopwords = k1, b, remove_stopwords
        self.bm25: BM25Okapi | None = None

    def _build(self, docs: list[Document]) -> None:
        corpus = [tokenize(f"{d.title} {d.text}", self.remove_stopwords) for d in docs]
        self.bm25 = BM25Okapi(corpus, k1=self.k1, b=self.b)

    def score_all(self, queries: list[str]) -> np.ndarray:
        assert self.bm25 is not None, "call index() first"
        return np.vstack([self.bm25.get_scores(tokenize(q, self.remove_stopwords))
                          for q in queries]).astype(np.float32)
