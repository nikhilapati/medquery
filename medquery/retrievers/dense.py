"""Semantic retrieval with BGE-M3 dense embeddings + cosine similarity."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import numpy as np

from medquery.data import Document
from medquery.retrievers.base import Retriever

log = logging.getLogger(__name__)


class DenseRetriever(Retriever):
    """Encodes questions and abstracts as unit vectors with a
    sentence-transformers model (default BAAI/bge-m3) and ranks by cosine
    similarity (= dot product of normalized vectors).

    Document embeddings are cached on disk, keyed by model + corpus content,
    so the corpus only has to be encoded once.
    """

    name = "bge-m3"

    def __init__(self, model_name: str = "BAAI/bge-m3", max_length: int = 512,
                 batch_size: int = 16, cache_dir: str | Path | None = None,
                 device: str | None = None) -> None:
        super().__init__()
        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.device = device
        self._model = None
        self.doc_emb: np.ndarray | None = None

    # lazily load so BM25-only runs never import torch
    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            log.info("Loading embedding model %s ...", self.model_name)
            self._model = SentenceTransformer(self.model_name, device=self.device)
            self._model.max_seq_length = self.max_length
        return self._model

    def encode(self, texts: list[str], show_progress: bool = False) -> np.ndarray:
        emb = self.model.encode(texts, batch_size=self.batch_size,
                                normalize_embeddings=True,
                                show_progress_bar=show_progress,
                                convert_to_numpy=True)
        return emb.astype(np.float32)

    def _cache_path(self, docs: list[Document]) -> Path | None:
        if not self.cache_dir:
            return None
        h = hashlib.sha1(self.model_name.encode())
        h.update(str(self.max_length).encode())
        for d in docs:
            h.update(d.doc_id.encode())
            h.update(d.text.encode())
        return self.cache_dir / f"emb_{h.hexdigest()[:16]}.npy"

    def _build(self, docs: list[Document]) -> None:
        path = self._cache_path(docs)
        if path and path.exists():
            log.info("Loading cached document embeddings from %s", path)
            self.doc_emb = np.load(path)
            return
        log.info("Encoding %d documents with %s ...", len(docs), self.model_name)
        self.doc_emb = self.encode([f"{d.title} {d.text}".strip() for d in docs],
                                   show_progress=True)
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, self.doc_emb)

    def score_all(self, queries: list[str]) -> np.ndarray:
        assert self.doc_emb is not None, "call index() first"
        q = self.encode(queries)
        return q @ self.doc_emb.T
