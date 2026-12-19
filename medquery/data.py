"""Data loading and preprocessing for MedQuery.

The pipeline works on two JSON-lines files that live in one data folder:

* ``corpus.jsonl``    - one abstract per line: {"doc_id", "title", "text"}
* ``questions.jsonl`` - one question per line:
  {"qid", "question", "gold_doc_id", "label", "long_answer", "split"}

``scripts/prepare_data.py`` builds these files from the raw PubMedQA releases;
the small sample in ``demo_data/`` has exactly the same format.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable

_WS = re.compile(r"\s+")


@dataclass
class Document:
    doc_id: str
    text: str
    title: str = ""


@dataclass
class Question:
    qid: str
    question: str
    gold_doc_id: str
    label: str = ""          # PubMedQA yes / no / maybe
    long_answer: str = ""    # the abstract's conclusion (reference answer)
    split: str = "test"      # "dev" (tuning) or "test" (final evaluation)


# --------------------------------------------------------------------------- #
# Text cleaning
# --------------------------------------------------------------------------- #
def normalize_whitespace(text: str) -> str:
    return _WS.sub(" ", text or "").strip()


def contexts_to_abstract(contexts: Iterable[str]) -> str:
    """PubMedQA stores an abstract as a list of section paragraphs."""
    return normalize_whitespace(" ".join(c for c in contexts if c))


# --------------------------------------------------------------------------- #
# Reading / writing the processed format
# --------------------------------------------------------------------------- #
def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(rows: Iterable, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(asdict(r) if hasattr(r, "__dataclass_fields__") else r,
                               ensure_ascii=False) + "\n")


def load_corpus(data_dir: str | Path) -> list[Document]:
    return [Document(**r) for r in _read_jsonl(Path(data_dir) / "corpus.jsonl")]


def load_questions(data_dir: str | Path, split: str | None = None) -> list[Question]:
    qs = [Question(**r) for r in _read_jsonl(Path(data_dir) / "questions.jsonl")]
    if split and split != "all":
        qs = [q for q in qs if q.split == split]
    return qs


# --------------------------------------------------------------------------- #
# Building the corpus from raw PubMedQA files
# --------------------------------------------------------------------------- #
def parse_pubmedqa_json(path: str | Path) -> dict[str, dict]:
    """Load an original PubMedQA json file (ori_pqal.json / ori_pqau.json)."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_dataset(pqal: dict[str, dict],
                  distractors: dict[str, dict] | None = None,
                  n_distractors: int = 9000,
                  n_dev: int = 200,
                  seed: int = 42) -> tuple[list[Document], list[Question]]:
    """Create the retrieval corpus and the question set.

    * Every labeled question's own abstract becomes a gold document.
    * ``n_distractors`` abstracts are sampled (with a fixed seed) from the
      unlabeled PubMedQA part and added to make retrieval non-trivial.
    * Empty and duplicate abstracts are dropped.
    * Questions are split into ``n_dev`` tuning questions and the rest for test.
    """
    rng = random.Random(seed)
    docs: list[Document] = []
    seen_text: set[str] = set()
    questions: list[Question] = []

    for pmid, rec in pqal.items():
        text = contexts_to_abstract(rec["CONTEXTS"])
        if not text:
            continue
        key = text.lower()
        if key in seen_text:      # duplicate abstract -> drop the question too
            continue
        seen_text.add(key)
        docs.append(Document(doc_id=str(pmid), text=text))
        questions.append(Question(qid=str(pmid),
                                  question=normalize_whitespace(rec["QUESTION"]),
                                  gold_doc_id=str(pmid),
                                  label=rec.get("final_decision", ""),
                                  long_answer=normalize_whitespace(rec.get("LONG_ANSWER", ""))))

    if distractors:
        pool = [k for k in distractors if k not in pqal]
        rng.shuffle(pool)
        added = 0
        for pmid in pool:
            if added >= n_distractors:
                break
            text = contexts_to_abstract(distractors[pmid]["CONTEXTS"])
            if not text or text.lower() in seen_text:
                continue
            seen_text.add(text.lower())
            docs.append(Document(doc_id=str(pmid), text=text))
            added += 1

    order = list(range(len(questions)))
    rng.shuffle(order)
    dev_ids = set(order[:n_dev])
    for i, q in enumerate(questions):
        q.split = "dev" if i in dev_ids else "test"
    return docs, questions


def sample_demo(docs: list[Document], questions: list[Question],
                n_questions: int = 25, n_docs: int = 300,
                seed: int = 42) -> tuple[list[Document], list[Question]]:
    """Small, self-contained sample: test questions + their gold abstracts +
    random distractors, so the demo is a (small) real retrieval problem."""
    rng = random.Random(seed)
    test_qs = [q for q in questions if q.split == "test"]
    chosen = rng.sample(test_qs, min(n_questions, len(test_qs)))
    gold = {q.gold_doc_id for q in chosen}
    others = [d for d in docs if d.doc_id not in gold]
    extra = rng.sample(others, max(0, min(n_docs - len(gold), len(others))))
    demo_docs = [d for d in docs if d.doc_id in gold] + extra
    rng.shuffle(demo_docs)
    return demo_docs, chosen
