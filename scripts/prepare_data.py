"""Download PubMedQA and build the processed corpus + demo sample.

    python scripts/prepare_data.py                    # full data -> data/processed
    python scripts/prepare_data.py --n_distractors 0  # labeled abstracts only

Raw files go to data/raw/. PQA-L comes from the PubMedQA GitHub repo;
PQA-U (distractor abstracts) from the Hugging Face dataset qiaojin/PubMedQA.
If you already have ori_pqau.json from the official Google-Drive release,
put it in data/raw/ and it is used instead.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from medquery.data import build_dataset, parse_pubmedqa_json, sample_demo, write_jsonl  # noqa: E402

PQAL_URL = "https://raw.githubusercontent.com/pubmedqa/pubmedqa/master/data/ori_pqal.json"
PQAU_HF = "https://huggingface.co/datasets/qiaojin/PubMedQA/resolve/main/pqa_unlabeled/train-00000-of-00001.parquet"


def download(url: str, dest: Path) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {url}")
        urllib.request.urlretrieve(url, dest)
    return dest


def load_pqau(raw: Path) -> dict | None:
    js = raw / "ori_pqau.json"
    if js.exists():
        return parse_pubmedqa_json(js)
    try:
        import pandas as pd
        pq = download(PQAU_HF, raw / "pqa_unlabeled.parquet")
        df = pd.read_parquet(pq)
        return {str(r.pubid): {"CONTEXTS": list(r.context["contexts"])} for r in df.itertuples()}
    except Exception as e:  # network blocked, pyarrow missing, ...
        print(f"WARNING: could not load PQA-U distractors ({e}); corpus will contain "
              "only the 1,000 labeled abstracts.")
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", default="data/raw")
    ap.add_argument("--out_dir", default="data/processed")
    ap.add_argument("--demo_dir", default="demo_data")
    ap.add_argument("--n_distractors", type=int, default=9000)
    ap.add_argument("--n_dev", type=int, default=200)
    ap.add_argument("--demo_questions", type=int, default=25)
    ap.add_argument("--demo_docs", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    raw, out, demo = (ROOT / a.raw_dir, ROOT / a.out_dir, ROOT / a.demo_dir)
    pqal = parse_pubmedqa_json(download(PQAL_URL, raw / "ori_pqal.json"))
    pqau = load_pqau(raw) if a.n_distractors > 0 else None

    docs, qs = build_dataset(pqal, pqau, a.n_distractors, a.n_dev, a.seed)
    write_jsonl(docs, out / "corpus.jsonl")
    write_jsonl(qs, out / "questions.jsonl")
    stats = {"n_docs": len(docs), "n_questions": len(qs),
             "n_dev": sum(q.split == "dev" for q in qs),
             "n_test": sum(q.split == "test" for q in qs),
             "n_distractors": len(docs) - len(qs), "seed": a.seed}
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print("Processed:", stats)

    d_docs, d_qs = sample_demo(docs, qs, a.demo_questions, a.demo_docs, a.seed)
    write_jsonl(d_docs, demo / "corpus.jsonl")
    write_jsonl(d_qs, demo / "questions.jsonl")
    print(f"Demo sample: {len(d_qs)} questions, {len(d_docs)} abstracts -> {demo}")


if __name__ == "__main__":
    main()
