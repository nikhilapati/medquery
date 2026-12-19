"""Secondary evaluation: do better retrieved abstracts give better answers?

    python scripts/answer_eval.py --run_dir outputs/test --generator medgemma --n 30

Picks ``n`` test questions (every question where BM25 and BGE-M3 disagree on
whether the gold abstract is in the top 5, topped up with a random sample),
generates an answer from each retriever's top-5 abstracts with the same
generator, and reports:

* label accuracy   - answer's yes/no/maybe conclusion vs the PubMedQA label
* gold in context  - was the gold abstract among the 5 given to the model
* gold cited       - did the answer cite the gold abstract

It also writes ``answer_review.csv`` with empty columns for manual scoring
(relevance, supported by evidence, missing key point, unsupported claim).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from medquery.data import load_corpus, load_questions  # noqa: E402
from medquery.generator import make_generator  # noqa: E402
from medquery.metrics import label_report  # noqa: E402


def load_top(run_dir: Path, name: str) -> dict[str, list[str]]:
    with open(run_dir / f"retrieval_{name}.jsonl") as f:
        return {r["qid"]: [x["doc_id"] for x in r["top_k"]] for r in map(json.loads, f)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", default="outputs/test")
    ap.add_argument("--data_dir", default="data/processed")
    ap.add_argument("--generator", default="medgemma")
    ap.add_argument("--generator_model", default=None)
    ap.add_argument("--retrievers", nargs="+", default=["bm25", "bge-m3"])
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    run = ROOT / a.run_dir
    docs = {d.doc_id: d for d in load_corpus(ROOT / a.data_dir)}
    qs = {q.qid: q for q in load_questions(ROOT / a.data_dir, "test")}
    tops = {r: load_top(run, r) for r in a.retrievers}

    gold_in = {r: {q: qs[q].gold_doc_id in t[q][:a.k] for q in qs} for r, t in tops.items()}
    r0, r1 = a.retrievers[:2]
    disagree = sorted(q for q in qs if gold_in[r0][q] != gold_in[r1][q])
    rng = random.Random(a.seed)
    rest = sorted(set(qs) - set(disagree))
    rng.shuffle(rest)
    sample = (disagree + rest)[: a.n]
    print(f"{len(disagree)} disagreement questions; sample size {len(sample)}")

    gen = make_generator(a.generator, a.generator_model)
    out = run / f"answers_eval_{gen.name}"
    out.mkdir(parents=True, exist_ok=True)
    # Resume: answers already generated (by this generator/model) are reused.
    model_tag = (a.generator_model or "default").replace("/", "_")
    partial = out / f"partial_{model_tag}.jsonl"
    done = {}
    if partial.exists():
        with open(partial) as f:
            for row in map(json.loads, f):
                done[(row["retriever"], row["qid"])] = row
        print(f"resuming: {len(done)} answers already saved")
    rows, summary = [], {}
    for r in a.retrievers:
        preds, golds, cited = [], [], []
        for i, qid in enumerate(sample, 1):
            q = qs[qid]
            if (r, qid) in done:
                row = done[(r, qid)]
            else:
                ctx = [docs[d] for d in tops[r][qid][:a.k]]
                t = time.time()
                ans = gen.generate(q.question, ctx)
                print(f"[{r} {i}/{len(sample)}] {time.time() - t:.0f}s label={ans.label} "
                      f"gold={q.label}", flush=True)
                row = {"retriever": r, "qid": qid, "question": q.question,
                       "gold_in_context": gold_in[r][qid],
                       "gold_cited": q.gold_doc_id in ans.cited_doc_ids,
                       "pred_label": ans.label, "gold_label": q.label,
                       "answer": ans.text, "reference_conclusion": q.long_answer,
                       "relevance_1to3": "", "supported_by_evidence_y_n": "",
                       "missing_key_point_y_n": "", "unsupported_claim_y_n": ""}
                with open(partial, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            preds.append(row["pred_label"])
            golds.append(q.label)
            cited.append(row["gold_cited"])
            rows.append(row)
        rep = label_report(preds, golds)
        rep["gold_in_context"] = sum(gold_in[r][q] for q in sample) / len(sample)
        rep["gold_cited"] = sum(cited) / len(sample)
        summary[r] = rep
        print(r, rep)

    (out / "summary.json").write_text(json.dumps(
        {"generator": a.generator, "model": a.generator_model, "sample": sample,
         "n_disagreement": len(disagree), "results": summary}, indent=2))
    with open(out / "answers.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(out / "answer_review.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("saved", out)


if __name__ == "__main__":
    main()