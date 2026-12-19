"""MedQuery command-line entry point.

Examples
--------
Demo (small sample shipped with the repo):
    python main.py --data_dir demo_data

Keyword retrieval only (no model download):
    python main.py --data_dir demo_data --retrievers bm25

Full evaluation on the 800 test questions:
    python main.py --data_dir data/processed --split test --generator none
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from medquery.data import load_corpus, load_questions
from medquery.generator import make_generator
from medquery.pipeline import run_pipeline

ROOT = Path(__file__).resolve().parent


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MedQuery: biomedical QA with BM25 vs BGE-M3 retrieval")
    p.add_argument("--data_dir", default="demo_data",
                   help="folder with corpus.jsonl and questions.jsonl (relative to the repo)")
    p.add_argument("--split", default="all", choices=["all", "dev", "test"],
                   help="which questions to evaluate")
    p.add_argument("--retrievers", nargs="+", default=["bm25", "bge-m3", "hybrid"],
                   choices=["bm25", "bge-m3", "hybrid"])
    p.add_argument("--generator", default="extractive",
                   choices=["none", "extractive", "medgemma", "gemini", "hf-local"],
                   help="answer generator (extractive needs no model)")
    p.add_argument("--generator_model", default=None, help="override generator model name")
    p.add_argument("--dense_model", default=None, help="override embedding model (default BAAI/bge-m3)")
    p.add_argument("--top_k", type=int, default=5, help="abstracts passed to the generator")
    p.add_argument("--n_generate", type=int, default=None,
                   help="only generate answers for the first N questions")
    p.add_argument("--rrf_k", type=int, default=None, help="RRF constant for the hybrid (default 60)")
    p.add_argument("--batch_size", type=int, default=16, help="embedding batch size")
    p.add_argument("--output_dir", default="outputs/run", help="where results are written")
    p.add_argument("--show", type=int, default=3, help="print this many example answers")
    return p.parse_args(argv)


def _resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (Path.cwd() / p if (Path.cwd() / p).exists() else ROOT / p)


def main(argv=None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")
    data_dir = _resolve(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir = out_dir if out_dir.is_absolute() else ROOT / out_dir

    docs = load_corpus(data_dir)
    questions = load_questions(data_dir, args.split)
    print(f"Loaded {len(docs)} abstracts and {len(questions)} questions from {data_dir}")

    generator = make_generator(args.generator, args.generator_model)
    summary = run_pipeline(docs, questions, args.retrievers, out_dir, generator=generator,
                           top_k=args.top_k, n_generate=args.n_generate,
                           dense_model=args.dense_model, batch_size=args.batch_size,
                           rrf_k=args.rrf_k)

    print("\n=== Retrieval results ===")
    print(f"{'retriever':<10}{'Recall@1':>10}{'Recall@5':>10}{'Recall@10':>11}{'MRR':>8}")
    for name, m in summary.items():
        print(f"{name:<10}{m['recall@1']:>10.3f}{m['recall@5']:>10.3f}"
              f"{m['recall@10']:>11.3f}{m['mrr']:>8.3f}")
        if "answers" in m:
            a = m["answers"]
            print(f"{'':<10}answer label accuracy {a['accuracy']:.3f}, macro-F1 {a['macro_f1']:.3f} (n={a['n']})")

    if generator is not None and args.show:
        import json
        first = args.retrievers[0]
        path = out_dir / f"answers_{first}_{generator.name}.jsonl"
        print(f"\n=== Example answers ({first} + {generator.name}) ===")
        with open(path) as f:
            for line in list(f)[: args.show]:
                r = json.loads(line)
                print(f"\nQ: {r['question']}\nA: {r['answer']}\n"
                      f"   predicted label: {r['pred_label']} | PubMedQA label: {r['gold_label']}"
                      f" | gold abstract retrieved: {r['gold_in_top_k']}")
    print(f"\nAll outputs written to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
