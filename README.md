# MedQuery: Biomedical Question Answering with Information Retrieval

HI 744, Fall 2026 final project. Nikhila Reddy Pati and Nirmala Arimala Paramasivam.

## Task

A user asks a biomedical research question, for example *"Do mitochondria play a role in remodelling lace plant leaves during programmed cell death?"*. MedQuery then:

1. **Retrieves** the 5 most relevant PubMed abstracts from a corpus of 10,000, using one of three methods:
   * **BM25**: keyword matching (`rank_bm25`)
   * **BGE-M3**: semantic matching with dense embeddings and cosine similarity (`BAAI/bge-m3`)
   * **Hybrid**: Reciprocal Rank Fusion (RRF) of the BM25 and BGE-M3 rankings
2. **Generates** a short answer that cites the retrieved abstracts and ends with a *yes / no / maybe* conclusion. The generator can be MedGemma-4B, the Gemini API, any small Hugging Face chat model, or a model-free extractive fallback.

The main question is which retriever finds the correct ("gold") abstract more often, and whether better retrieval leads to better answers. We measure retrieval with **Recall@k** and **MRR**, and answers with **yes/no/maybe accuracy** against the PubMedQA labels.

MedQuery is for education and research. It is not for diagnosis or clinical decisions.

## Repository layout

```
main.py                    command-line entry point (run this)
medquery/
  data.py                  loading, cleaning, corpus building, demo sampling
  retrievers/
    base.py                Retriever interface + top-k search
    bm25.py                BM25 keyword retriever
    dense.py               BGE-M3 semantic retriever (cached embeddings)
    hybrid.py              Reciprocal Rank Fusion
  generator.py             MedGemma / Gemini / HF-local / extractive answer generators
  metrics.py               Recall@k, MRR, label accuracy, macro-F1
  pipeline.py              retrieve -> evaluate -> generate -> save
scripts/
  prepare_data.py          download PubMedQA, build data/processed and demo_data
  encode_corpus.py         resumable BGE-M3 encoding of the full corpus (CPU-friendly)
  tune.py                  choose BM25 / RRF parameters on the dev split
  analyze.py               figures + error analysis
  answer_eval.py           answer-level comparison (BM25 vs BGE-M3 evidence)
demo_data/                 small sample: 25 test questions, 300 abstracts
MedQuery_Colab.ipynb       runs the full experiment on a free Colab GPU
```

## Setup

Python 3.10 or newer.

```bash
pip install -r requirements.txt
```

## Run the demo (sampled dataset)

From the repository folder:

```bash
python main.py --data_dir demo_data
```

This runs all three retrievers on the 25 demo questions and writes extractive answers. The first run downloads BGE-M3 (about 2.3 GB) and embeds the 300 demo abstracts: a few minutes on a CPU, seconds on a GPU. Later runs reuse the cached embeddings.

For a quick check with no model download (BM25 only, about 1 second):

```bash
python main.py --data_dir demo_data --retrievers bm25
```

### Expected output

The console shows a results table and a few example answers:

```
Loaded 300 abstracts and 25 questions from .../demo_data
=== Retrieval results ===
retriever   Recall@1  Recall@5  Recall@10     MRR
bm25           0.880     0.960      0.960   0.920
bge-m3         1.000     1.000      1.000   1.000
hybrid         0.960     0.960      0.960   0.963

=== Example answers (bm25 + extractive) ===
Q: Do cytokine concentrations in pancreatic juice predict the presence of pancreatic diseases?
A: We aimed to evaluate the cytokine concentrations in pancreatic juice ... [1]
   predicted label: n/a | PubMedQA label: yes | gold abstract retrieved: True
```

These files are written to `outputs/run/`:

| File | Content |
|---|---|
| `retrieval_<method>.jsonl` | for each question: top-5 abstract IDs with scores, and the rank of the gold abstract |
| `answers_<method>_<generator>.jsonl` | for each question: generated answer, predicted label, PubMedQA label, cited abstracts |
| `metrics.csv`, `metrics.json` | Recall@1/5/10 and MRR for each retriever (plus label accuracy for LLM generators) |

The extractive generator gives no yes/no/maybe label (`n/a`). To get labelled answers from an LLM:

```bash
# MedGemma (GPU; accept the licence at huggingface.co/google/medgemma-4b-it and run `huggingface-cli login`)
python main.py --data_dir demo_data --generator medgemma
# Gemini API (free key from Google AI Studio)
export GEMINI_API_KEY=...        # Windows: set GEMINI_API_KEY=...
python main.py --data_dir demo_data --generator gemini
# any small open chat model, runs on CPU
python main.py --data_dir demo_data --generator hf-local --generator_model Qwen/Qwen2.5-1.5B-Instruct
```

## Reproduce the full experiment

```bash
python scripts/prepare_data.py                     # 1,000 questions + 9,000 distractors -> data/processed
python scripts/encode_corpus.py                    # optional on CPU: resumable BGE-M3 encoding
python scripts/tune.py                             # parameter selection on the 200 dev questions
python main.py --data_dir data/processed --split test --generator none --output_dir outputs/test
python scripts/analyze.py --run_dir outputs/test   # figures + error analysis
python scripts/answer_eval.py --run_dir outputs/test --generator medgemma --n 30
```

All paths are relative to the repository. Random seeds are fixed at 42.

## Data

[PubMedQA](https://pubmedqa.github.io/) (Jin et al., 2019).

* **Questions:** the 1,000 expert-labelled PQA-L questions, split at random (seed 42) into 200 for tuning (dev) and 800 for final evaluation (test).
* **Corpus:** each question's own abstract (its gold document), plus 9,000 abstracts sampled from the unlabelled PQA-U set as distractors, for 10,000 in total. Empty and duplicate abstracts are removed and whitespace is normalized. BM25 lower-cases its tokens.
* **Demo sample:** 25 random test questions, their 25 gold abstracts, and 275 random distractors.
