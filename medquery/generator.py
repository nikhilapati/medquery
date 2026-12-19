"""Answer generation from retrieved abstracts.

Three interchangeable generators share one interface ``generate(question, docs)``:

* ``MedGemmaGenerator``  - google/medgemma-4b-it via Hugging Face transformers
                           (needs a GPU and an accepted model licence + HF token).
* ``GeminiGenerator``    - Google Gemini API (free tier); needs GEMINI_API_KEY.
* ``ExtractiveGenerator``- no model: returns the retrieved sentences that best
                           match the question. Lets the pipeline run anywhere.

LLM generators are asked to end with ``Final answer: yes|no|maybe`` so their
conclusion can be compared to the PubMedQA label.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass

from medquery.data import Document
from medquery.retrievers.bm25 import tokenize

SYSTEM_PROMPT = (
    "You are a biomedical research assistant. Answer the question using ONLY the "
    "numbered PubMed abstracts provided. Be brief (2-4 sentences) and cite the "
    "abstracts you used like [1] or [2]. If the evidence is insufficient or "
    "mixed, say so. Then, on the last line, write exactly 'Final answer: yes', "
    "'Final answer: no' or 'Final answer: maybe'. This is for education and "
    "research only, not medical advice."
)

_LABEL = re.compile(r"final answer\s*[:\-]?\s*\**\s*(yes|no|maybe)", re.I)


def build_prompt(question: str, docs: list[Document], max_chars: int = 1800) -> str:
    blocks = [f"[{i}] {d.text[:max_chars]}" for i, d in enumerate(docs, 1)]
    return ("Abstracts:\n" + "\n\n".join(blocks) +
            f"\n\nQuestion: {question}\nAnswer:")


def parse_label(text: str) -> str:
    m = _LABEL.search(text or "")
    if m:
        return m.group(1).lower()
    # fall back to the last yes/no/maybe word in the response
    words = re.findall(r"\b(yes|no|maybe)\b", (text or "").lower())
    return words[-1] if words else "unparsed"


@dataclass
class Answer:
    text: str
    label: str           # yes / no / maybe / unparsed / n/a
    cited_doc_ids: list[str]


class Generator(ABC):
    name = "base"

    @abstractmethod
    def generate(self, question: str, docs: list[Document]) -> Answer:
        ...


class ExtractiveGenerator(Generator):
    """Model-free fallback: picks the ``n_sentences`` retrieved sentences with the
    highest word overlap with the question. It produces no yes/no/maybe label."""

    name = "extractive"

    def __init__(self, n_sentences: int = 2) -> None:
        self.n_sentences = n_sentences

    def generate(self, question: str, docs: list[Document]) -> Answer:
        q = set(tokenize(question))
        cands = []
        for i, d in enumerate(docs, 1):
            for s in re.split(r"(?<=[.!?])\s+", d.text):
                toks = set(tokenize(s))
                if len(toks) < 4:
                    continue
                overlap = len(q & toks) / (len(q) or 1)
                cands.append((overlap, -i, s, i, d.doc_id))
        cands.sort(reverse=True)
        top = cands[: self.n_sentences]
        text = " ".join(f"{s} [{i}]" for _, _, s, i, _ in top) or "No evidence retrieved."
        return Answer(text=text, label="n/a",
                      cited_doc_ids=list(dict.fromkeys(doc for *_, doc in top)))


def _cited(text: str, docs: list[Document]) -> list[str]:
    nums = {int(n) for n in re.findall(r"\[(\d+)\]", text)}
    return [docs[n - 1].doc_id for n in sorted(nums) if 1 <= n <= len(docs)]


class MedGemmaGenerator(Generator):
    name = "medgemma"

    def __init__(self, model_name: str = "google/medgemma-4b-it",
                 max_new_tokens: int = 256) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch = torch
        dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() \
            else (torch.float16 if torch.cuda.is_available() else torch.float32)
        self.dtype = dtype
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_name, torch_dtype=dtype, device_map="auto")
        self.max_new_tokens = max_new_tokens

    def generate(self, question: str, docs: list[Document]) -> Answer:
        messages = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": [{"type": "text", "text": build_prompt(question, docs)}]},
        ]
        inputs = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt").to(self.model.device)
        n_in = inputs["input_ids"].shape[-1]
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                      do_sample=False)  # greedy = reproducible
        text = self.processor.decode(out[0][n_in:], skip_special_tokens=True).strip()
        return Answer(text=text, label=parse_label(text), cited_doc_ids=_cited(text, docs))


class GeminiGenerator(Generator):
    name = "gemini"
    URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    RETRY_CODES = {429, 500, 502, 503, 504}

    def __init__(self, model_name: str = "gemini-flash-latest",
                 api_key: str | None = None, max_retries: int = 6) -> None:
        self.model_name = model_name
        self.max_retries = max_retries
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not self.api_key:
            raise RuntimeError("Set the GEMINI_API_KEY environment variable to use --generator gemini")
        # Newer Gemini models "think" before answering. Keep thinking short so it
        # does not use up the output budget; dropped if the model rejects it.
        self.use_thinking_config = True

    def _body(self, question: str, docs: list[Document]) -> dict:
        cfg: dict = {"maxOutputTokens": 4096}
        if self.use_thinking_config:
            cfg["thinkingConfig"] = {"thinkingLevel": "low"}
        return {
            "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": build_prompt(question, docs)}]}],
            "generationConfig": cfg,
        }

    def _post(self, body: dict) -> dict:
        req = urllib.request.Request(
            self.URL.format(model=self.model_name),
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "x-goog-api-key": self.api_key})
        with urllib.request.urlopen(req, timeout=180) as resp:
            return json.load(resp)

    def generate(self, question: str, docs: list[Document]) -> Answer:
        import time
        import urllib.error

        delay = 10.0
        for attempt in range(self.max_retries + 1):
            try:
                data = self._post(self._body(question, docs))
                break
            except urllib.error.HTTPError as e:
                if e.code == 400 and self.use_thinking_config:
                    self.use_thinking_config = False   # model does not support it
                    continue
                if e.code in self.RETRY_CODES and attempt < self.max_retries:
                    print(f"   Gemini HTTP {e.code}, retrying in {delay:.0f}s ...", flush=True)
                    time.sleep(delay)
                    delay = min(delay * 2, 120)
                    continue
                raise
            except (urllib.error.URLError, TimeoutError) as e:
                if attempt < self.max_retries:
                    print(f"   network error ({e}), retrying in {delay:.0f}s ...", flush=True)
                    time.sleep(delay)
                    delay = min(delay * 2, 120)
                    continue
                raise
        parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
        return Answer(text=text, label=parse_label(text), cited_doc_ids=_cited(text, docs))


class HFLocalGenerator(Generator):
    """Any small instruction-tuned causal LM from Hugging Face (e.g.
    Qwen/Qwen2.5-1.5B-Instruct). Useful when MedGemma is unavailable."""

    name = "hf-local"

    def __init__(self, model_name: str, max_new_tokens: int = 200) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None)
        self.max_new_tokens = max_new_tokens

    def generate(self, question: str, docs: list[Document]) -> Answer:
        msgs = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_prompt(question, docs, max_chars=1200)}]
        ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True,
                                           return_tensors="pt").to(self.model.device)
        with self.torch.inference_mode():
            out = self.model.generate(ids, max_new_tokens=self.max_new_tokens, do_sample=False)
        text = self.tok.decode(out[0][ids.shape[-1]:], skip_special_tokens=True).strip()
        return Answer(text=text, label=parse_label(text), cited_doc_ids=_cited(text, docs))


def make_generator(kind: str, model_name: str | None = None) -> Generator | None:
    kind = (kind or "none").lower()
    if kind == "none":
        return None
    if kind == "extractive":
        return ExtractiveGenerator()
    if kind == "medgemma":
        return MedGemmaGenerator(model_name or "google/medgemma-4b-it")
    if kind == "gemini":
        return GeminiGenerator(model_name or "gemini-flash-latest")
    if kind == "hf-local":
        return HFLocalGenerator(model_name or "Qwen/Qwen2.5-1.5B-Instruct")
    raise ValueError(f"unknown generator: {kind}")