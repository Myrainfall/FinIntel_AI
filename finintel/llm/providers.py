"""LLM provider abstraction (Modules A / E / H).

  extractive : deterministic, zero-cost, grounded-by-construction answer composer (default).
  local_hf   : Qwen2.5-0.5B-Instruct on CPU (real LLM, slow, free).
Prompts are versioned YAML files in prompts/; the prompt hash is logged with every call.
"""
from __future__ import annotations

import time
from functools import lru_cache
from pathlib import Path

import yaml

from finintel.mlops.versioning import text_sha256
from finintel.llm.revisions import QWEN, REV

ROOT = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=16)
def load_prompt(name: str) -> dict:
    raw = (ROOT / "prompts" / f"{name}.yaml").read_text()
    p = yaml.safe_load(raw)
    p["sha256"] = text_sha256(raw)[:16]
    return p


def estimate_tokens(text: str) -> int:
    return max(1, int(len(text) / 4))  # ~4 chars/token heuristic for English (documented approximation)


class LLMResult(dict):
    pass


class LocalHFProvider:
    name = "local_hf:Qwen/Qwen2.5-0.5B-Instruct"

    @staticmethod
    @lru_cache(maxsize=1)
    def _load():
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(QWEN, revision=REV[QWEN])
        model = AutoModelForCausalLM.from_pretrained(QWEN, revision=REV[QWEN], dtype=torch.float32).eval()
        return tok, model

    def chat(self, messages: list[dict], max_tokens: int = 256) -> LLMResult:
        import torch
        tok, model = self._load()
        t0 = time.time()
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = tok(prompt, return_tensors="pt")
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=max_tokens, do_sample=False)
        new = out[0][ids["input_ids"].shape[1]:]
        return LLMResult(text=tok.decode(new, skip_special_tokens=True), prompt_tokens=int(ids["input_ids"].shape[1]),
                         completion_tokens=int(len(new)), latency_s=time.time() - t0, cost_usd=0.0, provider=self.name)


def get_provider(name: str):
    if name == "local_hf":
        return LocalHFProvider()
    return None  # extractive mode has no LLM
