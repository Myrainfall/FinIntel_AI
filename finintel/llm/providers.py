"""LLM provider abstraction (Modules A / E / H).

  extractive : deterministic, zero-cost, grounded-by-construction answer composer (default).
  local_hf   : Qwen2.5-0.5B-Instruct on CPU (real LLM, slow, free).
  azure      : Azure OpenAI v1 API  POST {endpoint}/openai/v1/chat/completions
               (configured integration; requires AZURE_OPENAI_ENDPOINT + key or Entra ID token).
Prompts are versioned YAML files in prompts/; the prompt hash is logged with every call.
"""
from __future__ import annotations

import os
import time
from functools import lru_cache
from pathlib import Path

import yaml

from finintel.mlops.versioning import text_sha256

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
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
        model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", dtype=torch.float32).eval()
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


class AzureOpenAIProvider:
    """Azure OpenAI v1 chat completions. Not exercised live in this repository (no subscription
    was authorised); request construction is unit-tested with a mocked transport."""

    # Illustrative list prices per 1M tokens for cost tracking; MUST be updated from the Azure
    # pricing page for the deployed model before any cost report is relied upon.
    PRICE_PER_M = {"input": float(os.environ.get("AOAI_PRICE_IN", "0.15")), "output": float(os.environ.get("AOAI_PRICE_OUT", "0.60"))}

    def __init__(self, endpoint: str | None = None, deployment: str | None = None, api_key: str | None = None,
                 token_provider=None, transport=None):
        self.endpoint = (endpoint or os.environ.get("AZURE_OPENAI_ENDPOINT", "")).rstrip("/")
        self.deployment = deployment or os.environ.get("AZURE_OPENAI_DEPLOYMENT", "gpt-4o-mini")
        self.api_key = api_key or os.environ.get("AZURE_OPENAI_API_KEY")
        self.token_provider = token_provider  # e.g. azure.identity get_bearer_token_provider(...)
        self.transport = transport
        self.name = f"azure_openai:{self.deployment}"

    @property
    def configured(self) -> bool:
        return bool(self.endpoint and (self.api_key or self.token_provider))

    def _headers(self) -> dict:
        if self.token_provider:
            return {"Authorization": f"Bearer {self.token_provider()}"}  # Entra ID (preferred)
        return {"api-key": self.api_key}

    def chat(self, messages: list[dict], max_tokens: int = 512) -> LLMResult:
        import httpx
        if not self.configured:
            raise RuntimeError("Azure OpenAI not configured (set AZURE_OPENAI_ENDPOINT and credentials)")
        t0 = time.time()
        with httpx.Client(transport=self.transport, timeout=60) as c:
            r = c.post(f"{self.endpoint}/openai/v1/chat/completions", headers=self._headers(),
                       json={"model": self.deployment, "messages": messages, "max_tokens": max_tokens, "temperature": 0})
        r.raise_for_status()
        body = r.json()
        u = body.get("usage", {})
        pin, pout = u.get("prompt_tokens", 0), u.get("completion_tokens", 0)
        cost = pin / 1e6 * self.PRICE_PER_M["input"] + pout / 1e6 * self.PRICE_PER_M["output"]
        return LLMResult(text=body["choices"][0]["message"]["content"], prompt_tokens=pin, completion_tokens=pout,
                         latency_s=time.time() - t0, cost_usd=cost, provider=self.name)


def get_provider(name: str):
    if name == "local_hf":
        return LocalHFProvider()
    if name == "azure":
        return AzureOpenAIProvider()
    return None  # extractive mode has no LLM
