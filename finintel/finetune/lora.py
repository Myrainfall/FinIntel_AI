"""LoRA supervised fine-tuning + three-way comparison (Module C).

Base model : Qwen/Qwen2.5-0.5B-Instruct (Apache-2.0), CPU-only training (no GPU available).
Method     : LoRA (PEFT) on attention + MLP projections; loss on answer tokens only.
Comparison : (1) base model + minimal prompt
             (2) base model + engineered prompt (schema, allowed values, rules, 2 few-shot examples)
             (3) LoRA fine-tuned model + the SAME minimal prompt as (1)

Run:
    python -m finintel.finetune.dataset            # build data
    python -m finintel.finetune.lora train         # ~20-40 min on 4 CPU cores
    python -m finintel.finetune.lora evaluate      # writes artifacts/finetune/results.json
"""
from __future__ import annotations

import json
import random
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "finetune"
OUT = ROOT / "artifacts" / "finetune"
BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
ADAPTER_DIR = OUT / "lora_adapter"
SEED = 13

from finintel.finetune.dataset import CATEGORIES, SYSTEM_PROMPT_MINIMAL  # noqa: E402
from finintel.llm.revisions import REV  # noqa: E402

ENGINEERED_PROMPT = f"""You are a credit research analyst. Read the text and extract the ONE credit-relevant risk statement.
Return ONLY a JSON object with exactly these keys:
- "issuer": the company name exactly as written
- "risk_category": one of {CATEGORIES}
- "risk_severity": "high" if the text says sharply/materially/severely/significantly; "medium" if moderately/noticeably/meaningfully; "low" if slightly/marginally/modestly or if the metric was unchanged
- "financial_driver": the metric that moved, in 1-3 words (e.g. "interest coverage", "revenue")
- "direction": "deteriorating", "improving" or "stable" (from the issuer's credit point of view)
- "evidence": the single sentence from the text that supports the answer, copied exactly
Ignore sentences that are not about financial risk."""


def load(split: str) -> list[dict]:
    return [json.loads(l) for l in open(DATA / f"{split}.jsonl")]


def build_messages(text: str, mode: str, shots: list[dict] | None = None) -> list[dict]:
    if mode == "engineered":
        msgs = [{"role": "system", "content": ENGINEERED_PROMPT}]
        for s in shots or []:
            msgs += [{"role": "user", "content": s["text"]}, {"role": "assistant", "content": json.dumps(s["label"])}]
        msgs.append({"role": "user", "content": text})
        return msgs
    return [{"role": "system", "content": SYSTEM_PROMPT_MINIMAL}, {"role": "user", "content": text}]


def parse_json(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def _norm(s) -> str:
    return re.sub(r"[^a-z0-9%$.]+", " ", str(s).lower()).strip()


def token_f1(a: str, b: str) -> float:
    ta, tb = _norm(a).split(), _norm(b).split()
    if not ta or not tb:
        return 0.0
    common = sum(min(ta.count(t), tb.count(t)) for t in set(ta))
    if common == 0:
        return 0.0
    p, r = common / len(ta), common / len(tb)
    return 2 * p * r / (p + r)


FIELDS = ["issuer", "risk_category", "risk_severity", "financial_driver", "direction", "evidence"]


def score(preds: list[dict | None], golds: list[dict]) -> dict:
    n = len(golds)
    res = {"n": n, "json_valid_rate": sum(p is not None for p in preds) / n}
    for f in FIELDS:
        res[f"{f}_accuracy"] = sum(1 for p, g in zip(preds, golds) if p and _norm(p.get(f, "")) == _norm(g[f])) / n
    res["evidence_token_f1"] = sum(token_f1(p.get("evidence", ""), g["evidence"]) if p else 0 for p, g in zip(preds, golds)) / n
    res["all_fields_exact"] = sum(1 for p, g in zip(preds, golds) if p and all(_norm(p.get(f, "")) == _norm(g[f]) for f in FIELDS)) / n
    # Field-level macro average used as the single headline number.
    res["macro_field_accuracy"] = sum(res[f"{f}_accuracy"] for f in FIELDS) / len(FIELDS)
    return res


def _torch_setup():
    import torch
    torch.manual_seed(SEED)
    random.seed(SEED)
    torch.set_num_threads(4)
    return torch


def train(epochs: int = 2, lr: float = 2e-4, rank: int = 16, grad_accum: int = 4) -> dict:
    torch = _torch_setup()
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(BASE_MODEL, revision=REV[BASE_MODEL])
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, revision=REV[BASE_MODEL], torch_dtype=torch.float32)
    cfg = LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.05, task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    def encode(ex):
        prompt = tok.apply_chat_template(build_messages(ex["text"], "minimal"), tokenize=False, add_generation_prompt=True)
        answer = json.dumps(ex["label"]) + tok.eos_token
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        a_ids = tok(answer, add_special_tokens=False)["input_ids"]
        return torch.tensor(p_ids + a_ids), torch.tensor([-100] * len(p_ids) + a_ids)  # loss on answer only

    train_rows, val_rows = load("train"), load("validation")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    steps_total = epochs * len(train_rows) // grad_accum
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1 - s / max(steps_total, 1)))
    log, t0, step = [], time.time(), 0

    def val_loss():
        model.eval(); tot = 0.0
        with torch.no_grad():
            for ex in val_rows:
                ids, labels = encode(ex)
                tot += model(input_ids=ids[None], labels=labels[None]).loss.item()
        model.train()
        return tot / len(val_rows)

    log.append({"step": 0, "val_loss": val_loss()})
    model.train()
    for ep in range(epochs):
        random.shuffle(train_rows)
        running = 0.0
        for i, ex in enumerate(train_rows, 1):
            ids, labels = encode(ex)
            loss = model(input_ids=ids[None], labels=labels[None]).loss / grad_accum
            loss.backward(); running += loss.item()
            if i % grad_accum == 0:
                opt.step(); sched.step(); opt.zero_grad(); step += 1
                if step % 25 == 0:
                    print(f"epoch {ep} step {step}/{steps_total} train_loss {running / 25:.4f} {time.time() - t0:.0f}s", flush=True)
                    log.append({"step": step, "train_loss": running / 25}); running = 0.0
        log.append({"step": step, "epoch": ep + 1, "val_loss": val_loss()})
        print(log[-1], flush=True)
        OUT.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(ADAPTER_DIR)  # checkpoint every epoch (a container restart killed an earlier run)
    OUT.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ADAPTER_DIR)
    meta = {"base_model": BASE_MODEL, "lora_rank": rank, "lora_alpha": 2 * rank, "lr": lr, "epochs": epochs,
            "grad_accum": grad_accum, "trainable_params": trainable, "total_params": total,
            "trainable_pct": 100 * trainable / total, "train_examples": len(train_rows),
            "train_seconds": round(time.time() - t0, 1), "log": log, "device": "cpu", "seed": SEED}
    (OUT / "train_meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def generate_all(rows: list[dict], mode: str, adapter: bool) -> tuple[list[dict | None], list[str], float]:
    torch = _torch_setup()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, revision=REV[BASE_MODEL])
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, revision=REV[BASE_MODEL], torch_dtype=torch.float32)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, ADAPTER_DIR)
    model.eval()
    shots = load("train")[:2] if mode == "engineered" else None
    preds, raws, t0 = [], [], time.time()
    for ex in rows:
        prompt = tok.apply_chat_template(build_messages(ex["text"], mode, shots), tokenize=False, add_generation_prompt=True)
        ids = tok(prompt, return_tensors="pt")
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=160, do_sample=False)
        text = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        raws.append(text); preds.append(parse_json(text))
    return preds, raws, (time.time() - t0) / len(rows)


def evaluate(limit: int | None = None) -> dict:
    rows = load("test")[:limit] if limit else load("test")
    golds = [r["label"] for r in rows]
    results = {}
    for name, mode, adapter in [("1_base_minimal_prompt", "minimal", False),
                                ("2_base_engineered_prompt", "engineered", False),
                                ("3_lora_finetuned_minimal_prompt", "minimal", True)]:
        preds, raws, sec = generate_all(rows, mode, adapter)
        results[name] = {**score(preds, golds), "seconds_per_example": round(sec, 2),
                         "sample_outputs": [{"text": r["text"], "gold": g, "raw_output": o} for r, g, o in list(zip(rows, golds, raws))[:3]]}
        print(name, {k: round(v, 3) for k, v in results[name].items() if isinstance(v, float)}, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "train"
    if cmd == "train":
        print(json.dumps({k: v for k, v in train().items() if k != "log"}, indent=2))
    else:
        evaluate()
