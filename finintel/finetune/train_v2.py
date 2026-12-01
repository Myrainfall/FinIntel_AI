"""v2 supervised fine-tuning (SFT) with LoRA / QLoRA (PEFT) on CPU.

Base model: Qwen/Qwen2.5-0.5B-Instruct (Apache-2.0, 494M parameters) - the smallest instruction model
that follows a chat template reliably and trains on 4 CPU cores in about an hour.

What this file implements (each is measured and written to artifacts/finetune/v2/):
  * tokenization with the model's chat template; loss masked to the ANSWER tokens only
    (labels = -100 on system/user/prompt tokens); length statistics and truncation report
  * LoRA (fp32 base, frozen) or QLoRA (base quantized to 4-bit NF4 with bitsandbytes, frozen;
    LoRA adapters in fp32)
  * AdamW, linear warm-up then linear decay, gradient clipping, micro-batches with dynamic padding
  * training-loss logging every step, validation loss every `eval_every` optimizer steps
  * checkpoint management: adapter + optimizer + scheduler + RNG state every evaluation, keep the
    best (lowest validation loss) and the most recent `keep_last`; automatic resume after a crash
  * model versioning: model card with base-model revision, data hashes, config, adapter SHA-256

Run:
    python -m finintel.finetune.train_v2 --method lora
    python -m finintel.finetune.train_v2 --method qlora --max-steps 30   # feasibility benchmark
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from finintel.llm.revisions import REV  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "finetune_v2"
OUT = ROOT / "artifacts" / "finetune" / "v2"
BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
VERSION = "2.0.0"


@dataclass
class TrainConfig:
    method: str = "lora"                 # lora | qlora
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: list = field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj",
                                                          "gate_proj", "up_proj", "down_proj"])
    lr: float = 2e-4
    epochs: int = 2
    micro_batch: int = 2
    grad_accum: int = 4                  # effective batch = 8 sequences
    warmup_steps: int = 10
    max_len: int = 640
    max_grad_norm: float = 1.0
    eval_every: int = 20                 # optimizer steps
    val_subset: int = 40
    keep_last: int = 2
    seed: int = 13
    threads: int = 4
    max_steps: int | None = None         # for smoke / feasibility runs
    run_name: str = "lora_r16"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def base_revision() -> str:
    snap = Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen2.5-0.5B-Instruct" / "snapshots"
    return sorted(p.name for p in snap.iterdir())[0] if snap.exists() else "unknown"


def load_rows(split: str) -> list[dict]:
    return [json.loads(l) for l in open(DATA / f"{split}.jsonl")]


def encode(tok, row: dict, max_len: int) -> dict:
    """Prompt = chat template (system + user) with generation prompt; target = canonical JSON + EOS."""
    from finintel.finetune.schema import build_messages, target_json
    prompt = tok.apply_chat_template(build_messages(row["text"], "minimal"), tokenize=False, add_generation_prompt=True)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    a_ids = tok(target_json(row["label"]) + tok.eos_token, add_special_tokens=False)["input_ids"]
    ids = p_ids + a_ids
    labels = [-100] * len(p_ids) + a_ids
    truncated = len(ids) > max_len
    return {"input_ids": ids[:max_len], "labels": labels[:max_len], "prompt_len": len(p_ids),
            "answer_len": len(a_ids), "truncated": truncated}


def token_stats(encoded: list[dict]) -> dict:
    tot = sorted(len(e["input_ids"]) for e in encoded)
    ans = [e["answer_len"] for e in encoded]
    q = lambda p: tot[min(len(tot) - 1, int(p * len(tot)))]  # noqa: E731
    return {"n": len(encoded), "total_tokens": sum(tot), "mean_len": round(sum(tot) / len(tot), 1), "p50": q(0.5),
            "p95": q(0.95), "max": tot[-1], "truncated": sum(e["truncated"] for e in encoded),
            "answer_token_share": round(sum(ans) / sum(tot), 3)}


def collate(batch: list[dict], pad_id: int):
    import torch
    n = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), n), -100, dtype=torch.long)
    att = torch.zeros((len(batch), n), dtype=torch.long)
    for i, b in enumerate(batch):
        L = len(b["input_ids"])
        ids[i, :L] = torch.tensor(b["input_ids"]); lab[i, :L] = torch.tensor(b["labels"]); att[i, :L] = 1
    return ids, att, lab


def answer_loss(model, ids, att, lab):
    """Cross-entropy on answer tokens only, computing the 152k-way vocabulary projection ONLY at answer
    positions (full logits for every prompt token cost ~0.7 GB per micro-batch and caused an OOM)."""
    import torch
    base = model.get_base_model()
    h = base.model(input_ids=ids, attention_mask=att).last_hidden_state[:, :-1]
    tgt = lab[:, 1:]
    m = tgt != -100
    logits = base.lm_head(h[m]).float()
    return torch.nn.functional.cross_entropy(logits, tgt[m]), int(m.sum())


def load_base(method: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, revision=REV[BASE_MODEL])
    if method == "qlora":
        from transformers import BitsAndBytesConfig
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=torch.float32)
        model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, revision=REV[BASE_MODEL], quantization_config=q, device_map="cpu")
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    else:
        model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, revision=REV[BASE_MODEL], dtype=torch.float32)
    return tok, model


def rss_mb() -> float:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    return float("nan")


def train(cfg: TrainConfig) -> dict:
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model

    torch.manual_seed(cfg.seed); random.seed(cfg.seed); torch.set_num_threads(cfg.threads)
    run_dir = OUT / cfg.run_name
    ck_dir = run_dir / "checkpoints"
    ck_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "train_log.jsonl"

    tok, model = load_base(cfg.method)
    train_rows, val_rows = load_rows("train"), load_rows("validation")
    enc_train = [encode(tok, r, cfg.max_len) for r in train_rows]
    enc_val = [encode(tok, r, cfg.max_len) for r in val_rows][: cfg.val_subset]
    tstats = {"train": token_stats(enc_train), "validation_subset": token_stats(enc_val)}

    # Resume from the latest checkpoint if one exists (container restarts killed a v1 run).
    latest = sorted(ck_dir.glob("step-*"), key=lambda p: int(p.name.split("-")[1]))
    if latest:
        model = PeftModel.from_pretrained(model, latest[-1], is_trainable=True)
        # nosec B614: loads only checkpoints this trainer wrote into its own (gitignored) run directory; the state holds
        # numpy/python RNG objects that weights_only=True rejects. Never point this at a downloaded checkpoint.
        state = torch.load(latest[-1] / "trainer_state.pt", weights_only=False)  # nosec B614
    else:
        lcfg = LoraConfig(r=cfg.rank, lora_alpha=cfg.alpha, lora_dropout=cfg.dropout, task_type="CAUSAL_LM",
                          target_modules=cfg.target_modules)
        model = get_peft_model(model, lcfg)
        state = None
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(enc_train) / (cfg.micro_batch * cfg.grad_accum))
    total_steps = cfg.max_steps or steps_per_epoch * cfg.epochs

    def lr_lambda(s):
        if s < cfg.warmup_steps:
            return (s + 1) / cfg.warmup_steps
        return max(0.0, (total_steps - s) / max(total_steps - cfg.warmup_steps, 1))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    step, best, history, epoch_start, elapsed0 = 0, {"val_loss": float("inf"), "step": None}, [], 0, 0.0
    if state:
        opt.load_state_dict(state["optimizer"]); sched.load_state_dict(state["scheduler"])
        step, best, history, epoch_start, elapsed0 = state["step"], state["best"], state["history"], state["epoch"], state["elapsed"]
        random.setstate(state["py_rng"]); torch.set_rng_state(state["torch_rng"])

    def val_loss() -> float:
        model.eval(); tot = n_tok = 0.0
        with torch.no_grad():
            for i in range(0, len(enc_val), cfg.micro_batch):
                ids, att, lab = collate(enc_val[i:i + cfg.micro_batch], tok.pad_token_id)
                loss, k = answer_loss(model, ids, att, lab)
                tot += loss.item() * k; n_tok += k
        model.train()
        return tot / n_tok  # token-weighted mean cross-entropy over answer tokens

    def save_ck(tag_step: int, vloss: float):
        d = ck_dir / f"step-{tag_step}"
        model.save_pretrained(d)
        torch.save({"optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "step": tag_step, "best": best,
                    "history": history, "epoch": cur_epoch, "elapsed": elapsed0 + time.time() - t0,
                    "py_rng": random.getstate(), "torch_rng": torch.get_rng_state(), "val_loss": vloss}, d / "trainer_state.pt")
        # retention: keep best + last `keep_last`
        cks = sorted(ck_dir.glob("step-*"), key=lambda p: int(p.name.split("-")[1]))
        keep = {p.name for p in cks[-cfg.keep_last:]} | ({f"step-{best['step']}"} if best["step"] is not None else set())
        for p in cks:
            if p.name not in keep:
                shutil.rmtree(p)

    def log(rec: dict):
        history.append(rec)
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    cur_epoch = epoch_start
    if step == 0:
        v = val_loss()
        log({"step": 0, "epoch": 0.0, "val_loss": v, "elapsed_s": 0.0})
        print(f"step 0 val_loss {v:.4f}", flush=True)
    t0 = time.time()
    model.train()
    done = step >= total_steps
    for ep in range(epoch_start, cfg.epochs):
        if done:
            break
        cur_epoch = ep
        order = list(range(len(enc_train)))
        random.Random(cfg.seed + ep).shuffle(order)
        # length-bucketed micro-batches reduce padding (shuffle buckets, not items within a bucket)
        chunks = [order[i:i + 32] for i in range(0, len(order), 32)]
        mbs = []
        for c in chunks:
            c = sorted(c, key=lambda i: len(enc_train[i]["input_ids"]))
            mbs += [c[i:i + cfg.micro_batch] for i in range(0, len(c), cfg.micro_batch)]
        random.Random(cfg.seed + 100 + ep).shuffle(mbs)
        skip = (step - ep * steps_per_epoch) * cfg.grad_accum if step > ep * steps_per_epoch else 0
        acc_loss, acc_tok, k_in_step = 0.0, 0, 0
        for mi, mb in enumerate(mbs):
            if mi < skip:
                continue
            ids, att, lab = collate([enc_train[i] for i in mb], tok.pad_token_id)
            loss, ntok = answer_loss(model, ids, att, lab)
            (loss * ntok / 1000.0).backward()   # token-weighted; scale is undone by the optimizer-step normalisation below
            acc_loss += loss.item() * ntok; acc_tok += ntok; k_in_step += 1
            if k_in_step == cfg.grad_accum or mi == len(mbs) - 1:
                for p in params:
                    if p.grad is not None:
                        p.grad.mul_(1000.0 / acc_tok)
                gnorm = torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm).item()
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
                rec = {"step": step, "epoch": round(ep + (mi + 1) / len(mbs), 3), "train_loss": acc_loss / acc_tok,
                       "lr": sched.get_last_lr()[0], "grad_norm": gnorm, "elapsed_s": round(elapsed0 + time.time() - t0, 1)}
                acc_loss, acc_tok, k_in_step = 0.0, 0, 0
                if step % cfg.eval_every == 0 or step == total_steps or mi == len(mbs) - 1:
                    rec["val_loss"] = val_loss()
                    if rec["val_loss"] < best["val_loss"]:
                        best = {"val_loss": rec["val_loss"], "step": step}
                    log(rec)
                    save_ck(step, rec["val_loss"])
                    print(f"step {step}/{total_steps} ep {rec['epoch']} train {rec['train_loss']:.4f} val {rec['val_loss']:.4f} "
                          f"best@{best['step']} {rec['elapsed_s']:.0f}s", flush=True)
                else:
                    log(rec)
                if step >= total_steps:
                    done = True
                    break

    train_seconds = elapsed0 + time.time() - t0
    # Final adapter = best checkpoint by validation loss (early-stopping style selection on VALIDATION only).
    final = run_dir / "adapter"
    if final.exists():
        shutil.rmtree(final)
    shutil.copytree(ck_dir / f"step-{best['step']}", final, ignore=shutil.ignore_patterns("trainer_state.pt"))
    card = {
        "model_name": "finintel-risk-extractor", "version": VERSION if cfg.method == "lora" else VERSION + "-" + cfg.method,
        "run_name": cfg.run_name, "base_model": BASE_MODEL, "base_model_revision": base_revision(),
        "base_model_license": "Apache-2.0", "method": cfg.method, "config": asdict(cfg),
        "trainable_params": trainable, "total_params": total, "trainable_pct": round(100 * trainable / total, 3),
        "selected_checkpoint": f"step-{best['step']}", "selected_val_loss": best["val_loss"], "optimizer_steps": step,
        "train_seconds": round(train_seconds, 1), "seconds_per_step": round(train_seconds / max(step, 1), 2),
        "peak_rss_mb": round(rss_mb(), 1), "device": "cpu", "threads": cfg.threads,
        "token_stats": tstats,
        "data": {s: {"file": f"data/finetune_v2/{s}.jsonl", "sha256": sha256(DATA / f"{s}.jsonl")} for s in ("train", "validation")},
        "adapter_files": {p.name: sha256(p) for p in final.iterdir() if p.is_file()},
        "intended_use": "Extraction of structured credit-risk statements from research text and disclosures for analyst triage; outputs must be grounded (verified) before display.",
        "not_for": "Credit decisions, ratings or any automated action without human review.",
        "training_data_provenance": "SYNTHETIC passages only (finintel/finetune/data_v2.py). Real 10-K passages are test-only.",
    }
    (run_dir / "model_card.json").write_text(json.dumps(card, indent=2))
    return card


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="lora", choices=["lora", "qlora"])
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--eval-every", type=int, default=20)
    a = ap.parse_args()
    cfg = TrainConfig(method=a.method, rank=a.rank, alpha=2 * a.rank, epochs=a.epochs, max_steps=a.max_steps,
                      eval_every=a.eval_every, run_name=a.run_name or f"{a.method}_r{a.rank}")
    card = train(cfg)
    print(json.dumps({k: card[k] for k in ("version", "selected_checkpoint", "selected_val_loss", "train_seconds",
                                           "seconds_per_step", "trainable_pct", "peak_rss_mb")}, indent=2))


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")   # models are cached; avoid hub rate-limit stalls
    main()
