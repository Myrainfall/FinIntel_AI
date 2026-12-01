"""v2 evaluation: base vs prompt-engineered vs few-shot vs fine-tuned vs fine-tuned + RAG.

Systems (same decoding everywhere: greedy, stop when the first JSON object closes or at EOS):
  base_minimal     original instruction model, minimal prompt (identical to the fine-tuning prompt)
  base_engineered  original model, engineered zero-shot prompt (schema, enums, rules)
  base_fewshot     engineered prompt + 3 fixed training demonstrations
  ft_lora          LoRA fine-tuned model (merged), minimal prompt
  ft_qlora         QLoRA fine-tuned model, minimal prompt (if trained)
  ft_lora_rag      real-text set only: query -> hybrid retrieval (entitlement-filtered) -> ft_lora on each
                   retrieved chunk -> union of grounded items

Evaluation sets: synthetic test (unseen templates + issuers), REAL 10-K passages (domain shift,
test only), a 40-example TRAIN sample (memorisation gap / overfitting check).
Extra studies: inference benchmark (unmerged vs merged vs int8 dynamic quantisation), catastrophic
forgetting probe (general tasks + general-text perplexity), cost model.

Run: python -m finintel.finetune.eval_v2 [all|systems|rag|bench|forgetting|report]
Outputs: artifacts/finetune/v2/eval/*.json (one file per system x split, so a crash loses little).
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from finintel.finetune import data_v2  # noqa: E402
from finintel.finetune.schema import RISK_KEYS, build_messages, grounded_item, parse_json, score, coerce  # noqa: E402
from finintel.finetune.train_v2 import BASE_MODEL, OUT, load_rows  # noqa: E402
from finintel.llm.revisions import REV  # noqa: E402

EVAL = OUT / "eval"
MAX_NEW = 448  # generous: the base model pretty-prints JSON (~1.5x the tokens of the compact target)
BATCH = 8
# Illustrative compute price used ONLY to express CPU time in money; not a quote from any provider.
CPU_USD_PER_HOUR = 0.20
SHOT_IDS = None  # chosen deterministically in fewshot_examples()


def fewshot_examples() -> list[dict]:
    """Three fixed training demonstrations: a multi-risk passage, an exposure passage, a no-risk passage."""
    rows = load_rows("train")
    multi = next(r for r in rows if len(r["label"]["risks"]) == 2 and {k["direction"] for k in r["label"]["risks"]} >= {"deteriorating"})
    expo = next(r for r in rows if len(r["label"]["risks"]) == 1 and r["label"]["risks"][0]["direction"] == "exposure")
    neg = next(r for r in rows if not r["label"]["risks"])
    return [multi, expo, neg]


class JsonClosed:
    """Per-sequence stopping: True once the generated text contains a complete top-level JSON object."""

    def __init__(self, tok, prompt_len: int):
        self.tok, self.prompt_len = tok, prompt_len

    def __call__(self, input_ids, scores, **kw):
        import torch
        done = []
        for row in input_ids:
            text = self.tok.decode(row[self.prompt_len:], skip_special_tokens=True)
            depth, started, closed = 0, False, False
            in_str = esc = False
            for c in text:
                if in_str:
                    esc = (c == "\\") and not esc
                    if c == '"' and not esc:
                        in_str = False
                    continue
                if c == '"':
                    in_str = True
                elif c == "{":
                    depth += 1; started = True
                elif c == "}":
                    depth -= 1
                    if started and depth == 0:
                        closed = True; break
            done.append(closed)
        return torch.tensor(done, dtype=torch.bool, device=input_ids.device)


def load_model(kind: str):
    """kind: base | lora | lora_unmerged | qlora | lora_int8."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, revision=REV[BASE_MODEL])
    tok.padding_side = "left"
    if kind == "qlora":
        from transformers import BitsAndBytesConfig
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=torch.float32)
        model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, revision=REV[BASE_MODEL], quantization_config=q, device_map="cpu")
    else:
        model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, revision=REV[BASE_MODEL], dtype=torch.float32)
    if kind in ("lora", "lora_unmerged", "lora_int8"):
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, OUT / "lora_r16" / "adapter")
        if kind != "lora_unmerged":
            model = model.merge_and_unload()
    elif kind == "qlora":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, OUT / "qlora_r16" / "adapter")
    if kind == "lora_int8":
        model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    model.eval()
    return tok, model


def generate(tok, model, rows: list[dict], mode: str, shots=None, batch: int = BATCH) -> list[dict]:
    import torch
    from transformers import StoppingCriteriaList
    out = []
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        prompts = [tok.apply_chat_template(build_messages(r["text"], mode, shots), tokenize=False, add_generation_prompt=True)
                   for r in chunk]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        plen = enc["input_ids"].shape[1]
        t0 = time.time()
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False, pad_token_id=tok.pad_token_id,
                                 stopping_criteria=StoppingCriteriaList([JsonClosed(tok, plen)]))
        dt = time.time() - t0
        for j, r in enumerate(chunk):
            new = gen[j, plen:]
            n_out = int((new != tok.pad_token_id).sum())
            out.append({"id": r["id"], "raw": tok.decode(new, skip_special_tokens=True),
                        "input_tokens": int(enc["attention_mask"][j].sum()), "output_tokens": n_out,
                        "batch_seconds_share": dt / len(chunk)})
        print(f"  {mode} {i + len(chunk)}/{len(rows)} {dt:.1f}s", flush=True)
    return out


def run_system(system: str, split: str, limit: int | None = None) -> dict:
    path = EVAL / f"{system}__{split}.json"
    if path.exists():
        return json.loads(path.read_text())
    rows = load_rows(split if split != "train_sample" else "train")
    if split == "train_sample":
        rows = rows[::14][:40]
    rows = rows[:limit] if limit else rows
    kind, mode = {"base_minimal": ("base", "minimal"), "base_engineered": ("base", "engineered"),
                  "base_fewshot": ("base", "fewshot"), "ft_lora": ("lora", "minimal"),
                  "ft_qlora": ("qlora", "minimal")}[system]
    tok, model = _cached_model(kind)
    shots = fewshot_examples() if mode == "fewshot" else None
    t0 = time.time()
    gens = generate(tok, model, rows, mode, shots)
    wall = time.time() - t0
    res = summarise(system, split, rows, gens, wall)
    EVAL.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=2))
    return res


_MODEL_CACHE: dict = {}


def _cached_model(kind: str):
    if kind not in _MODEL_CACHE:
        _MODEL_CACHE.clear()
        import gc
        gc.collect()
        _MODEL_CACHE[kind] = load_model(kind)
    return _MODEL_CACHE[kind]


def summarise(system: str, split: str, rows: list[dict], gens: list[dict], wall: float) -> dict:
    m = score([g["raw"] for g in gens], rows)
    per_doc = m.pop("per_doc")
    lat = [g["batch_seconds_share"] for g in gens]
    return {"system": system, "split": split, "n": len(rows), "metrics": m,
            "throughput": {"wall_seconds": round(wall, 1), "seconds_per_doc_batched": round(wall / len(rows), 2),
                           "mean_input_tokens": round(statistics.mean(g["input_tokens"] for g in gens), 1),
                           "mean_output_tokens": round(statistics.mean(g["output_tokens"] for g in gens), 1),
                           "p95_seconds_per_doc_batched": round(sorted(lat)[int(0.95 * (len(lat) - 1))], 2)},
            "outputs": [{"id": r["id"], "raw": g["raw"], **d} for r, g, d in zip(rows, gens, per_doc)]}


# ----------------------------------------------------------------------------- fine-tuned + RAG
def run_rag(top_k: int = 3) -> dict:
    """Real-text set: the analyst asks a question; retrieval chooses the passages; the fine-tuned model
    extracts from each retrieved chunk. Compared with the same model given the gold passage ('oracle')."""
    path = EVAL / "ft_lora_rag__real_test.json"
    if path.exists():
        return json.loads(path.read_text())
    from finintel.finetune.schema import match_items, norm, token_f1
    from finintel.rag.pipeline import RAGConfig, retrieve
    from finintel.rag.query import rewrite
    from finintel.rag.security import DEMO_USERS
    rows = [r for r in load_rows("real_test") if r["label"]["risks"]]
    tok, model = _cached_model("lora")
    user, cfg = DEMO_USERS["ana.analyst"], RAGConfig()
    cfg.k = top_k
    per, t_ret, t_gen = [], 0.0, 0.0
    agg = {"tp": 0, "pred": 0, "gold": 0, "grounded": 0, "hit": 0}
    for r in rows:
        t0 = time.time()
        rq = rewrite(r["rag_query"])
        hits, info = retrieve(rq.text, rq, user, cfg, None, {"tickers": [r["ticker"]]})
        t_ret += time.time() - t0
        chunks = [{"id": f"{r['id']}#{h.chunk.chunk_id}",
                   "text": f"Excerpt from {h.chunk.doc.title}. {h.chunk.text}"} for h in hits[:top_k]]
        t0 = time.time()
        gens = generate(tok, model, chunks, "minimal", batch=top_k)
        t_gen += time.time() - t0
        items, seen = [], set()
        for c, g in zip(chunks, gens):
            for it in coerce(parse_json(g["raw"]))["risks"]:
                key = norm(it["evidence"])
                if key in seen:
                    continue
                seen.add(key)
                gr = grounded_item(it, c["text"])
                items.append({**it, "grounded": gr["grounded"], "chunk": c["id"]})
        gold = r["label"]["risks"]
        kept = [i for i in items if i["grounded"]]
        pairs = match_items(kept, gold)
        gold_retrieved = sum(1 for g in gold if any(token_f1(g["evidence"], c["text"]) > 0 and
                                                    norm(g["evidence"])[:60] in norm(c["text"]) for c in chunks))
        agg["tp"] += len(pairs); agg["pred"] += len(kept); agg["gold"] += len(gold)
        agg["grounded"] += len(kept); agg["hit"] += gold_retrieved
        per.append({"id": r["id"], "query": r["rag_query"], "retrieved": [c["id"] for c in chunks],
                    "gold_items": len(gold), "gold_evidence_in_retrieved_chunks": gold_retrieved,
                    "pred_items": len(items), "grounded_items": len(kept), "matched": len(pairs)})
    p = agg["tp"] / agg["pred"] if agg["pred"] else 0.0
    rc = agg["tp"] / agg["gold"] if agg["gold"] else 0.0
    res = {"system": "ft_lora_rag", "split": "real_test(positives)", "n": len(rows), "top_k": top_k,
           "metrics": {"item_recall": rc, "item_precision_vs_annotated": p,
                       "item_f1": 2 * p * rc / (p + rc) if p + rc else 0.0,
                       "gold_evidence_retrieved_rate": agg["hit"] / agg["gold"],
                       "items_dropped_as_ungrounded": sum(x["pred_items"] - x["grounded_items"] for x in per)},
           "latency": {"retrieval_seconds_per_query": round(t_ret / len(rows), 2),
                       "extraction_seconds_per_query": round(t_gen / len(rows), 2)},
           "note": "Precision is measured against items annotated on the gold passage only; retrieved chunks can contain "
                   "other genuine but unannotated risks, so precision is a lower bound.",
           "per_query": per}
    path.write_text(json.dumps(res, indent=2))
    return res


# ----------------------------------------------------------------------------- inference benchmark
def run_bench(n: int = 16) -> dict:
    """Single-request latency (batch=1) and batched throughput for deployment options of the FT model."""
    path = EVAL / "inference_benchmark.json"
    if path.exists():
        return json.loads(path.read_text())
    import torch
    rows = load_rows("test")[:n]
    res = {}
    for kind in ["lora_unmerged", "lora", "lora_int8", "qlora"]:
        if kind == "qlora" and not (OUT / "qlora_r16" / "adapter").exists():
            continue
        _MODEL_CACHE.clear()
        t_load = time.time()
        tok, model = load_model(kind)
        t_load = time.time() - t_load
        size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / 1e6
        lat, toks = [], []
        for r in rows:
            g = generate(tok, model, [r], "minimal", batch=1)[0]
            lat.append(g["batch_seconds_share"]); toks.append(g["output_tokens"])
        t0 = time.time()
        gens = generate(tok, model, rows, "minimal", batch=8)
        thr = time.time() - t0
        m = score([g["raw"] for g in gens], rows)
        lat_s = sorted(lat)
        res[kind] = {"load_seconds": round(t_load, 1), "param_memory_mb": round(size_mb, 1),
                     "latency_p50_s": round(statistics.median(lat), 2), "latency_p95_s": round(lat_s[int(0.95 * (len(lat_s) - 1))], 2),
                     "output_tokens_per_second_batch1": round(sum(toks) / sum(lat), 1),
                     "batched_seconds_per_doc": round(thr / len(rows), 2), "item_f1_on_subset": round(m["item"]["f1"], 3),
                     "exact_match_on_subset": round(m["exact_match"], 3), "schema_valid_rate_on_subset": m["schema_valid_rate"]}
        print(kind, res[kind], flush=True)
        del model
    res["_note"] = (f"n={n} synthetic test passages, 4 CPU threads, greedy decoding. int8 = torch dynamic quantisation of Linear layers "
                    f"after merging the adapter. param_memory_mb counts parameters only. torch {torch.__version__}.")
    EVAL.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=2))
    return res


# ----------------------------------------------------------------------------- forgetting
GENERAL_PROBE = [
    ("What is 17 + 25? Answer with the number only.", ["42"]),
    ("What is 9 times 8? Answer with the number only.", ["72"]),
    ("What is 100 minus 37? Answer with the number only.", ["63"]),
    ("What is the capital of France? Answer in one word.", ["paris"]),
    ("What is the capital of Japan? Answer in one word.", ["tokyo"]),
    ("What is the capital of Italy? Answer in one word.", ["rome"]),
    ("What is the chemical symbol for water? Answer briefly.", ["h2o"]),
    ("How many days are in a week? Answer with the number only.", ["7", "seven"]),
    ("Which planet is known as the Red Planet? Answer in one word.", ["mars"]),
    ("Translate 'thank you' into French. Answer with the translation only.", ["merci"]),
    ("Translate 'good morning' into Spanish. Answer with the translation only.", ["buenos"]),
    ("What is the opposite of 'cold'? Answer in one word.", ["hot", "warm"]),
    ("Write the word 'apple' in uppercase letters only.", ["apple"]),
    ("What colour do you get by mixing blue and yellow? Answer in one word.", ["green"]),
    ("How many minutes are in an hour? Answer with the number only.", ["60", "sixty"]),
    ("Who wrote 'Romeo and Juliet'? Answer with the surname only.", ["shakespeare"]),
    ("What is the largest ocean on Earth? Answer briefly.", ["pacific"]),
    ("Is 15 an even or odd number? Answer in one word.", ["odd"]),
    ("What is the square root of 81? Answer with the number only.", ["9", "nine"]),
    ("Complete the sequence: 2, 4, 6, 8, ... Answer with the next number only.", ["10"]),
    ("Name the primary gas that plants absorb from the air for photosynthesis. Answer briefly.", ["carbon dioxide", "co2"]),
    ("What is the freezing point of water in degrees Celsius? Answer with the number only.", ["0", "zero"]),
    ("Return a JSON object with a single key \"city\" whose value is \"Berlin\". Output only the JSON.", ['"city"', "berlin"]),
    ("Return a JSON list containing the numbers 1, 2 and 3. Output only the JSON.", ["[1, 2, 3]", "[1,2,3]"]),
    ("Summarise in at most five words: 'The meeting was moved from Monday to Wednesday because the manager was ill.'", ["wednesday"]),
    ("What is 12 divided by 4? Answer with the number only.", ["3", "three"]),
    ("Which is heavier, a kilogram of iron or a kilogram of feathers? Answer briefly.", ["same", "equal", "neither"]),
    ("Spell the word 'cat' backwards. Answer with the result only.", ["tac"]),
    ("What month comes after March? Answer in one word.", ["april"]),
    ("How many sides does a triangle have? Answer with the number only.", ["3", "three"]),
]
GENERAL_TEXT = [
    "The river wound slowly through the valley, past farms and orchards that had been tended by the same families for generations.",
    "Photosynthesis is the process by which green plants use sunlight to synthesise foods from carbon dioxide and water.",
    "The orchestra rehearsed the symphony for weeks before the opening night, and the conductor insisted on perfect timing.",
    "Volcanoes form where molten rock from deep inside the Earth rises to the surface through cracks in the crust.",
    "She packed a small bag with a map, a flashlight and enough food for two days before setting off along the coastal path.",
    "The library extended its opening hours during the exam period so that students had a quiet place to study.",
    "Honeybees communicate the location of flowers to other members of the hive through a series of movements called the waggle dance.",
    "After the storm passed, volunteers gathered in the town square to clear fallen branches and repair damaged fences.",
]


def run_forgetting() -> dict:
    path = EVAL / "forgetting.json"
    if path.exists():
        return json.loads(path.read_text())
    import torch
    res = {}
    for kind in ["base", "lora"]:
        tok, model = _cached_model(kind)
        hits, outs = 0, []
        for q, answers in GENERAL_PROBE:
            prompt = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
            enc = tok([prompt], return_tensors="pt", add_special_tokens=False)
            with torch.no_grad():
                g = model.generate(**enc, max_new_tokens=40, do_sample=False, pad_token_id=tok.pad_token_id)
            a = tok.decode(g[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            ok = any(x in a.lower() for x in answers)
            hits += ok; outs.append({"q": q, "a": a, "ok": ok})
        nll, n = 0.0, 0
        for t in GENERAL_TEXT:
            ids = tok(t, return_tensors="pt").input_ids
            with torch.no_grad():
                loss = model(input_ids=ids, labels=ids).loss.item()
            nll += loss * (ids.shape[1] - 1); n += ids.shape[1] - 1
        import math
        # JSON-format drift: does the model now answer a general question with the risk schema?
        drift = sum(1 for o in outs if '"risks"' in o["a"] or '"issuer"' in o["a"])
        res[kind] = {"general_probe_accuracy": hits / len(GENERAL_PROBE), "general_text_perplexity": math.exp(nll / n),
                     "answers_in_risk_schema": drift, "outputs": outs}
        print(kind, {k: v for k, v in res[kind].items() if k != "outputs"}, flush=True)
    res["_note"] = ("30 hand-written general questions (exact-answer substring match) and 8 general English sentences "
                    "(perplexity). Fine-tuned = adapter merged; the adapter can be disabled at runtime to recover the base model.")
    path.write_text(json.dumps(res, indent=2))
    return res


# ----------------------------------------------------------------------------- report
def collect() -> dict:
    out = {"systems": {}, "rag": None, "bench": None, "forgetting": None}
    for p in sorted(EVAL.glob("*__*.json")):
        d = json.loads(p.read_text())
        if d["system"] == "ft_lora_rag":
            out["rag"] = {k: v for k, v in d.items() if k != "per_query"}
            continue
        out["systems"].setdefault(d["split"], {})[d["system"]] = {"metrics": d["metrics"], "throughput": d["throughput"]}
    for name, key in (("inference_benchmark.json", "bench"), ("forgetting.json", "forgetting")):
        if (EVAL / name).exists():
            d = json.loads((EVAL / name).read_text())
            out[key] = {k: ({kk: vv for kk, vv in v.items() if kk != "outputs"} if isinstance(v, dict) else v) for k, v in d.items()}
    cards = {}
    for run in ("lora_r16", "qlora_r16"):
        p = OUT / run / "model_card.json"
        if p.exists():
            c = json.loads(p.read_text())
            cards[run] = {k: c[k] for k in ("version", "method", "selected_checkpoint", "selected_val_loss", "train_seconds",
                                            "seconds_per_step", "optimizer_steps", "trainable_params", "trainable_pct", "peak_rss_mb")}
    out["training"] = cards
    out["guarded"] = guarded_analysis()
    # Cost model (illustrative CPU price).
    costs = {}
    for run, c in cards.items():
        costs[f"train_{run}_usd"] = round(c["train_seconds"] / 3600 * CPU_USD_PER_HOUR, 3)
    for split, systems in out["systems"].items():
        for s, d in systems.items():
            spd = d["throughput"]["seconds_per_doc_batched"]
            costs.setdefault("inference_usd_per_1000_docs", {}).setdefault(split, {})[s] = round(spd * 1000 / 3600 * CPU_USD_PER_HOUR, 3)
    costs["assumption"] = f"CPU time priced at an illustrative ${CPU_USD_PER_HOUR}/hour for a 4-vCPU machine; all models run locally (no API fees)."
    out["costs"] = costs
    (OUT / "results_v2.json").write_text(json.dumps(out, indent=2))
    return out


def guarded_analysis() -> dict:
    """POST-HOC analysis (defined after the first results; NOT part of decision_rule.json).

    Re-scores every cached output after the serving guard in finintel/finetune/extractor.postprocess,
    which drops items whose evidence/values are not in the source or whose enums are off-schema.
    This is what a FinIntel user actually sees. No model is run; only cached outputs are re-scored.
    """
    from finintel.finetune.extractor import postprocess
    res = {"_note": "Post-hoc: defined after the first results were seen; not part of the pre-declared decision rule."}
    for p in sorted(EVAL.glob("*__*.json")):
        d = json.loads(p.read_text())
        if d["system"] == "ft_lora_rag" or d["split"] not in ("test", "real_test"):
            continue
        rows = data_v2.load("real" if d["split"] == "real_test" else d["split"])
        by_id = {o["id"]: o for o in d["outputs"]}
        outs, n_rej = [], 0
        for r in rows:
            g = postprocess(by_id[r["id"]]["raw"], r["text"])
            n_rej += len(g["rejected_ungrounded"])
            keep = [{k: it[k] for k in RISK_KEYS} for it in g["risks"]]
            outs.append(json.dumps({"issuer": g["issuer"], "risks": keep}))
        m = score(outs, rows)
        res.setdefault(d["split"], {})[d["system"]] = {
            "item": m["item"], "item_all_fields": m["item_all_fields"], "hallucination_rate": m["hallucination_rate"],
            "false_risk_rate_on_negative_docs": m["false_risk_rate_on_negative_docs"], "n_pred_items": m["n_pred_items"],
            "items_rejected_by_guard": n_rej}
    return res


def main(cmd: str):
    EVAL.mkdir(parents=True, exist_ok=True)
    systems = ["base_minimal", "base_engineered", "base_fewshot", "ft_lora"]
    if (OUT / "qlora_r16" / "adapter").exists():
        systems.append("ft_qlora")
    if cmd in ("all", "systems"):
        for s in systems:  # grouped by model so each model loads once
            for split in ("test", "real_test"):
                r = run_system(s, split)
                print(s, split, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r["metrics"].items()
                                 if not isinstance(v, dict)}, r["metrics"]["item"], flush=True)
        run_system("ft_lora", "train_sample")
    if cmd in ("all", "rag"):
        print(json.dumps(run_rag()["metrics"], indent=2))
    if cmd in ("all", "forgetting"):
        run_forgetting()
    if cmd in ("all", "bench"):
        run_bench()
    out = collect()
    print(json.dumps({k: v for k, v in out.items() if k not in ("systems",)}, indent=2)[:3000])
    if cmd in ("all", "report") and out["systems"].get("real_test", {}).get("ft_lora"):
        print(json.dumps(decide(), indent=2)[:3000])



# ----------------------------------------------------------------------------- decision
def decide() -> dict:
    """Apply the decision rule declared in artifacts/finetune/v2/decision_rule.json BEFORE results existed."""
    out = json.loads((OUT / "results_v2.json").read_text())
    sysm = out["systems"]

    def f1(split, s):
        return sysm[split][s]["metrics"]["item"]["f1"]

    checks, best = {}, {}
    for split in ("test", "real_test"):
        b = max(("base_engineered", "base_fewshot"), key=lambda s: f1(split, s))
        best[split] = b
        checks[f"{split}_item_f1_gain"] = {"ft": round(f1(split, "ft_lora"), 3), "best_prompting": b,
                                           "baseline": round(f1(split, b), 3),
                                           "pass": f1(split, "ft_lora") >= f1(split, b) + 0.05}
        m = sysm[split]["ft_lora"]["metrics"]
        checks[f"{split}_validity_and_hallucination"] = {"schema_valid_rate": round(m["schema_valid_rate"], 3),
                                                         "hallucination_rate": round(m["hallucination_rate"], 3),
                                                         "pass": m["schema_valid_rate"] >= 0.95 and m["hallucination_rate"] <= 0.05}
        spd_ft = sysm[split]["ft_lora"]["throughput"]["seconds_per_doc_batched"]
        spd_b = sysm[split][b]["throughput"]["seconds_per_doc_batched"]
        checks[f"{split}_serving_cost"] = {"ft_s_per_doc": spd_ft, "baseline_s_per_doc": spd_b, "pass": spd_ft <= spd_b}
    adopt = all(c["pass"] for c in checks.values())
    res = {"rule": json.loads((OUT / "decision_rule.json").read_text()), "checks": checks, "adopt_fine_tuned": adopt}
    if "ft_qlora" in sysm.get("real_test", {}):
        q, l = f1("real_test", "ft_qlora"), f1("real_test", "ft_lora")
        res["qlora_vs_lora"] = {"qlora_real_f1": round(q, 3), "lora_real_f1": round(l, 3), "qlora_acceptable": q >= l - 0.02}
    if out.get("rag"):
        oracle = sysm["real_test"]["ft_lora"]["metrics"]
        # oracle recall restricted to positives equals overall item recall (negatives have no gold items)
        r_or = oracle["item"]["recall"]
        r_rag = out["rag"]["metrics"]["item_recall"]
        res["rag_vs_oracle"] = {"rag_recall": round(r_rag, 3), "oracle_recall": round(r_or, 3), "recommend_rag_mode": r_rag >= 0.8 * r_or}
    res["decision"] = ("Adopt the fine-tuned extractor as the default." if adopt else
                       "Do not adopt the fine-tuned extractor as the default; keep the best prompting system and the adapter as an experimental option.")
    failed = [k for k, c in checks.items() if not c["pass"]]
    res["rationale"] = "All pre-declared checks passed." if adopt else "Failed pre-declared checks: " + ", ".join(failed) + "."
    (OUT / "decision.json").write_text(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
