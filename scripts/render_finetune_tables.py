"""Render markdown tables for docs/FINETUNING_EXPERIMENT_REPORT.md from artifacts/finetune/v2/ (no hand-copied numbers).

Run: python scripts/render_finetune_tables.py > /tmp/tables.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "artifacts" / "finetune" / "v2"
NAMES = {"base_minimal": "1 Base model, minimal prompt", "base_engineered": "2 Base, engineered prompt",
         "base_fewshot": "3 Base, few-shot (3 demos)", "ft_lora": "4 LoRA fine-tuned", "ft_qlora": "4b QLoRA fine-tuned"}


def f(x, d=3):
    return "n/a" if x is None else (f"{x:.{d}f}" if isinstance(x, float) else str(x))


def systems_table(split: str, R: dict) -> str:
    S = R["systems"].get(split, {})
    cols = ["System", "JSON valid", "Schema valid", "Exact match", "Item P", "Item R", "Item F1", "F1 all fields",
            "Extraction acc.", "Direction acc.*", "Severity acc.*", "Values R*", "Grounded", "Halluc. items",
            "False-risk (no-risk docs)", "s/doc", "in tok", "out tok"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for k in NAMES:
        if k not in S:
            continue
        m, t = S[k]["metrics"], S[k]["throughput"]
        lines.append("| " + " | ".join([NAMES[k], f(m["json_valid_rate"]), f(m["schema_valid_rate"]), f(m["exact_match"]),
                                        f(m["item"]["precision"]), f(m["item"]["recall"]), f(m["item"]["f1"]),
                                        f(m["item_all_fields"]["f1"]), f(m["extraction_accuracy"]),
                                        f(m["matched_direction_accuracy"]), f(m["matched_severity_accuracy"]),
                                        f(m["matched_values_recall"]), f(m["groundedness"]), str(m["hallucinated_items"]),
                                        f(m["false_risk_rate_on_negative_docs"]), f(t["seconds_per_doc_batched"], 2),
                                        f(t["mean_input_tokens"], 0) if False else str(round(t["mean_input_tokens"])),
                                        str(round(t["mean_output_tokens"]))]) + " |")
    n = next(iter(S.values()))["metrics"] if S else {}
    lines.append(f"\n*On matched items. n = {n.get('n_docs')} passages, {n.get('n_gold_items')} gold items, "
                 f"{n.get('negative_docs')} passages without risk.")
    return "\n".join(lines)


def main():
    R = json.loads((V2 / "results_v2.json").read_text())
    out = []
    for split, title in (("test", "Synthetic test (unseen templates, issuers, distractors)"),
                         ("real_test", "Real SEC 10-K passages (test only)"), ("train_sample", "Training sample (40)")):
        if split in R["systems"]:
            out += [f"### {title}", systems_table(split, R), ""]
    if R.get("guarded"):
        G = R["guarded"]
        out += ["### After the serving guard (post-hoc; not part of the decision rule)", G.get("_note", ""), "",
                "| Split | System | Item P | Item R | Item F1 | F1 all fields | Halluc. rate | False-risk | Items rejected |",
                "|---|---|---|---|---|---|---|---|---|"]
        for split in ("test", "real_test"):
            for k in NAMES:
                if k in G.get(split, {}):
                    g = G[split][k]
                    out.append(f"| {split} | {NAMES[k]} | {f(g['item']['precision'])} | {f(g['item']['recall'])} | {f(g['item']['f1'])} | "
                               f"{f(g['item_all_fields']['f1'])} | {f(g['hallucination_rate'])} | {f(g['false_risk_rate_on_negative_docs'])} | "
                               f"{g['items_rejected_by_guard']} |")
        out.append("")
    if R.get("rag"):
        g = R["rag"]
        out += ["### Fine-tuned + RAG (real positives)", "| Metric | Value |", "|---|---|"]
        out += [f"| {k} | {f(v)} |" for k, v in g["metrics"].items()] + [f"| {k} | {f(v, 2)} |" for k, v in g["latency"].items()] + [""]
    if R.get("bench"):
        b = R["bench"]
        keys = [k for k in b if not k.startswith("_")]
        cols = ["load_seconds", "param_memory_mb", "latency_p50_s", "latency_p95_s", "output_tokens_per_second_batch1",
                "batched_seconds_per_doc", "item_f1_on_subset", "exact_match_on_subset", "schema_valid_rate_on_subset"]
        out += ["### Inference benchmark", "| Variant | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
        out += ["| " + k + " | " + " | ".join(f(b[k][c], 2) if isinstance(b[k][c], float) else str(b[k][c]) for c in cols) + " |" for k in keys]
        out += ["", b.get("_note", ""), ""]
    if R.get("forgetting"):
        g = R["forgetting"]
        out += ["### Forgetting probe", "| Model | General questions | General-text perplexity | Answers in risk JSON |", "|---|---|---|---|"]
        out += [f"| {k} | {f(g[k]['general_probe_accuracy'])} | {f(g[k]['general_text_perplexity'], 2)} | {g[k]['answers_in_risk_schema']} |"
                for k in ("base", "lora") if k in g] + [""]
    if R.get("training"):
        out += ["### Training runs", "| Run | Version | Steps | Selected | Val loss | Minutes | s/step | Trainable | Peak RSS MB |",
                "|---|---|---|---|---|---|---|---|---|"]
        for k, c in R["training"].items():
            out.append(f"| {k} | {c['version']} | {c['optimizer_steps']} | {c['selected_checkpoint']} | {f(c['selected_val_loss'], 4)} | "
                       f"{c['train_seconds'] / 60:.1f} | {c['seconds_per_step']} | {c['trainable_params']:,} ({c['trainable_pct']}%) | {c['peak_rss_mb']} |")
        out.append("")
    if R.get("costs"):
        out += ["### Costs (illustrative)", "```", json.dumps(R["costs"], indent=1), "```"]
    d = V2 / "decision.json"
    if d.exists():
        out += ["### Decision (rule declared before evaluation)", "```", json.dumps(json.loads(d.read_text())["checks"], indent=1), "```"]
    sys.stdout.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
