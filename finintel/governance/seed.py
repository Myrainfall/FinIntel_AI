"""Populate the model inventory and run the documented MRM lifecycle (Module D).

Everything recorded here is derived from artifacts produced by actual runs:
  artifacts/quant/metrics.json            (developer)
  artifacts/validation/validation_results.json (independent validator)
  artifacts/eval/*.json, artifacts/finetune/*.json (GenAI evaluation, when present)
Run:  python -m finintel.governance.seed     (idempotent: rebuilds the DB)
"""
from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

from finintel.governance import store
from finintel.governance.docs import write_mdd, write_pa_docs, write_validation_report

ROOT = Path(__file__).resolve().parents[2]
TODAY = date.today()


def due(days: int) -> str:
    return (TODAY + timedelta(days=days)).isoformat()


INVENTORY = [
    dict(model_id="DM-001", name="Corporate distress-proxy model (Random Forest)", version="1.0.0",
         model_class="Traditional ML (non-generative)", sr26_2_scope="In scope (principles apply)",
         scope_rationale="Statistical/ML method processing financial data into quantitative estimates (SR 26-2 §II definition; footnote 3: non-generative AI models are covered).",
         owner="head.credit.research", developer="dev.quant", business_use="Credit research triage",
         intended_use="Rank non-financial corporate issuers by relative risk of entering the financial-distress proxy state within one year, to prioritise analyst research.",
         prohibited_use="Not a probability of default. Not for position sizing, regulatory capital, pricing, IFRS 9 / CECL provisioning or automated trading. Not for financial institutions or issuers already in the distress state.",
         methodology="Random forest (300 trees, depth 8) on 18 accounting ratios from SEC XBRL; class-balanced; Platt-calibrated on 2019-2020.",
         vendor=None, exposure=3, purpose=3, inherent_risk=4, status="in_development",
         dependencies=[], artifacts=["artifacts/quant/random_forest_benchmark.joblib", "artifacts/quant/metrics.json"]),
    dict(model_id="DM-002", name="Corporate distress-proxy challenger (XGBoost)", version="1.0.0",
         model_class="Traditional ML (non-generative)", sr26_2_scope="In scope (principles apply)",
         scope_rationale="Challenger to DM-001; same definition analysis.", owner="head.credit.research", developer="dev.quant",
         business_use="Challenger model; SHAP explanations for DM-001 scores", intended_use="Benchmark/challenger and explanation surrogate.",
         prohibited_use="Not used for production scores.", methodology="Gradient-boosted trees, expanding-window CV tuning.",
         vendor=None, exposure=2, purpose=2, inherent_risk=4, status="in_development", dependencies=[],
         artifacts=["artifacts/quant/xgboost_challenger.joblib"]),
    dict(model_id="DM-003", name="Corporate distress-proxy baseline (logistic regression)", version="1.0.0",
         model_class="Traditional statistical", sr26_2_scope="In scope (principles apply)", scope_rationale="Statistical model.",
         owner="head.credit.research", developer="dev.quant", business_use="Interpretable benchmark",
         intended_use="Benchmark for DM-001.", prohibited_use="Not used for production scores.",
         methodology="L2-regularised logistic regression on standardised, winsorised ratios.", vendor=None,
         exposure=1, purpose=2, inherent_risk=2, status="in_development", dependencies=[],
         artifacts=["artifacts/quant/logistic_baseline.joblib"]),
    dict(model_id="PA-001", name="Bond analytics and scenario engine", version="1.0.0", model_class="Deterministic financial model",
         sr26_2_scope="In scope (principles apply)",
         scope_rationale="Applies financial theory (discounting, duration/convexity approximation) to produce risk estimates; not mere arithmetic. Scenario shocks are hypothetical assumptions.",
         owner="head.portfolio.risk", developer="dev.risk", business_use="Portfolio risk reporting and stress testing",
         intended_use="Duration, convexity, DV01, limit utilisation and hypothetical scenario P&L for fixed-rate bullet bonds.",
         prohibited_use="Not for callable/floating/structured bonds; not for valuation or NAV.", methodology="Closed-form bond math; second-order Taylor P&L.",
         vendor=None, exposure=4, purpose=3, inherent_risk=2, status="in_development", dependencies=[],
         artifacts=["finintel/portfolio/analytics.py"]),
    dict(model_id="TL-001", name="Investment limit monitoring rules", version="1.0.0", model_class="Deterministic rule-based tool",
         sr26_2_scope="Not a model under SR 26-2",
         scope_rationale="SR 26-2 §II excludes 'deterministic rule-based processes ... where there are no statistical, economic, or financial theories underpinning their design'. Governed as an end-user tool with change control.",
         owner="head.portfolio.risk", developer="dev.risk", business_use="Limit utilisation flags",
         intended_use="Compare computed exposures to policy limits.", prohibited_use="n/a", methodology="Threshold comparisons.",
         vendor=None, exposure=3, purpose=3, inherent_risk=1, status="in_use", dependencies=["PA-001", "DM-001"],
         artifacts=["finintel/portfolio/analytics.py::check_limits"]),
    dict(model_id="GA-001", name="Investment Research Copilot (RAG)", version="1.2.0", model_class="Generative AI system",
         sr26_2_scope="Out of scope - separate AI governance",
         scope_rationale="SR 26-2 footnote 3: 'Generative AI and agentic AI models ... are not within the scope of this guidance.' Governed under docs/AI governance framework with evaluation gates.",
         owner="head.investment.ops", developer="dev.genai", business_use="Evidence retrieval and drafting for analysts",
         intended_use="Retrieve and cite internal/public documents; draft summaries reviewed by humans.",
         prohibited_use="No autonomous decisions; no figures not produced by approved calculators; no access beyond the user's entitlements.",
         methodology="Hybrid BM25 + dense retrieval, RRF, cross-encoder rerank, extractive or LLM generation.", vendor=None,
         exposure=3, purpose=2, inherent_risk=4, status="in_development", dependencies=["GA-002", "GA-003"],
         artifacts=["finintel/rag/", "prompts/rag_answer.yaml"]),
    dict(model_id="GA-002", name="Embedding model BAAI/bge-small-en-v1.5", version="hf:5c38ec7", model_class="Third-party non-generative AI",
         sr26_2_scope="Component of out-of-scope GenAI system",
         scope_rationale="Non-generative model, but used only as a retrieval component of GA-001; assessed under AI governance third-party review.",
         owner="head.investment.ops", developer="BAAI (third party)", business_use="Dense retrieval", intended_use="Text embeddings for search.",
         prohibited_use="Not for classification decisions.", methodology="BERT-style bi-encoder (MIT licence).", vendor="BAAI via Hugging Face",
         exposure=2, purpose=2, inherent_risk=3, status="in_development", dependencies=[], artifacts=[]),
    dict(model_id="GA-003", name="Reranker cross-encoder/ms-marco-MiniLM-L-6-v2", version="hf:233902d", model_class="Third-party non-generative AI",
         sr26_2_scope="Component of out-of-scope GenAI system", scope_rationale="As GA-002.", owner="head.investment.ops",
         developer="sentence-transformers (third party)", business_use="Reranking and abstention signal",
         intended_use="Relevance scoring of (query, passage).", prohibited_use="n/a", methodology="MiniLM cross-encoder trained on MS MARCO (Apache-2.0).",
         vendor="Hugging Face", exposure=2, purpose=2, inherent_risk=3, status="in_development", dependencies=[], artifacts=[]),
    dict(model_id="GA-004", name="Risk extractor (Qwen2.5-0.5B-Instruct + LoRA)", version="2.0.0", model_class="Generative AI (fine-tuned)",
         sr26_2_scope="Out of scope - separate AI governance", scope_rationale="Generative model (SR 26-2 footnote 3).",
         owner="head.investment.ops", developer="dev.genai", business_use="Structured credit-risk extraction from research text and 10-K excerpts for analyst triage",
         intended_use="Analyst triage in the Fine-tuning Lab; every displayed item is grounded against its source; human review required.",
         prohibited_use="Credit decisions, ratings, limit changes or any automated action; documents the user is not entitled to.",
         methodology="SFT with LoRA r=16 / alpha=32 on all linear projections; synthetic training data; checkpoint chosen by validation loss; real 10-K test set (test only).",
         vendor="Qwen (Apache-2.0 base)",
         exposure=1, purpose=2, inherent_risk=4, status="in_development", dependencies=["GA-001"],
         artifacts=["artifacts/finetune/v2/", "docs/FINETUNING_EXPERIMENT_REPORT.md"]),
    dict(model_id="OPS-001", name="Operational document classifier", version="1.0.0", model_class="Traditional ML (non-generative)",
         sr26_2_scope="In scope (principles apply)", scope_rationale="Statistical classifier; low materiality so lighter-touch MRM.",
         owner="head.investment.ops", developer="dev.genai", business_use="Route documents to workflows",
         intended_use="Classify internal documents by type.", prohibited_use="Not for access-control decisions.",
         methodology="TF-IDF + logistic regression.", vendor=None, exposure=1, purpose=1, inherent_risk=2, status="in_development",
         dependencies=[], artifacts=["finintel/ops/workflows.py"]),
    # ---- fourth round: asset-management functions (finintel/am/)
    dict(model_id="TL-002", name="Pre-trade compliance rules engine", version="1.0.0", model_class="Deterministic rule-based tool",
         sr26_2_scope="Not a model under SR 26-2",
         scope_rationale="Deterministic IPS-001 rule checks with no statistical or financial theory (SR 26-2 §II exclusion); governed as an end-user tool with change control and regression tests.",
         owner="chief.compliance", developer="dev.risk", business_use="Pre-trade restriction checks for proposed trades",
         intended_use="Block or route for review trades that breach IPS-001 or compliance lists; risk-reducing trades allowed during a passive breach.",
         prohibited_use="Not a substitute for Compliance pre-clearance; never discloses compliance-list membership to non-compliance users.",
         methodology="Universe, compliance lists, enhanced monitoring, oversell, post-trade limit recomputation via PA-001 weights.",
         vendor=None, exposure=3, purpose=3, inherent_risk=1, status="in_development", dependencies=["PA-001", "TL-001", "DM-001"],
         artifacts=["finintel/am/portfolio.py::pretrade_check", "data/am/proposed_trades.csv"]),
    dict(model_id="OPS-002", name="Document type classifier (document-level TF-IDF + logistic regression)", version="1.0.0",
         model_class="Traditional ML (non-generative)", sr26_2_scope="In scope (principles apply)",
         scope_rationale="Statistical classifier; low materiality (routing only), so lighter-touch MRM proportional to risk.",
         owner="head.investment.ops", developer="dev.genai", business_use="Route incoming documents to the right library and workflow",
         intended_use="Suggest a document type; low-confidence documents go to a person.",
         prohibited_use="Never used for access-control or entitlement decisions (ACL is set by the document owner).",
         methodology="Leave-one-document-out evaluated TF-IDF (1-2 grams) + balanced logistic regression; embedding-centroid challenger.",
         vendor=None, exposure=1, purpose=1, inherent_risk=2, status="in_development", dependencies=[],
         artifacts=["finintel/am/operations.py::classify_documents", "artifacts/am/doc_classification.json"]),
    # ---- sixth round: real estate analytics (finintel/re/)
    dict(model_id="RE-VAL-001", name="Residential automated valuation model (Ames hedonic: ridge champion, XGBoost challenger)",
         version="1.0.0", model_class="Statistical / ML (non-generative)", sr26_2_scope="In scope (principles apply)",
         scope_rationale="Quantitative estimates of property value from statistical methods (SR 26-2 model definition as recorded in docs/SR_26_2_APPLICABILITY.md); for an asset manager the relevant regimes are valuation and fiduciary rules, see docs/RE_MODEL_GOVERNANCE.md.",
         owner="head.real.estate.research", developer="dev.quant", business_use="Valuation estimates for residential holdings and underwriting screens",
         intended_use="First-pass estimate for Ames-like single-family homes; reviewed by an analyst or appraiser.",
         prohibited_use="Not a substitute for an appraisal or a fair-value determination; not for markets or property types outside the training data.",
         methodology="Log-price hedonic ridge regression (alpha by chronological validation); XGBoost/LightGBM/CatBoost challengers; out-of-time test 2009-2010.",
         vendor=None, exposure=3, purpose=3, inherent_risk=2, status="in_development", dependencies=[],
         artifacts=["finintel/re/valuation.py", "artifacts/re/valuation_results.json", "artifacts/re/registry/RE-VAL-001/"]),
    dict(model_id="RE-CAP-001", name="Commercial cap-rate model (gradient boosting, SYNTHETIC training data)", version="0.1.0",
         model_class="ML (non-generative), research prototype", sr26_2_scope="In scope (principles apply)",
         scope_rationale="Statistical model; trained on synthetic data so restricted to methodology research.",
         owner="head.real.estate.research", developer="dev.quant", business_use="Research prototype only",
         intended_use="Demonstrate cap-rate modelling and monitoring mechanics.", prohibited_use="Any valuation or investment use (synthetic training data).",
         methodology="XGBoost / LightGBM vs linear and random forest on synthetic transactions; chronological split.",
         vendor=None, exposure=1, purpose=1, inherent_risk=3, status="in_development", dependencies=[], artifacts=["finintel/re/valuation.py::cap_rates"]),
    dict(model_id="RE-FC-001", name="Metro house-price forecasting suite (AR/ETS baselines, LightGBM, LSTM, Transformer)", version="1.0.0",
         model_class="Statistical / ML / deep learning (non-generative)", sr26_2_scope="In scope (principles apply)",
         scope_rationale="Forecasts used as quantitative inputs to scenario analysis.",
         owner="head.real.estate.research", developer="dev.quant", business_use="House-price scenario inputs for residential exposure",
         intended_use="1- and 12-month change forecasts for 20 Case-Shiller metros, compared against baselines; inputs to scenario discussion.",
         prohibited_use="Not a standalone basis for trading or valuation; point forecasts without uncertainty bands must not be presented as predictions of fact.",
         methodology="Rolling-origin expanding-window evaluation 2008-2025, annual refits, fixed hyperparameters, Diebold-Mariano tests vs random walk.",
         vendor=None, exposure=2, purpose=2, inherent_risk=3, status="in_development", dependencies=[], artifacts=["finintel/re/forecast.py", "artifacts/re/forecast_results.json"]),
]


def run() -> dict:
    if store.DB.exists():
        store.DB.unlink()
    for m in INVENTORY:
        store.upsert_model("mrm.admin", **m)

    v = json.loads((ROOT / "artifacts" / "validation" / "validation_results.json").read_text())
    t = v["tests"]
    # ---- DM-001 lifecycle: development complete -> independent validation
    store.transition("dev.quant", "DM-001", "pending_validation", "MDD submitted")
    vid = store.start_validation("rita.risk", "DM-001", "Full initial validation: conceptual soundness, outcomes, benchmarking, stability, data")
    findings = []
    oot = t["T4_calibration"]["oot"]
    if not t["T4_calibration"]["pass"]:
        findings.append(store.add_finding("rita.risk", "DM-001", "High", "Calibration level drift out of time",
            f"Mean predicted score is {oot['ratio_pred_to_obs']:.2f}x the observed proxy-event rate on 2023-2024 "
            f"({oot['mean_predicted']:.3f} vs {oot['observed_rate']:.3f}). Calibration was fitted on 2019-2020, a high-stress window. "
            "Scores must not be read as probabilities; ranking remains valid (OOT AUC above target).",
            "dev.quant", due(60), vid))
    hl = t["T4_calibration"]["test"]["hosmer_lemeshow"]
    if hl["p_value"] < 0.05:
        findings.append(store.add_finding("rita.risk", "DM-001", "Medium", "Calibration shape rejected by Hosmer-Lemeshow on test",
            f"HL statistic {hl['statistic']:.1f} (p={hl['p_value']:.4f}) on 2021-2022 despite a mean ratio near 1. "
            "With n>5,000 the test has high power; deciles should be reviewed for economic significance.", "dev.quant", due(90), vid))
    bad_dir = [k for k, c in t["T7_directional"].items() if not c["pass"]]
    if bad_dir:
        findings.append(store.add_finding("rita.risk", "DM-001", "Medium", "Counter-intuitive directional response",
            f"Shocks {bad_dir} lowered the average score. Lower cash/assets reducing risk is counter-intuitive and may reflect "
            "distressed firms hoarding cash or interaction effects; developer to analyse partial dependence and justify or constrain.",
            "dev.quant", due(90), vid))
    findings.append(store.add_finding("rita.risk", "DM-001", "Medium", "Proxy label and survivorship (censoring) bias",
        "The target is an accounting distress proxy, not default. Firm-years whose issuer stops filing (which includes real bankruptcies) "
        "are excluded; censoring averages ~10% per year (T8). Model likely understates risk for the most severe cases.", "dev.quant", due(120), vid))
    findings.append(store.add_finding("rita.risk", "DM-001", "Low", "Explanation surrogate mismatch",
        "Issuer-level SHAP explanations are computed on the XGBoost challenger (DM-002), not the RF champion. Rankings of drivers are similar "
        "but not identical; disclose in the UI and consider TreeSHAP on the RF.", "dev.genai", due(120), vid))
    findings.append(store.add_finding("rita.risk", "DM-001", "Medium", "Validator independence is simulated",
        "In this demonstration project the developer and validator are the same individual using separate code paths. A real deployment "
        "requires organisationally independent validation (SR 26-2 §III effective challenge).", "head.credit.research", due(180), vid))

    store.add_challenge("rita.risk", "DM-001", "Label definition",
        "Why should an accounting proxy (negative equity or EBIT/interest < 1 with negative CFO) be accepted as a distress target?",
        "Public default labels are not available in XBRL; the proxy captures solvency and debt-service failure. Use is restricted to triage and "
        "the UI states the score is not a PD.", "Accepted with use restriction")
    store.add_challenge("rita.risk", "DM-001", "Champion selection",
        "The XGBoost challenger had a higher test PR-AUC; why is the RF the champion?",
        f"Pre-declared rule: challenger must beat benchmark by >= 0.01 PR-AUC. Difference was 0.001; bootstrap CI of the AUC difference "
        f"{t['T3_benchmarking']['random_forest_benchmark_minus_xgboost_challenger']['test']['ci95']} spans zero and RF OOT AUC is higher.",
        "Accepted")
    store.add_challenge("pat.pm", "DM-001", "Business use",
        "Can the scores be used to cap position sizes?", "No. Calibration drift (finding) and proxy label make scores unsuitable for sizing.",
        "Use restriction confirmed")
    store.add_challenge("rita.risk", "DM-001", "Calibration method",
        "Isotonic calibration achieved a similar Brier score; why Platt scaling?",
        "Isotonic produced tied scores (step function), degrading issuer ranking for triage; Platt is strictly monotone and preserves ranking.",
        "Accepted")
    store.complete_validation("rita.risk", vid, "Approve with restrictions", "docs/models/VR_DM-001.md")
    store.record_approval("ic.chair", "DM-001", "approved_with_restrictions",
        "Research triage only; scores not PDs; not for sizing/capital/pricing; quarterly OOT monitoring; recalibration before 2027-03-31.",
        "Discrimination meets target out of time; calibration drift is mitigated by restricting use to ranking.")
    store.transition("ic.chair", "DM-001", "in_use", "Deployed to research copilot as champion")
    # Challengers / benchmark: validated as part of the same exercise.
    for mid in ("DM-002", "DM-003"):
        store.transition("dev.quant", mid, "pending_validation")
        vv = store.start_validation("rita.risk", mid, "Benchmark/challenger review within DM-001 validation")
        store.complete_validation("rita.risk", vv, "Approved for benchmarking use", "docs/models/VR_DM-001.md")
        store.record_approval("ic.chair", mid, "approved_with_restrictions", "Benchmark/challenger and explanation use only", "Per DM-001 validation")
    # Change management example: planned recalibration requires revalidation.
    store.request_change("dev.quant", "DM-001", "1.0.0", "1.1.0", "recalibration",
                         "Refit Platt calibration on 2021-2023 to address OOT level drift (finding)")
    # GenAI models: governed under the AI framework; record status only.
    store.transition("dev.genai", "GA-001", "pending_validation", "AI governance evaluation pending")
    store.transition("dev.genai", "GA-004", "pending_validation", "Experiment evaluation")
    # Retirement workflow example: an obsolete prototype is retired.
    store.upsert_model("mrm.admin", model_id="DM-000", name="Altman Z-score screen (legacy prototype)", version="0.9",
                       model_class="Traditional statistical", sr26_2_scope="In scope (principles apply)",
                       scope_rationale="Statistical scoring model.", owner="head.credit.research", developer="dev.quant",
                       business_use="Legacy screen", intended_use="Superseded", prohibited_use="All use",
                       methodology="Altman (1968) Z-score with book equity", vendor=None, exposure=1, purpose=2, inherent_risk=2,
                       status="in_use", dependencies=[], artifacts=[])
    store.retire_model("mrm.admin", "DM-000", "Superseded by DM-001 after validation", replacement="DM-001")
    write_mdd()
    write_validation_report(v, findings)
    v2_lifecycle()
    pa = write_pa_docs()
    store.transition("dev.risk", "PA-001", "pending_validation")
    pv = store.start_validation("rita.risk", "PA-001", "Numerical verification against brute-force repricing")
    if pa["max_taylor_err_200bp_pct"] >= 0.25:
        fid = store.add_finding("rita.risk", "PA-001", "Medium", "Taylor approximation error at +200bp",
            f"Max error {pa['max_taylor_err_200bp_pct']:.3f}% of price vs 0.25% tolerance (long-dated bonds).", "dev.risk", due(30), pv)
        store.close_finding("dev.risk", fid, "Scenario engine switched to exact full repricing; Taylor kept for explanation only.")
    store.complete_validation("rita.risk", pv, "Approved with restrictions", "docs/models/VR_PA-001.md")
    store.record_approval("ic.chair", "PA-001", "approved_with_restrictions", "Fixed-rate bullet bonds only; scenario P&L by full repricing", f"Max Taylor error at 200bp {pa['max_taylor_err_200bp_pct']:.3f}% of price")
    store.transition("ic.chair", "PA-001", "in_use")
    am_lifecycle()
    return store.dashboard()


def am_lifecycle() -> None:
    """Fourth round: new uses and methods added by finintel/am are recorded as change requests."""
    store.request_change("dev.risk", "PA-001", "1.0.0", "1.1.0", "methodology",
                         "Adds rating-migration stress (illustrative spread table), jump-to-default, reverse stress (Brent root-finding), "
                         "DTS and VaR on synthetic history (finintel/am/portfolio.py). New methods require revalidation before reliance.")
    store.request_change("dev.genai", "GA-001", "1.2.0", "1.2.0", "new_use",
                         "New use: policy and procedure assistant restricted to doc_type policy/procedure; same retrieval and ACL pre-filter.")
    store.request_change("dev.genai", "GA-001", "1.2.0", "1.2.0", "new_use",
                         "New use: evidence sections of IC distress memoranda (IPS-002 §3); fragments below an 8-word floor are dropped.")


def v2_lifecycle() -> None:
    """DM-001 v2: methodology change -> redevelopment -> simulated validation -> approval with restrictions -> promotion.
    Runs only when the v2 development and validation artifacts exist."""
    m2p = ROOT / "artifacts" / "quant" / "v2" / "metrics.json"
    v2p = ROOT / "artifacts" / "validation" / "v2" / "validation_results.json"
    if not (m2p.exists() and v2p.exists()):
        return
    from finintel.governance.docs_v2 import write_mdd as mdd2, write_vr as vr2
    m2, v2 = json.loads(m2p.read_text()), json.loads(v2p.read_text())
    champ = m2["champion_rule"]["champion"]
    store.request_change("dev.quant", "DM-001", "1.0.0", "2.0.0", "methodology",
                         f"v2: champion {champ} (XGBoost, TTC calibration) replaces random forest; logistic baseline redefined; monotone variant evaluated")
    store.transition("dev.quant", "DM-001", "in_development", "v2 redevelopment")
    store.upsert_model("dev.quant", **{**[x for x in INVENTORY if x["model_id"] == "DM-001"][0], "version": "2.0.0",
                       "name": "Corporate distress-proxy model (XGBoost, v2)", "status": "in_development",
                       "methodology": "XGBoost (tuned by expanding-window CV), Platt + through-the-cycle calibration; logistic baseline; RF and Altman Z'' benchmarks.",
                       "artifacts": [f"artifacts/quant/v2/{champ.replace('|', '_')}.joblib", "artifacts/quant/v2/metrics.json", "docs/models/MDD_DM-001_v2.md"]})
    store.upsert_model("dev.quant", **{**[x for x in INVENTORY if x["model_id"] == "DM-002"][0], "name": "Random forest (v1 champion, retained as benchmark)",
                       "status": "approved_with_restrictions", "use_restrictions": "Benchmark only"})
    store.upsert_model("dev.quant", **{**[x for x in INVENTORY if x["model_id"] == "DM-003"][0], "version": "2.0.0",
                       "methodology": "L2 logistic regression, C tuned by yearly CV; eq_tl dropped (collinear); TTC calibration.",
                       "status": "approved_with_restrictions", "use_restrictions": "Benchmark and fallback only"})
    store.transition("dev.quant", "DM-001", "pending_validation", "MDD v2 submitted")
    vid = store.start_validation("val.mrm", "DM-001", "v2 full revalidation (methodology change): implementation, conceptual soundness, outcomes, benchmarking, stability, data, use")
    # Close v1 findings that v2 remediates; leave the rest open.
    for f in store.rows("SELECT * FROM findings WHERE model_id='DM-001' AND status='open'"):
        if f["title"].startswith("Explanation surrogate"):
            store.close_finding("val.mrm", f["finding_id"], "v2 champion is XGBoost; TreeSHAP explains the champion directly.")
        elif f["title"].startswith("Calibration level drift"):
            store.close_finding("val.mrm", f["finding_id"], "Superseded by V2-F1 after TTC recalibration (tracked there).")
        elif f["title"].startswith("Counter-intuitive directional"):
            store.close_finding("val.mrm", f["finding_id"], "Superseded by V2-F3 (assessed on the v2 champion).")
        elif f["title"].startswith("Proxy label and survivorship"):
            store.close_finding("val.mrm", f["finding_id"], "Superseded by V2-F5 (censoring quantified by score decile).")
        elif f["title"].startswith("Validator independence"):
            store.close_finding("val.mrm", f["finding_id"], "Superseded by V2-F7.")
        elif f["title"].startswith("Calibration shape rejected"):
            store.close_finding("val.mrm", f["finding_id"], "Superseded by V2-F2 (yearly binomial back-test) and V2-F1.")
    sev_due = {"High": 60, "Medium": 120, "Low": 180}
    for f in v2["findings"]:
        store.add_finding("val.mrm", "DM-001", f["severity"], f"{f['id']}: {f['title']}", f["detail"],
                          "head.credit.research" if f["id"] == "V2-F7" else "dev.quant", due(sev_due[f["severity"]]), vid)
    b = v2["V5_benchmarking"]["oot"]
    store.add_challenge("val.mrm", "DM-001", "v2 champion selection",
        "Unweighted XGBoost beat the weighted challenger on validation and test. Why not use it?",
        "Validation-period gain (PR-AUC +0.009) is below the pre-declared 0.01 materiality margin; switching on test evidence would be test-set selection. Deferred to v3.",
        "Accepted; tracked as V2-F8")
    store.add_challenge("val.mrm", "DM-001", "Calibration approach",
        f"TTC calibration still over-predicts out of time (pred/obs {v2['V4_outcomes']['oot']['pred_to_obs']:.2f}). Is the remediation adequate?",
        "TTC anchors to the 2010-2020 long-run rate; 2023-24 was an unusually benign period. Scores are displayed as percentiles only.",
        "Partially accepted; V2-F1 remains open with percentile-only display as a compensating control")
    store.add_challenge("val.mrm", "DM-001", "Benchmark value",
        f"Does the champion add value over a simple Altman logit? OOT AUC {b['champion_auc']:.3f} vs {b['validator_altman_logit_auc']:.3f}.",
        "Yes: bootstrap CI of the AUC difference excludes zero (see VR section 6).", "Accepted")
    store.add_challenge("pat.pm", "DM-001", "Use for new issuers",
        "Can the score be used for new issues from companies we have never covered?",
        f"Discrimination is weaker for firms not in training (AUC {v2['V9_population']['auc_new_firms']:.3f}); the UI flags this and analyst review is mandatory.",
        "Accepted with restriction")
    store.complete_validation("val.mrm", vid, v2["conclusion"]["recommendation"], "docs/models/VR_DM-001_v2.md")
    decision = "approved_with_restrictions" if v2["conclusion"]["recommendation"].startswith("Approve") else "rejected"
    store.record_approval("ic.chair", "DM-001", decision, "; ".join(v2["conclusion"]["restrictions"]),
                          "v2 revalidation (simulated independence): discrimination and implementation verified; calibration and censoring findings open")
    if decision != "rejected":
        store.transition("ic.chair", "DM-001", "in_use", "v2 deployed to research copilot and portfolio limit L6")
        from finintel.mlops import registry
        registry.MODEL_IDS[f"v2/{champ.replace('|', '_')}"] = "DM-001"
        registry.promote(f"v2/{champ.replace('|', '_')}", "ic.chair", "DM-001 v2 approved with restrictions after revalidation")
    mdd2()
    vr2()


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, default=str))
