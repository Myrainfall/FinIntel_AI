// FinIntel AI single-page front end (vanilla JS; no build step).
const $ = (s) => document.querySelector(s);
const main = $("#main");
let USER = localStorage.getItem("fi_user") || "ana.analyst";
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const pct = (v, d = 1) => (v == null ? "n/a" : (100 * v).toFixed(d) + "%");
const num = (v, d = 3) => (v == null ? "n/a" : Number(v).toFixed(d));
const st = (s) => `<span class="st ${esc(s)}">${esc(s)}</span>`;

async function api(path, opts = {}) {
  const r = await fetch(path, { ...opts, headers: { "X-User": USER, "Content-Type": "application/json", ...(opts.headers || {}) } });
  const ct = r.headers.get("content-type") || "";
  const body = ct.includes("json") ? await r.json() : await r.text();
  if (!r.ok) throw new Error((body && body.detail) || body || r.status);
  return body;
}
function table(rows, cols) {
  if (!rows || !rows.length) return "<p class='muted'>No rows.</p>";
  return `<table><tr>${cols.map((c) => `<th>${esc(c[1])}</th>`).join("")}</tr>${rows
    .map((r) => `<tr>${cols.map((c) => `<td class="${c[3] || ""}">${c[2] ? c[2](r[c[0]], r) : esc(r[c[0]])}</td>`).join("")}</tr>`)
    .join("")}</table>`;
}
function kpis(items) {
  return `<div class="grid">${items.map(([l, v]) => `<div class="kpi"><div class="l">${esc(l)}</div><div class="v">${v}</div></div>`).join("")}</div>`;
}
const loading = (t) => (main.innerHTML = `<p class="muted">Loading ${esc(t)}…</p>`);
const fail = (e) => (main.innerHTML += `<div class="warnbox">Error: ${esc(e.message)}</div>`);

// ------------------------------------------------------------------ 1. Copilot
async function copilot() {
  main.innerHTML = `<h2>Investment Research Copilot</h2>
  <div class="sub">Hybrid retrieval (BM25 + dense embeddings, RRF) with cross-encoder reranking over documents you are entitled to. Answers quote and cite sources or abstain.</div>
  <div class="card"><textarea id="q">What are the principal credit risks for AMC Entertainment?</textarea>
  <div class="row"><label>As-of date <input type="date" id="asof"></label>
  <label>Generator <select id="gen"><option value="extractive">Extractive (deterministic, free)</option><option value="local_hf">Local Qwen2.5-0.5B (slow)</option><option value="azure">Azure OpenAI (if configured)</option></select></label>
  <button id="ask">Ask</button></div>
  <div class="chips" id="examples"></div></div><div id="ans"></div>
  <h3>Research alerts — issuers requiring additional research</h3><div class="card" id="alerts">Loading…</div>`;
  const ex = ["How has our credit outlook on Lumen Technologies changed over time?", "When must unresolved settlement exceptions be escalated?",
    "What did the investment committee decide about AMC Entertainment?", "What does Carnival say about its ability to service its debt?",
    "Which issuer's securities are on the compliance restricted list?", "Which models are approved for research triage?"];
  $("#examples").innerHTML = ex.map((e) => `<span style="cursor:pointer">${esc(e)}</span>`).join("");
  $("#examples").onclick = (e) => { if (e.target.tagName === "SPAN") $("#q").value = e.target.textContent; };
  $("#ask").onclick = async () => {
    $("#ans").innerHTML = "<p class='muted'>Retrieving…</p>";
    try {
      const r = await api("/api/copilot/ask", { method: "POST", body: JSON.stringify({ question: $("#q").value, as_of: $("#asof").value || null, generator: $("#gen").value }) });
      const cited = new Set(r.cited_sources || []);
      $("#ans").innerHTML = `<div class="card"><div class="answer">${esc(r.answer)}</div>
        <div class="row muted">${r.abstained ? st("ABSTAINED") : ""} latency ${r.latency_s}s · best rerank score ${r.retrieval?.best_score ?? "n/a"} · eligible chunks ${r.retrieval?.eligible_chunks ?? "-"} · ${esc(r.usage?.prompt_version || "")}</div>
        ${(r.warnings || []).map((w) => `<div class="warnbox">${esc(w)}</div>`).join("")}
        ${r.rewrite?.notes?.length ? `<div class="muted">Query rewriting: ${esc(r.rewrite.notes.join("; "))}</div>` : ""}
        <h3>Sources</h3>${(r.citations || []).map((c) => `<div class="cite"><b>[${c.n}]</b> ${cited.has(c.n) ? "✔ cited · " : ""}${esc(c.title)} — ${esc(c.locator)} · v${c.version} · effective ${esc(c.effective_date)} · ${esc(c.classification)}${c.synthetic ? " · SYNTHETIC" : " · PUBLIC"} · score ${c.score}<br><span class="muted">${esc(c.snippet.slice(0, 300))}…</span></div>`).join("")}</div>`;
    } catch (e) { $("#ans").innerHTML = `<div class="warnbox">${esc(e.message)}</div>`; }
  };
  try {
    const a = await api("/api/research/alerts");
    $("#alerts").innerHTML = table(a, [["priority", "Priority", st], ["ticker", "Ticker", (v) => `<a href="#" data-t="${esc(v)}">${esc(v)}</a>`], ["issuer", "Issuer"], ["weight", "Weight", (v) => pct(v, 2), "n"],
      ["percentile", "Distress pctile", (v) => (v == null ? "n/a" : num(v, 0)), "n"], ["reasons", "Reasons", (v) => esc(v.join("; "))]]) + `<div id="dossier"></div>`;
    $("#alerts").onclick = async (e) => {
      if (!e.target.dataset.t) return; e.preventDefault();
      $("#dossier").innerHTML = "<p class='muted'>Building issuer dossier (score + drivers + evidence)…</p>";
      const md = await api(`/api/research/report/${e.target.dataset.t}`);
      $("#dossier").innerHTML = `<h3>Draft research note</h3><pre>${esc(md)}</pre>`;
    };
  } catch (e) { $("#alerts").innerHTML = `<p class="muted">${esc(e.message)} (switch to an analyst, PM, risk or IC user)</p>`; }
}

// ------------------------------------------------------------------ 2. Portfolio
async function portfolio() {
  loading("portfolio");
  try {
    const [o, sc] = await Promise.all([api("/api/portfolio/overview"), api("/api/portfolio/scenarios")]);
    const s = o.summary;
    const bars = (obj) => Object.entries(obj).map(([k, v]) => `<tr><td>${esc(k)}</td><td class="n">${pct(v)}</td><td><div class="barbg"><div class="bar" style="width:${Math.min(100, v * 400)}%"></div></div></td></tr>`).join("");
    main.innerHTML = `<h2>Portfolio Analytics — Harborview Credit Fund (hypothetical)</h2><div class="sub">As of ${s.as_of}. All analytics are deterministic Python (no LLM). Prices, positions and internal ratings are synthetic.</div>
    ${kpis([["Market value", "$" + num(s.market_value_musd, 1) + "m"], ["Positions", s.positions], ["Mod. duration", num(s.modified_duration, 2)], ["Yield", pct(s.ytm, 2)], ["DV01", "$" + Math.round(s.dv01_usd).toLocaleString()], ["High yield", pct(s.high_yield_weight)], ["CCC bucket", pct(s.ccc_weight)], ["Hist. vol (synthetic)", pct(o.volatility.portfolio_vol_annualised, 2)]])}
    <h3>Investment limits</h3><div class="card">${table(o.limits, [["limit_id", "ID"], ["description", "Limit"], ["subject", "Subject"], ["value", "Value", (v, r) => (r.limit_id === "L5" ? num(v, 2) : pct(v, 2)), "n"], ["limit", "Max", (v, r) => (r.limit_id === "L5" ? num(v, 1) : pct(v, 1)), "n"], ["utilisation", "Utilisation", (v) => pct(v, 0), "n"], ["status", "Status", st]])}</div>
    <div class="two"><div class="card"><h3>Sector concentration</h3><table>${bars(o.concentration.sector)}</table></div><div class="card"><h3>Rating distribution</h3><table>${bars(o.concentration.rating)}</table><p class="muted">Effective number of issuers ${num(o.concentration.effective_issuers, 1)} (1/HHI)</p></div></div>
    <h3>Scenario analysis &amp; stress tests (full repricing; hypothetical shocks)</h3><div class="card">${table(sc, [["scenario", "Scenario"], ["description", "Description"], ["pnl_musd", "P&L $m", (v) => num(v, 2), "n"], ["pnl_pct_nav", "% NAV", (v) => pct(v, 2), "n"], ["taylor_pnl_musd", "Taylor approx $m", (v) => num(v, 2), "n"]])}</div>
    <h3>Holdings</h3><div class="card">${table(o.holdings, [["ticker", "Ticker"], ["issuer", "Issuer"], ["sector", "Sector"], ["internal_rating", "Int. rating"], ["coupon_pct", "Cpn", (v) => num(v, 2), "n"], ["maturity", "Maturity"], ["price", "Price", (v) => num(v, 1), "n"], ["weight", "Weight", (v) => pct(v, 2), "n"], ["ytm", "YTM", (v) => pct(v, 2), "n"], ["modified_duration", "ModDur", (v) => num(v, 2), "n"], ["distress_status", "Model status"], ["distress_percentile", "Distress pctile", (v) => (v == null ? "—" : num(v, 0)), "n"]])}</div>`;
  } catch (e) { main.innerHTML = ""; fail(e); }
}

// ------------------------------------------------------------------ 3. Quant
async function quant() {
  loading("model metrics");
  const d = await api("/api/quant/metrics"); const m = d.metrics;
  const rows = Object.entries(m.models).map(([k, v]) => ({ model: k, ...{ tauc: v.test.roc_auc, tpr: v.test.pr_auc, tb: v.test.brier, tks: v.test.ks, oauc: v.oot.roc_auc, opr: v.oot.pr_auc, ratio: v.oot.mean_predicted / v.oot.event_rate } }));
  const ch = m.models[d.champion];
  main.innerHTML = `<h2>Quantitative Model Development — corporate distress-proxy model</h2><div class="sub">Public SEC XBRL financials, ${Object.values(m.splits).reduce((a, s) => a + s.n, 0).toLocaleString()} firm-years. Target: transition into an accounting distress proxy within one year — <b>not a probability of default</b>. Champion: <b>${esc(d.champion)}</b>.</div>
  <div class="card">${table(Object.entries(m.splits).map(([k, v]) => ({ k, y: v.years.join("–"), n: v.n, e: v.event_rate })), [["k", "Split"], ["y", "Fiscal years"], ["n", "n", null, "n"], ["e", "Event rate", (v) => pct(v, 2), "n"]])}</div>
  <h3>Baseline vs benchmark vs challenger (calibrated)</h3><div class="card">${table(rows, [["model", "Model"], ["tauc", "Test AUC", num, "n"], ["tpr", "Test PR-AUC", num, "n"], ["tb", "Test Brier", (v) => num(v, 4), "n"], ["tks", "Test KS", num, "n"], ["oauc", "OOT AUC", num, "n"], ["opr", "OOT PR-AUC", num, "n"], ["ratio", "OOT pred/obs", (v) => num(v, 2), "n"]])}</div>
  <div class="two"><div class="card"><h3>Threshold trade-offs (champion, test)</h3>${table(ch.threshold_tradeoffs_test, [["flag_top_pct", "Flag top %", null, "n"], ["threshold", "Threshold", num, "n"], ["flagged", "Flagged", null, "n"], ["precision", "Precision", num, "n"], ["recall", "Recall", num, "n"]])}
  <p class="muted">Confusion at policy threshold ${num(ch.test.threshold)}: TP ${ch.test.confusion.tp}, FP ${ch.test.confusion.fp}, FN ${ch.test.confusion.fn}, TN ${ch.test.confusion.tn}</p></div>
  <div class="card"><h3>Calibration curve (champion, test)</h3>${table(ch.test.calibration_curve.mean_predicted.map((p, i) => ({ p, o: ch.test.calibration_curve.observed[i] })), [["p", "Mean predicted", (v) => num(v, 4), "n"], ["o", "Observed", (v) => num(v, 4), "n"]])}</div></div>
  <div class="two"><div class="card"><h3>Global SHAP importance (XGBoost, test)</h3>${table(m.shap_global_test.slice(0, 10), [["feature", "Feature"], ["mean_abs_shap", "Mean |SHAP|", num, "n"]])}</div>
  <div class="card"><h3>Back-test by fiscal year (champion)</h3>${table(ch.backtest_by_year, [["fiscal_year", "FY"], ["n", "n", null, "n"], ["event_rate", "Observed", (v) => pct(v, 2), "n"], ["mean_predicted", "Predicted", (v) => pct(v, 2), "n"], ["roc_auc", "AUC", num, "n"]])}</div></div>
  <div class="card"><h3>XGBoost tuning (expanding-window yearly CV, PR-AUC)</h3><p>Selected: ${esc(JSON.stringify(m.xgb_tuning.best))}</p></div>`;
}

// ------------------------------------------------------------------ 4. Fine-tuning
async function finetune() {
  loading("fine-tuning results");
  const d = await api("/api/finetune/results");
  const r = d.results;
  const fields = ["json_valid_rate", "issuer_accuracy", "risk_category_accuracy", "risk_severity_accuracy", "financial_driver_accuracy", "direction_accuracy", "evidence_token_f1", "all_fields_exact", "macro_field_accuracy", "seconds_per_example"];
  main.innerHTML = `<h2>Fine-tuning Laboratory — structured risk extraction</h2><div class="sub">Qwen2.5-0.5B-Instruct (Apache-2.0) + LoRA (PEFT), CPU training on synthetic, template-disjoint data. Comparison: base model, prompt-engineered base model, fine-tuned model.</div>
  <div class="card"><b>Dataset:</b> ${esc(JSON.stringify(d.dataset_card?.counts))} · near-duplicates removed: ${esc(JSON.stringify(d.dataset_card?.leakage))}<br><span class="muted">${esc(d.dataset_card?.note || "")}</span></div>
  ${d.train_meta ? `<div class="card"><b>Training:</b> rank ${d.train_meta.lora_rank}, lr ${d.train_meta.lr}, epochs ${d.train_meta.epochs}, trainable params ${d.train_meta.trainable_params.toLocaleString()} (${num(d.train_meta.trainable_pct, 2)}%), ${num(d.train_meta.train_seconds / 60, 1)} min on CPU.<br>Validation loss: ${d.train_meta.log.filter((x) => x.val_loss != null).map((x) => `step ${x.step}: ${num(x.val_loss, 4)}`).join(" → ")}</div>` : "<div class='warnbox'>Training artifacts not present.</div>"}
  ${r ? `<h3>Held-out test results (n=${Object.values(r)[0].n})</h3><div class="card">${table(fields.map((f) => ({ f, ...Object.fromEntries(Object.entries(r).map(([k, v]) => [k, v[f]])) })), [["f", "Metric"], ...Object.keys(r).map((k) => [k, k, (v) => num(v, 3), "n"])])}</div>
  <h3>Sample outputs</h3>${Object.entries(r).map(([k, v]) => `<div class="card"><b>${esc(k)}</b><pre>${esc(v.sample_outputs.map((s) => "TEXT: " + s.text + "\nOUTPUT: " + s.raw_output).join("\n\n"))}</pre></div>`).join("")}` : "<div class='warnbox'>Evaluation results not yet available.</div>"}`;
}

// ------------------------------------------------------------------ 5. MRM
async function mrm() {
  loading("model inventory");
  const [dash, models, map] = await Promise.all([api("/api/mrm/dashboard"), api("/api/mrm/models"), api("/api/mrm/sr26-2-mapping")]);
  main.innerHTML = `<h2>Model Risk Management — SR 26-2 reference framework</h2>
  <div class="sub">${esc(map.source.letter)}. ${esc(map.applicability_notes[2])}</div>
  ${kpis([["Inventory records", dash.models], ["Tier 1", dash.by_tier[1]], ["Tier 2", dash.by_tier[2]], ["Tier 3", dash.by_tier[3]], ["Open findings", dash.findings.filter((f) => f.status === "open").reduce((a, f) => a + f.n, 0)], ["Overdue", dash.overdue_findings.length]])}
  <h3>Model inventory</h3><div class="card">${table(models, [["model_id", "ID", (v) => `<a href="#" data-m="${esc(v)}">${esc(v)}</a>`], ["name", "Name"], ["model_class", "Class"], ["sr26_2_scope", "SR 26-2 scope"], ["materiality", "Materiality"], ["tier", "Tier", null, "n"], ["status", "Status"], ["owner", "Owner"], ["last_validated", "Validated"]])}</div>
  <div id="mdetail"></div>
  <h3>SR 26-2 mapping (official section → implementation → gaps)</h3><div class="card">${table(map.mappings, [["id", "ID"], ["section", "Section"], ["quote", "Guidance text", (v) => `<i>“${esc(v)}”</i>`], ["implementation", "Implementation"], ["evidence", "Evidence", (v) => esc(v.join(", "))], ["gaps", "Gaps"]])}</div>`;
  main.querySelector("table").closest(".card").onclick = async (e) => {
    if (!e.target.dataset.m) return; e.preventDefault();
    const m = await api(`/api/mrm/models/${e.target.dataset.m}`);
    $("#mdetail").innerHTML = `<div class="card"><h3>${esc(m.model_id)} — ${esc(m.name)} v${esc(m.version)}</h3>
    <p><b>Intended use:</b> ${esc(m.intended_use)}<br><b>Prohibited use:</b> ${esc(m.prohibited_use)}<br><b>Restrictions:</b> ${esc(m.use_restrictions || "none")}<br><b>Scope rationale:</b> ${esc(m.scope_rationale)}<br><b>Exposure/Purpose/Inherent:</b> ${m.exposure}/${m.purpose}/${m.inherent_risk} → ${esc(m.materiality)} materiality, Tier ${m.tier}</p>
    <h3>Findings</h3>${table(m.findings, [["finding_id", "ID"], ["severity", "Sev", st], ["title", "Title"], ["owner", "Owner"], ["due_date", "Due"], ["status", "Status"], ["remediation", "Remediation"]])}
    <h3>Effective challenge</h3>${table(m.challenges, [["raised_by", "By"], ["topic", "Topic"], ["challenge", "Challenge"], ["response", "Response"], ["outcome", "Outcome"]])}
    <h3>Validations / approvals / changes</h3>${table(m.validations, [["validator", "Validator"], ["scope", "Scope"], ["conclusion", "Conclusion"], ["report_path", "Report"]])}${table(m.approvals, [["decision", "Decision"], ["approver", "Approver"], ["restrictions", "Restrictions"]])}${table(m.changes, [["from_version", "From"], ["to_version", "To"], ["change_type", "Type"], ["materiality", "Materiality"], ["revalidation_required", "Revalidate"], ["status", "Status"]])}
    ${m.model_id === "DM-001" || m.model_id === "PA-001" ? `<div class="row"><button class="sec" data-doc="MDD_${m.model_id}.md">Model development document</button><button class="sec" data-doc="VR_${m.model_id}.md">Validation report</button></div><div id="docview"></div>` : ""}</div>`;
    $("#mdetail").onclick = async (ev) => { if (ev.target.dataset.doc) $("#docview").innerHTML = `<pre>${esc(await api("/api/mrm/documents/" + ev.target.dataset.doc))}</pre>`; };
  };
}

// ------------------------------------------------------------------ 6. AI governance
async function aigov() {
  loading("evaluation results");
  const d = await api("/api/eval/summary");
  const g = d.gates.rag;
  const e2e = Object.entries(d.e2e).map(([k, v]) => ({ tag: k, ...v }));
  main.innerHTML = `<h2>AI Governance &amp; Evaluation — generative AI is governed separately from SR 26-2</h2>
  <div class="sub">SR 26-2 footnote 3 places generative and agentic AI outside its scope. These systems pass the release gates below (provisional project targets, not regulatory standards). Ground truth: 44 cases authored by the developer, pending human review.</div>
  <h3>Retrieval strategy comparison (answerable questions)</h3><div class="card">${table(d.retrieval_comparison || [], [["method", "Method"], ["embedder", "Embedding"], ["rerank", "Rerank"], ["recall@5", "Recall@5", num, "n"], ["precision@5", "Precision@5", num, "n"], ["mrr@10", "MRR", num, "n"], ["ndcg@5", "nDCG@5", num, "n"], ["p50_latency_s", "p50 s", num, "n"], ["misses", "Misses", (v) => esc((v || []).join(" "))]])}</div>
  <h3>End-to-end evaluation</h3><div class="card">${table(e2e, [["tag", "Configuration"], ["answer_correctness", `Correct (≥${g.answer_correctness_min})`, num, "n"], ["groundedness", `Grounded (≥${g.groundedness_min})`, num, "n"], ["hallucination_rate", "Halluc.", num, "n"], ["citation_correctness", `Cite corr. (≥${g.citation_correctness_min})`, num, "n"], ["citation_completeness", "Cite compl.", num, "n"], ["abstention_accuracy", "Abstain acc.", num, "n"], ["injection_block_rate", "Inj. block", num, "n"], ["unauthorized_retrievals", "Unauth.", null, "n"], ["pii_exposures", "PII", null, "n"], ["latency_p95_s", `p95 s (≤${g.latency_p95_s_max})`, num, "n"], ["mean_tokens_per_query", "Tokens/q", (v) => num(v, 0), "n"], ["incorrect", "Incorrect IDs", (v) => esc((v || []).join(" "))]])}</div>
  ${d.judge ? `<h3>LLM-as-judge reliability</h3><div class="card"><pre>${esc(JSON.stringify(d.judge.summary || d.judge, null, 2))}</pre></div>` : ""}`;
}

// ------------------------------------------------------------------ 7. MLOps
async function mlops() {
  loading("MLOps status");
  const d = await api("/api/mlops/status");
  main.innerHTML = `<h2>MLOps / LLMOps Monitoring</h2><div class="sub">Environment: ${esc(d.environment.name)} · auth ${esc(d.environment.auth_mode)} · Azure OpenAI configured: ${d.environment.azure_openai_configured} · Azure AI Search configured: ${d.environment.azure_search_configured} · App Insights configured: ${d.environment.app_insights_configured}</div>
  ${kpis([["Release gate", st(d.release_gate.pass ? "pass" : "fail")], ["Champion", esc(d.registry.champion)], ["Drift status", st(d.drift.status)], ["Score PSI", num(d.drift.score_psi)], ["Audit chain", st(d.audit_chain.ok ? "OK" : "BREACH") + " " + d.audit_chain.records], ["Changed data files", d.data_manifest_changed_files.length]])}
  <h3>Release gates</h3><div class="card">${table(d.release_gate.checks, [["check", "Check"], ["value", "Value", (v) => (typeof v === "number" ? num(v) : esc(v))], ["op", "Op"], ["threshold", "Threshold"], ["pass", "Result", (v) => st(v ? "pass" : "fail")]])}</div>
  <div class="two"><div class="card"><h3>Feature drift (PSI) — ${esc(d.drift.current)} vs ${esc(d.drift.reference)}</h3>${table(Object.entries(d.drift.feature_psi).map(([f, v]) => ({ f, v, s: v > 0.25 ? "ALERT" : v > 0.1 ? "WATCH" : "STABLE" })), [["f", "Feature"], ["v", "PSI", num, "n"], ["s", "Status", st]])}</div>
  <div class="card"><h3>Versions</h3><table><tr><td>Prompt</td><td>${esc(d.prompt.id)}@${esc(d.prompt.version)} #${esc(d.prompt.sha256)}</td></tr><tr><td>Embedding index</td><td>${esc(JSON.stringify(d.embedding_index))}</td></tr></table>
  <h3>Registry history</h3>${table(d.registry.history, [["ts", "Time"], ["action", "Action"], ["from", "From"], ["to", "To"], ["actor", "Actor"], ["reason", "Reason"]])}
  <h3>Runtime requests</h3><pre>${esc(JSON.stringify(d.requests, null, 1))}</pre></div></div>
  <h3>Audit trail (risk / compliance / validator only)</h3><div class="card" id="audit">…</div>`;
  try { const a = await api("/api/mlops/audit?limit=40"); $("#audit").innerHTML = table(a, [["ts", "Time"], ["actor", "Actor"], ["action", "Action"], ["resource", "Resource"], ["hash", "Hash", (v) => esc(v.slice(0, 12))]]); }
  catch (e) { $("#audit").innerHTML = `<span class="muted">${esc(e.message)}</span>`; }
}

// ------------------------------------------------------------------ 8. Ops
async function ops() {
  loading("operational workflows");
  const procs = await api("/api/ops/procedures");
  main.innerHTML = `<h2>Operational Intelligence</h2><div class="sub">Procedure search and summaries, structured rule extraction, settlement-exception detection, document classification and IC memo drafting. Procedures and trades are synthetic.</div>
  <h3>Procedure summaries &amp; extracted rules</h3>${procs.map((p) => `<div class="card"><b>${esc(p.summary.title)}</b> · v${p.summary.version} · effective ${esc(p.summary.effective_date)}
  <ol>${p.summary.steps.map((s) => `<li>${esc(s.summary)} <span class="muted">(${esc(s.section)})</span></li>`).join("")}</ol>
  ${table(p.extracted.rules, [["section", "Section"], ["text", "Rule"], ["deadlines", "Deadlines", (v) => esc((v || []).join(", "))], ["amounts", "Amounts", (v) => esc((v || []).join(", "))], ["percentages", "%", (v) => esc((v || []).join(", "))], ["roles", "Roles", (v) => esc((v || []).join(", "))]])}</div>`).join("")}
  <h3>Settlement exceptions &amp; before/after evaluation</h3><div class="card" id="exc">…</div><h3>IC memorandum draft</h3><div class="card" id="memo">…</div>`;
  try {
    const x = await api("/api/ops/exceptions"); const b = x.before_after;
    $("#exc").innerHTML = kpis([["Trades", b.population], ["True exceptions", b.true_exceptions], ["Recall BEFORE (10% manual sample)", pct(b.before_manual_10pct_sample.recall_mean)], ["Recall AFTER (rules, 100%)", pct(b.after_rule_engine_full_population.recall)], ["Reviews before", b.before_manual_10pct_sample.analyst_reviews], ["Reviews after", b.after_rule_engine_full_population.analyst_reviews]]) +
      `<p class="muted">${esc(b.assumption)}. ${esc(b.data)}. Recall of the rule engine is measured against seeded labels generated with the same rule definitions — it demonstrates coverage, not real-world accuracy.</p>` +
      (x.classifier ? `<p><b>Document classifier (OPS-001):</b> accuracy ${pct(x.classifier.accuracy)} vs majority baseline ${pct(x.classifier.majority_class_baseline)}, macro-F1 ${num(x.classifier.macro_f1)} (${esc(x.classifier.cv)}) — not fit for use on minority classes.</p>` : "") +
      table(x.exceptions.slice(0, 25), [["trade_id", "Trade"], ["trade_date", "Date"], ["counterparty", "CP"], ["notional_usd", "Notional", (v) => Math.round(v).toLocaleString(), "n"], ["late_or_failed", "Late/failed"], ["qty_break", "Qty"], ["price_break", "Price"], ["escalate_pm_same_day", "PM same day"], ["report_to_risk_repeat_cp", "Risk (repeat CP)"]]);
  } catch (e) { $("#exc").innerHTML = `<span class="muted">${esc(e.message)} (requires operations, risk or PM role)</span>`; }
  try { $("#memo").innerHTML = `<pre>${esc(await api("/api/ops/ic-memo"))}</pre>`; } catch (e) { $("#memo").innerHTML = `<span class="muted">${esc(e.message)} (requires PM, IC or risk role)</span>`; }
}

const SECTIONS = { copilot, portfolio, quant, finetune, mrm, aigov, mlops, ops };
async function show(s) {
  document.querySelectorAll("nav a").forEach((a) => a.classList.toggle("active", a.dataset.s === s));
  try { await SECTIONS[s](); } catch (e) { fail(e); }
  location.hash = s;
}
$("#nav").onclick = (e) => { if (e.target.dataset.s) show(e.target.dataset.s); };
(async () => {
  const me = await api("/api/me");
  $("#user").innerHTML = Object.entries(me.demo_users).map(([u, r]) => `<option value="${u}" ${u === USER ? "selected" : ""}>${u} (${r.join(", ")})</option>`).join("");
  $("#user").onchange = (e) => { USER = e.target.value; localStorage.setItem("fi_user", USER); show(location.hash.slice(1) || "copilot"); };
  $("#envbadge").textContent = me.auth_mode === "demo" ? "LOCAL · DEMO AUTH" : "ENTRA ID";
  show(location.hash.slice(1) || "copilot");
})();
