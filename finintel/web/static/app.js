// FinIntel AI single-page front end (vanilla JS; no build step).
const $ = (s) => document.querySelector(s);
const main = $("#main");
let USER = localStorage.getItem("fi_user") || "ana.analyst";
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
// Formatters are also passed directly to table(), which calls fmt(value, row): ignore a non-numeric 2nd argument.
// (Bug found by screenshot review: AUCs rendered as "1"/"0" because the row object was used as the digit count.)
const pct = (v, d) => (v == null ? "n/a" : (100 * v).toFixed(typeof d === "number" ? d : 1) + "%");
const num = (v, d) => (v == null ? "n/a" : Number(v).toFixed(typeof d === "number" ? d : 3));
const st = (s) => `<span class="st ${esc(s)}">${esc(s)}</span>`;

async function api(path, opts = {}) {
  const tok = localStorage.getItem("fi_token");  // token mode (FININTEL_AUTH=token): bearer token instead of X-User
  const auth = tok ? { Authorization: "Bearer " + tok } : { "X-User": USER };
  const r = await fetch(path, { ...opts, headers: { ...auth, "Content-Type": "application/json", ...(opts.headers || {}) } });
  if (r.status === 401 && (await fetch("/api/health").then((h) => h.json())).auth_mode === "token") {
    const t = prompt("This server uses token authentication. Paste your access token:");
    if (t) { localStorage.setItem("fi_token", t.trim()); location.reload(); }
  }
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
  <label>Generator <select id="gen"><option value="extractive">Extractive (deterministic, free)</option><option value="local_hf">Local Qwen2.5-0.5B (slow)</option></select></label>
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
  loading("model development v2");
  const d = await api("/api/quant/v2"); const v = d.validation || {}; const cr = d.champion_rule || {};
  const cand = Object.entries(d.candidates || {}).map(([k, r]) => ({ k, tauc: r.test.roc_auc, ci: r.test.roc_auc_ci95, tpr: r.test.pr_auc, ks: r.test.ks, br: r.test.brier, ece: r.test.ece, oauc: r.oot.roc_auc, ratio: r.oot.pred_to_obs }));
  const lk = d.leakage || {}; const t1 = lk.T1_permutation_distribution || {};
  main.innerHTML = `<h2>Quantitative Model Development — DM-001 v2 corporate distress-proxy model</h2>
  <div class="sub">Logistic baseline vs XGBoost challenger on <b>real</b> SEC XBRL financials with a <b>derived proxy label</b> (not observed default). Scores are relative rankings, <b>not probabilities of default</b>. Developer and validator roles are <b>simulated</b> by the same author.</div>
  <h3>Data provenance</h3><div class="card">${table(d.provenance || [], [["item", "Item"], ["type", "Type", (x) => `<b>${esc(x)}</b>`], ["source", "Source"], ["note", "Note"]])}</div>
  <h3>Champion selection (rule declared before results)</h3><div class="card"><code>${esc(cr.rule)}</code><br>XGBoost test PR-AUC ${num(cr.xgb_test_pr_auc)} vs logistic ${num(cr.lr_test_pr_auc)}; OOT AUC ${num(cr.xgb_oot_auc)} vs ${num(cr.lr_oot_auc)} → <b>${esc(cr.champion)}</b></div>
  <h3>Candidates (pit = point-in-time Platt, ttc = through-the-cycle)</h3><div class="card">${table(cand, [["k", "Model"], ["tauc", "Test AUC", num, "n"], ["ci", "95% CI", (x) => x ? `${num(x[0])}–${num(x[1])}` : "", "n"], ["tpr", "Test PR-AUC", num, "n"], ["ks", "KS", num, "n"], ["br", "Brier", (x) => num(x, 4), "n"], ["ece", "ECE", (x) => num(x, 4), "n"], ["oauc", "OOT AUC", num, "n"], ["ratio", "OOT pred/obs", (x) => num(x, 2), "n"]])}</div>
  ${(d.figures || []).map((f) => `<div class="card"><img src="/figures/${esc(f.split("/").pop())}" style="max-width:100%"></div>`).join("")}
  <div class="two"><div class="card"><h3>Leakage tests</h3><table>
    <tr><td>Permutation distribution (20)</td><td>mean ${num(t1.mean_auc)} [${num(t1.min)}–${num(t1.max)}] vs real ${num(lk.baseline_lr_test_auc)}</td><td>${st(t1.pass ? "pass" : "fail")}</td></tr>
    <tr><td>Positive control (t+1 feature)</td><td>${num(lk.T2_positive_control_leaked_feature_auc?.value)}</td><td>${st(lk.T2_positive_control_leaked_feature_auc?.detects_leakage ? "pass" : "fail")}</td></tr>
    <tr><td>Temporal ordering</td><td></td><td>${st(lk.T3_temporal_ordering?.pass ? "pass" : "fail")}</td></tr>
    <tr><td>Max univariate AUC</td><td>${esc(lk.T5_max_univariate_auc?.feature)} ${num(lk.T5_max_univariate_auc?.value)}</td><td>${st(lk.T5_max_univariate_auc?.pass ? "pass" : "fail")}</td></tr>
    <tr><td>Seen vs new firms AUC</td><td>${num(lk.T6_entity_overlap?.auc_seen_firms)} vs ${num(lk.T6_entity_overlap?.auc_new_firms)}</td><td></td></tr></table></div>
  <div class="card"><h3>Multicollinearity (VIF, training)</h3>${table(Object.entries(d.vif || {}).sort((a, b) => b[1] - a[1]).map(([f, x]) => ({ f, x })), [["f", "Feature"], ["x", "VIF", (x) => num(x, 2), "n"]])}
  <p class="muted">Highest Spearman pairs: ${(d.high_correlation_pairs || []).slice(0, 4).map((p) => `${esc(p.a)}/${esc(p.b)} ${num(p.spearman, 2)}`).join("; ")}</p></div></div>
  <h3>Validation v2 (simulated validator) — yearly back-test</h3><div class="card">${table(v.V4_outcomes?.yearly_backtest || [], [["fiscal_year", "FY"], ["n", "n", null, "n"], ["observed_events", "Observed", null, "n"], ["expected_events", "Expected", null, "n"], ["binomial_95_range", "95% range", (x) => x.join("–")], ["traffic_light", "Light", (x) => `<span class="st ${x === "green" ? "OK" : x === "amber" ? "WARNING" : "BREACH"}">${esc(x)}</span>`], ["auc", "AUC", num, "n"]])}
  <p class="muted">Censoring (share of firms that stop filing next year) by score decile 1→10: ${Object.values(v.V8_data_quality?.censoring_rate_by_score_decile_2021_2023 || {}).map((x) => pct(x, 1)).join(", ")}</p>
  <p><b>Recommendation:</b> ${esc(v.conclusion?.recommendation)} — ${esc(v.conclusion?.independence_note)}</p>
  ${table(v.findings || [], [["id", "ID"], ["severity", "Severity", st], ["title", "Finding"], ["detail", "Detail"]])}</div>`;
}

// ------------------------------------------------------------------ 4. Fine-tuning
function lossChart(log) {
  // Inline SVG of training loss (every step) and validation loss (every evaluation).
  const tr = log.filter((x) => x.train_loss != null), va = log.filter((x) => x.val_loss != null);
  if (!tr.length) return "<p class='muted'>No training log.</p>";
  const W = 640, H = 200, P = 30, maxS = Math.max(...log.map((x) => x.step)), maxL = Math.max(...tr.map((x) => x.train_loss), ...va.map((x) => x.val_loss));
  const X = (s) => P + (W - 2 * P) * s / maxS, Y = (l) => H - P - (H - 2 * P) * Math.log1p(l * 20) / Math.log1p(maxL * 20);
  const line = (pts, k, c) => `<polyline fill="none" stroke="${c}" stroke-width="1.6" points="${pts.map((x) => `${X(x.step).toFixed(1)},${Y(x[k]).toFixed(1)}`).join(" ")}"/>`;
  return `<svg viewBox="0 0 ${W} ${H}" style="width:100%;max-width:${W}px;background:#fff;border:1px solid #ddd">
    ${line(tr, "train_loss", "#5b8def")}${line(va, "val_loss", "#d9534f")}
    ${va.map((x) => `<circle cx="${X(x.step)}" cy="${Y(x.val_loss)}" r="2.5" fill="#d9534f"/>`).join("")}
    <text x="${P}" y="14" font-size="11">loss (log scale) — blue: train (per step), red: validation · x: optimizer step (0–${maxS})</text></svg>`;
}

async function finetune() {
  loading("fine-tuning results");
  const [d, v1] = await Promise.all([api("/api/finetune/v2"), api("/api/finetune/results")]);
  const R = d.results || {}, sys = R.systems || {}, card = d.dataset_card || {}, lora = d.runs?.lora_r16 || {};
  const mc = lora.model_card || {};
  const names = { base_minimal: "1 Base, minimal prompt", base_engineered: "2 Base, engineered prompt", base_fewshot: "3 Base, few-shot (3)", ft_lora: "4 LoRA fine-tuned", ft_qlora: "4b QLoRA fine-tuned" };
  const rowsFor = (split) => Object.entries(sys[split] || {}).sort().map(([k, x]) => ({ k: names[k] || k, ...x.metrics, p: x.metrics.item.precision, r: x.metrics.item.recall, f1: x.metrics.item.f1, f1all: x.metrics.item_all_fields.f1, spd: x.throughput.seconds_per_doc_batched, tok: x.throughput.mean_input_tokens }));
  const cols = [["k", "System"], ["schema_valid_rate", "Schema valid", pct, "n"], ["exact_match", "Exact match", pct, "n"], ["p", "Item P", num, "n"], ["r", "Item R", num, "n"], ["f1", "Item F1", num, "n"], ["f1all", "F1 all fields", num, "n"], ["extraction_accuracy", "Extraction acc.", num, "n"], ["groundedness", "Grounded", pct, "n"], ["hallucination_rate", "Halluc.", pct, "n"], ["false_risk_rate_on_negative_docs", "False risk on no-risk docs", pct, "n"], ["spd", "s/doc", (x) => num(x, 2), "n"], ["tok", "Prompt tokens", (x) => num(x, 0), "n"]];
  const rag = R.rag, bench = R.bench || {}, fg = R.forgetting || {}, dec = d.decision;
  main.innerHTML = `<h2>Fine-tuning Laboratory — structured financial-risk extraction (v2)</h2>
  <div class="sub">Qwen2.5-0.5B-Instruct (Apache-2.0) fine-tuned with LoRA / QLoRA (PEFT) on CPU. Training data are <b>synthetic</b>; the real-text test set is verbatim SEC 10-K excerpts annotated by one annotator (AI-assisted, pending human review) and used <b>only</b> for testing.</div>
  ${dec ? `<div class="card"><b>Decision:</b> ${esc(dec.decision)}<br><span class="muted">${esc(dec.rationale)}</span></div>` : ""}
  <div class="card"><h3>Try it — extract risks</h3><textarea id="xtext">Excerpt from a credit note on Ridgeview Logistics. Net debt to EBITDA at Ridgeview Logistics rose sharply to 4.9x in 2025 from 3.6x. The company opened 12 new depots. Variable-rate borrowings represented 46.0% of its total debt at the end of 2025.</textarea>
  <div class="row"><button id="xrun">Extract from text</button> <input id="xq" style="flex:1" value="American Airlines interest rate risks"> <button id="xrag">Retrieve + extract (RAG)</button></div>
  <div id="xout" class="muted">${d.extractor_available ? "Model loads on first request (~10 s)." : "Fine-tuned adapter not present on this server (run make finetune-v2)."}</div></div>
  <h3>Data</h3><div class="card">${table(Object.entries(card.splits || {}).map(([k, x]) => ({ k, ...x })), [["k", "Split"], ["docs", "Passages", null, "n"], ["items", "Risk items", null, "n"], ["docs_without_risk", "No-risk passages", null, "n"], ["mean_words", "Mean words", null, "n"]])}
  <p class="muted">Separation: ${esc(Object.values(card.separation || {}).join(" · "))}. De-duplication: ${esc(JSON.stringify(card.dedup || {}))}</p></div>
  <h3>Training (${esc(mc.version || "")}, ${esc(mc.method || "")})</h3><div class="card">${lossChart(lora.log || [])}
  <p>Trainable parameters ${(mc.trainable_params || 0).toLocaleString()} (${num(mc.trainable_pct, 2)}%), ${mc.optimizer_steps} steps, ${num((mc.train_seconds || 0) / 60, 1)} min on 4 CPU threads, peak RSS ${num((mc.peak_rss_mb || 0) / 1024, 1)} GB. Selected checkpoint ${esc(mc.selected_checkpoint)} (lowest validation loss ${num(mc.selected_val_loss, 4)}).</p></div>
  ${["test", "real_test", "train_sample"].filter((s) => sys[s]).map((s) => `<h3>${s === "test" ? "Synthetic test (unseen templates and issuers)" : s === "real_test" ? "Real SEC 10-K passages (domain shift)" : "Training sample (memorisation check)"}</h3><div class="card">${table(rowsFor(s), cols)}</div>`).join("") || "<div class='warnbox'>Evaluation not yet run.</div>"}
  ${rag ? `<h3>Fine-tuned model + RAG (real passages, analyst question → retrieval → extraction)</h3><div class="card">${kpis([["Item recall", num(rag.metrics.item_recall)], ["Precision vs annotated", num(rag.metrics.item_precision_vs_annotated)], ["Gold evidence retrieved", pct(rag.metrics.gold_evidence_retrieved_rate)], ["Ungrounded items dropped", rag.metrics.items_dropped_as_ungrounded], ["Retrieval s/query", num(rag.latency.retrieval_seconds_per_query, 2)], ["Extraction s/query", num(rag.latency.extraction_seconds_per_query, 2)]])}<p class="muted">${esc(rag.note)}</p></div>` : ""}
  ${Object.keys(bench).length ? `<h3>Inference benchmark</h3><div class="card">${table(Object.entries(bench).filter(([k]) => !k.startsWith("_")).map(([k, x]) => ({ k, ...x })), [["k", "Variant"], ["param_memory_mb", "Param MB", (x) => num(x, 0), "n"], ["latency_p50_s", "p50 s", (x) => num(x, 2), "n"], ["latency_p95_s", "p95 s", (x) => num(x, 2), "n"], ["output_tokens_per_second_batch1", "tok/s", (x) => num(x, 1), "n"], ["batched_seconds_per_doc", "Batched s/doc", (x) => num(x, 2), "n"], ["item_f1_on_subset", "Item F1", num, "n"]])}<p class="muted">${esc(bench._note)}</p></div>` : ""}
  ${fg.base ? `<h3>Catastrophic forgetting probe</h3><div class="card">${table(["base", "lora"].map((k) => ({ k, ...fg[k] })), [["k", "Model"], ["general_probe_accuracy", "General questions", pct, "n"], ["general_text_perplexity", "General-text perplexity", (x) => num(x, 2), "n"], ["answers_in_risk_schema", "Answers in risk JSON", null, "n"]])}<p class="muted">${esc(fg._note)}</p></div>` : ""}
  <details><summary>v1 experiment (single-risk, template data)</summary><div class="card">${v1.results ? table(Object.entries(v1.results).map(([k, x]) => ({ k, ...x })), [["k", "System"], ["json_valid_rate", "JSON valid", pct, "n"], ["macro_field_accuracy", "Macro field acc.", num, "n"], ["all_fields_exact", "All fields exact", num, "n"], ["seconds_per_example", "s/example", (x) => num(x, 2), "n"]]) : ""}</div></details>`;
  const show = (x) => {
    if (!x.available) return ($("#xout").innerHTML = `<div class="warnbox">${esc(x.reason)}</div>`);
    if (x.blocked) return ($("#xout").innerHTML = `<div class="warnbox">Request blocked (prompt-injection pattern); logged.</div>`);
    $("#xout").innerHTML = `${table(x.risks, [["category", "Category"], ["driver", "Driver"], ["direction", "Direction", st], ["severity", "Severity", st], ["values", "Values", (v) => esc((v || []).join(", "))], ["evidence", "Evidence (verified in source)"], ["source", "Src", null, "n"]])}
      ${x.rejected_ungrounded?.length ? `<div class="warnbox">${x.rejected_ungrounded.length} item(s) rejected: evidence or numbers not found in the source.</div>` : ""}
      ${x.sources ? `<p class="muted">Sources: ${x.sources.map((s) => `[${s.n}] ${esc(s.title)} ${esc(s.locator)}`).join("; ")}</p>` : ""}
      <p class="muted">${x.schema_valid === false ? "Schema errors: " + esc(x.schema_errors.join("; ")) + " · " : ""}latency ${num(x.latency_s, 2)} s</p>`;
  };
  $("#xrun").onclick = async () => { $("#xout").textContent = "Extracting…"; try { show(await api("/api/extract", { method: "POST", body: JSON.stringify({ text: $("#xtext").value }) })); } catch (e) { $("#xout").innerHTML = `<div class="warnbox">${esc(e.message)}</div>`; } };
  $("#xrag").onclick = async () => { $("#xout").textContent = "Retrieving and extracting…"; try { show(await api("/api/extract", { method: "POST", body: JSON.stringify({ question: $("#xq").value }) })); } catch (e) { $("#xout").innerHTML = `<div class="warnbox">${esc(e.message)}</div>`; } };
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
  <h3>SR 26-2 mapping (official section → implementation → gaps)</h3><div class="card">${table(map.mappings, [["id", "ID"], ["area", "Area"], ["quote", "Official text", (v) => `<i>“${esc(v)}”</i>`], ["regulatory_expectation", "Regulatory expectation"], ["implementation_choice", "Our choice (firm policy)"], ["app_functionality", "Where in the app"], ["gaps", "Gaps"]])}</div>`;
  main.querySelector("table").closest(".card").onclick = async (e) => {
    if (!e.target.dataset.m) return; e.preventDefault();
    const m = await api(`/api/mrm/models/${e.target.dataset.m}`);
    $("#mdetail").innerHTML = `<div class="card"><h3>${esc(m.model_id)} — ${esc(m.name)} v${esc(m.version)}</h3>
    <p><b>Intended use:</b> ${esc(m.intended_use)}<br><b>Prohibited use:</b> ${esc(m.prohibited_use)}<br><b>Restrictions:</b> ${esc(m.use_restrictions || "none")}<br><b>Scope rationale:</b> ${esc(m.scope_rationale)}<br><b>Exposure/Purpose/Inherent:</b> ${m.exposure}/${m.purpose}/${m.inherent_risk} → ${esc(m.materiality)} materiality, Tier ${m.tier}</p>
    <h3>Findings</h3>${table(m.findings, [["finding_id", "ID"], ["severity", "Sev", st], ["title", "Title"], ["owner", "Owner"], ["due_date", "Due"], ["status", "Status"], ["remediation", "Remediation"]])}
    <h3>Effective challenge</h3>${table(m.challenges, [["raised_by", "By"], ["topic", "Topic"], ["challenge", "Challenge"], ["response", "Response"], ["outcome", "Outcome"]])}
    <h3>Validations / approvals / changes</h3>${table(m.validations, [["validator", "Validator"], ["scope", "Scope"], ["conclusion", "Conclusion"], ["report_path", "Report"]])}${table(m.approvals, [["decision", "Decision"], ["approver", "Approver"], ["restrictions", "Restrictions"]])}${table(m.changes, [["from_version", "From"], ["to_version", "To"], ["change_type", "Type"], ["materiality", "Materiality"], ["revalidation_required", "Revalidate"], ["status", "Status"]])}
    ${m.model_id === "DM-001" ? `<div class="row"><button class="sec" data-doc="MDD_DM-001_v2.md">MDD v2</button><button class="sec" data-doc="VR_DM-001_v2.md">Validation report v2</button><button class="sec" data-doc="MDD_DM-001.md">MDD v1</button><button class="sec" data-doc="VR_DM-001.md">VR v1</button></div><div id="docview"></div>` : ""}
    ${m.model_id === "PA-001" ? `<div class="row"><button class="sec" data-doc="MDD_PA-001.md">Model development document</button><button class="sec" data-doc="VR_PA-001.md">Validation report</button></div><div id="docview"></div>` : ""}</div>`;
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
  main.innerHTML = `<h2>MLOps / LLMOps Monitoring</h2><div class="sub">Environment: ${esc(d.environment.name)} · auth ${esc(d.environment.auth_mode)} · runs fully locally, no cloud services</div>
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

// ------------------------------------------------------------------ Asset management (round 4): /api/am/*
const trig = (a) => (a || []).map((x) => `<div>• ${esc(x)}</div>`).join("");
async function workbench() {
  main.innerHTML = `<h2>Portfolio Manager Scenario</h2>
  <div class="sub">One workflow: identify deteriorating issuers → investigate evidence → quantify impact → generate the memorandum → review the models it relied on. Synthetic fund; human decision required.</div>
  <div class="card"><button id="run">Run scenario</button> <span class="muted">(~20 s; requires PM, IC or risk role)</span></div><div id="out"></div>`;
  $("#run").onclick = async () => {
    $("#out").innerHTML = "<p class='muted'>Running five steps…</p>";
    try {
      const r = await api("/api/am/demo");
      const [s1, s2, s3, s4, s5] = r.steps.map((s) => s.result);
      $("#out").innerHTML = `
      <div class="step card"><h3>1 · Deteriorating issuers (IPS-002 triggers)</h3>${kpis([["Holdings with triggers", s1.holdings_with_triggers], ["IC memo required", s1.ic_memo_required.join(", ")], ["NAV under review", pct(s3.weight_under_review, 2)]])}
        ${table(s1.top, [["ticker", "Ticker"], ["issuer", "Issuer"], ["weight", "Weight", (v) => pct(v, 2), "n"], ["n_triggers", "Triggers", null, "n"], ["triggers", "Why", trig]])}</div>
      <div class="step card"><h3>2 · Research evidence</h3>${table(s2.comparison.issuers, [["ticker", "Issuer"], ["liabilities_to_assets", "Liab./assets", pct, "n"], ["interest_coverage", "Int. cover", (v) => num(v, 2), "n"], ["operating_margin", "Op. margin", pct, "n"], ["cfo_to_liabilities", "CFO/liab.", pct, "n"], ["current_ratio", "Current", (v) => num(v, 2), "n"], ["revenue_growth", "Rev. growth", pct, "n"]])}
        <p class="muted">FY${s2.comparison.fiscal_year} SEC XBRL. n/a = tag not reported by the filer.</p>
        <b>${esc(s2.example_question)}</b><div class="answer">${esc(s2.example_answer)}</div>${s2.citations.map((c) => `<div class="cite"><b>[${c.n}]</b> ${esc(c.title)} — ${esc(c.locator)} (${esc(c.effective_date)})</div>`).join("")}</div>
      <div class="step card"><h3>3 · Portfolio impact</h3>${kpis([["2-notch downgrade P&L", usd(s3.migration_2_notches.pnl_musd)], ["% NAV", pct(s3.migration_2_notches.pnl_pct_nav, 2)], ["Jump-to-default loss", usd(s3.default.loss_musd)], ["% NAV", pct(s3.default.loss_pct_nav, 2)]])}
        ${table(s3.restrictions, [["rule", "Rule"], ["subject", "Subject"], ["value", "Value", (v) => num(v, 4), "n"], ["limit", "Limit", (v) => esc(v ?? "-"), "n"], ["status", "Status", st], ["source", "Source"]])}</div>
      <div class="step card"><h3>4 · Memorandum (draft, evidence-audited)</h3>${kpis([["Statements", s4.audit.statements], ["Cited", s4.audit.cited], ["Calculated", s4.audit.calculated], ["Removed (unsupported)", s4.audit.unsupported_removed], ["Sources", s4.citations]])}
        <details><summary>Show memorandum</summary><pre>${esc(r.memo_markdown)}</pre></details></div>
      <div class="step card"><h3>5 · Models relied on — validation status</h3>${table(s5, [["model_id", "Model"], ["name", "Name"], ["status", "Status", st], ["used_for", "Used for"], ["reliance", "Reliance"], ["concerns", "Concerns", trig]])}
        <div class="warnbox">${esc(r.human_decision_required)}</div></div>`;
    } catch (e) { $("#out").innerHTML = `<div class="warnbox">${esc(e.message)}</div>`; }
  };
}
async function research() {
  main.innerHTML = `<h2>Research Desk</h2><div class="sub">Cross-company comparison (public SEC data), analyst outlook changes, IPS-002 distress alerts, risk factors and IC memoranda.</div>
  <div class="card"><div class="row"><label>Compare <input type="text" id="tk" value="LUMN,AMC,AAL,XRX,F,GM"></label><button id="cmp">Compare</button></div><div id="cmpo"></div></div>
  <div class="two"><div class="card"><h3>Distress alerts (IPS-002)</h3><div id="al">Loading…</div></div><div class="card"><h3>Outlook changes (latest vs previous note)</h3><div id="ol">Loading…</div></div></div>
  <div class="card"><h3>Risk factors from 10-K</h3><div class="row"><input type="text" id="rft" value="LUMN" size="6"><button id="rf" class="sec">Extract</button><span class="muted">keyword tagging by default; the fine-tuned extractor is experimental</span></div><div id="rfo"></div></div>
  <div class="card"><h3>IC distress memorandum</h3><button id="memo">Draft for issuers with ≥ 2 triggers</button><div id="memoo"></div></div>`;
  const cmp = async () => {
    try {
      const r = await api("/api/am/research/compare?tickers=" + encodeURIComponent($("#tk").value));
      $("#cmpo").innerHTML = table(r.issuers, [["ticker", "Issuer"], ["sector", "Sector"], ["liabilities_to_assets", "Liab./assets", pct, "n"], ["interest_coverage", "Int. cover", (v) => num(v, 2), "n"], ["operating_margin", "Op. margin", pct, "n"], ["return_on_assets", "ROA", pct, "n"], ["cfo_to_liabilities", "CFO/liab.", pct, "n"], ["current_ratio", "Current", (v) => num(v, 2), "n"], ["revenue_growth", "Rev. growth", pct, "n"], ["dm001_percentile", "DM-001 pct", (v) => num(v, 0), "n"]]) + `<p class="muted">${esc(r.source)}</p>`;
    } catch (e) { $("#cmpo").innerHTML = `<div class="warnbox">${esc(e.message)}</div>`; }
  };
  $("#cmp").onclick = cmp; cmp();
  try { $("#al").innerHTML = table(await api("/api/am/research/alerts"), [["ticker", "Ticker"], ["weight", "Weight", (v) => pct(v, 2), "n"], ["n_triggers", "#", null, "n"], ["ic_memo_required", "IC memo", (v) => st(v ? "High" : "OK")], ["triggers", "Triggers", trig]]); } catch (e) { $("#al").innerHTML = esc(e.message); }
  try {
    const o = await api("/api/am/research/outlook");
    $("#ol").innerHTML = table(o.latest_changes, [["ticker", "Ticker"], ["previous", "Previous"], ["latest", "Latest"], ["change", "Change", (v) => st(v === "downgrade" ? "BREACH" : v === "upgrade" ? "OK" : "-")], ["latest_date", "Date"]]) + `<p class="muted">Persistence rate ${pct(o.persistence_rate)}. ${esc(o.method)}</p>`;
  } catch (e) { $("#ol").innerHTML = esc(e.message); }
  $("#rf").onclick = async () => {
    $("#rfo").innerHTML = "<p class='muted'>Retrieving…</p>";
    try { const r = await api("/api/am/research/risk-factors/" + encodeURIComponent($("#rft").value)); $("#rfo").innerHTML = `<p class="muted">${esc(r.method)}</p>` + table(r.risks, [["category", "Category"], ["evidence", "Evidence"], ["citation", "Source"]]); } catch (e) { $("#rfo").innerHTML = `<div class="warnbox">${esc(e.message)}</div>`; }
  };
  $("#memo").onclick = async () => {
    $("#memoo").innerHTML = "<p class='muted'>Drafting…</p>";
    try { const m = await api("/api/am/research/ic-memo", { method: "POST", body: "{}" }); $("#memoo").innerHTML = kpis([["Statements", m.audit.statements], ["Cited", m.audit.cited], ["Calculated", m.audit.calculated], ["Removed", m.audit.unsupported_removed], ["Seconds", m.seconds]]) + `<pre>${esc(m.markdown)}</pre>`; }
    catch (e) { $("#memoo").innerHTML = `<div class="warnbox">${esc(e.message)} (requires PM, IC or risk role)</div>`; }
  };
}
async function pmrisk() {
  loading("risk and compliance");
  const o = await api("/api/am/overview"), s = await api("/api/am/portfolio/stress");
  if (stale("pmrisk")) return;
  const ri = o.risk_indicators, cq = o.credit_quality, ex = o.exposures;
  const sectors = Object.keys(ex.active_sector_weights).map((k) => ({ sector: k, fund: ex.sector_weights[k] || 0, bench: ex.benchmark_sector_weights[k] || 0, active: ex.active_sector_weights[k] }));
  main.innerHTML = `<h2>Portfolio Risk &amp; Compliance</h2><div class="sub">${esc(o.fund.name)} · ${esc(o.fund.label)}</div>
  ${kpis([["NAV", "$" + num(ri.nav_musd, 1) + "m"], ["Mod. duration", num(ri.modified_duration, 2)], ["DV01", "$" + Math.round(ri.dv01_usd).toLocaleString()], ["Avg rating", esc(cq.average_rating)], ["Sub-IG", pct(ri.high_yield_weight)], ["Spread", num(ri.weighted_spread_bp, 0) + "bp"], ["DTS", num(ri.dts_bp_years, 0)], ["VaR95 1m (illus.)", "$" + num(ri.var95_1m_parametric_musd, 2) + "m"], ["Distress-flag weight", pct(ri.distress_flag_weight)], ["Effective issuers", num(ex.concentration.effective_number_of_issuers, 1)]])}
  <div class="card"><h3>Restriction monitoring (IPS-001)</h3>${table(o.restrictions, [["rule", "Rule"], ["subject", "Subject"], ["value", "Value", (v) => num(v, 4), "n"], ["limit", "Limit", (v) => esc(v ?? "-"), "n"], ["warning_level", "Warning", (v) => esc(v ?? "-"), "n"], ["status", "Status", st], ["source", "Source"]])}</div>
  <div class="two"><div class="card"><h3>Sector weights vs benchmark</h3>${table(sectors, [["sector", "Sector"], ["fund", "Fund", pct, "n"], ["bench", "Benchmark", pct, "n"], ["active", "Active", pct, "n"]])}<p class="muted">Sector active share ${pct(ex.sector_active_share)}</p></div>
  <div class="card"><h3>Credit quality</h3>${table(Object.entries(cq.by_rating).map(([k, v]) => ({ r: k, w: v })), [["r", "Rating"], ["w", "Weight", pct, "n"], ["w", "", (v) => `<div class="barbg"><div class="bar" style="width:${Math.round(400 * v)}%"></div></div>`]])}<p class="muted">${esc(cq.rating_scale)}</p></div></div>
  <div class="card"><h3>Stress tests</h3>${table(s.scenarios, [["description", "Scenario"], ["pnl_musd", "P&L $m", (v) => num(v, 2), "n"], ["pnl_pct_nav", "% NAV", (v) => pct(v, 2), "n"], ["ips003_status", "IPS-003", (v) => (v ? st(v) : "-")]])}
    ${kpis([["Migration (2 notches, flagged)", pct(s.migration.pnl_pct_nav, 2)], ["Jump-to-default (40% rec.)", pct(s.default.loss_pct_nav, 2)], ["Reverse stress: spread for −10% NAV", num(s.reverse.uniform_spread_widening_bp, 0) + "bp"]])}
    <p class="muted">${esc(s.migration.assumption)} Passive breaches after migration: ${esc(JSON.stringify(s.migration.passive_breaches_after))}</p></div>
  <div class="card"><h3>Pre-trade check</h3><div class="row"><select id="side"><option>BUY</option><option>SELL</option></select><input type="text" id="ptk" value="CCL" size="6"><label>Face $m <input type="text" id="pf" value="5" size="4"></label><label>Price <input type="text" id="pp" value="100.8" size="5"></label><button id="chk">Check</button></div><div id="pto"></div></div>
  <div class="card"><h3>Quantitative model integration (DM-001)</h3><p class="muted">Model ${esc(o.quant.model.model_id)} status ${st(o.quant.model.status)} · ${esc(o.quant.use)}</p>${table(o.quant.positions.slice(0, 10), [["ticker", "Ticker"], ["internal_rating", "Rating"], ["weight", "Weight", (v) => pct(v, 2), "n"], ["dm001_status", "Status"], ["dm001_percentile", "Percentile", (v) => num(v, 0), "n"], ["distress_flag", "Flag", (v) => st(v ? "WARNING" : "OK")]])}</div>`;
  $("#chk").onclick = async () => {
    try {
      const r = await api("/api/am/portfolio/pretrade", { method: "POST", body: JSON.stringify({ trades: [{ trade_id: "UI1", side: $("#side").value, ticker: $("#ptk").value, face_musd: +$("#pf").value, price: +$("#pp").value }] }) });
      $("#pto").innerHTML = table(r, [["trade_id", "Trade"], ["side", "Side"], ["ticker", "Ticker"], ["status", "Status", (v) => st(v === "PASS" ? "OK" : v === "REVIEW" ? "WARNING" : "BREACH") + " " + esc(v)], ["rules", "Rules", (v) => esc((v || []).join(", "))], ["new_warnings", "New warnings", (v) => esc((v || []).join(", "))]]);
    } catch (e) { $("#pto").innerHTML = `<div class="warnbox">${esc(e.message)} (requires PM, compliance or risk role)</div>`; }
  };
}
async function opscenter() {
  main.innerHTML = `<h2>Operations Center</h2><div class="sub">Policy assistant, exception register, policy-to-system reconciliation, document classification, automated reporting and workflow summary.</div>
  <div class="card"><h3>Policy &amp; procedure assistant</h3><textarea id="pq">What happens if a limit is breached because of a rating downgrade?</textarea><button id="pa">Ask</button><div id="pao"></div></div>
  <div class="card"><h3>Exception register</h3><div id="ex">Loading…</div></div>
  <div class="two"><div class="card"><h3>Policy (IPS-001) vs monitoring system</h3><div id="rc">Loading…</div></div><div class="card"><h3>Weekly workflow summary</h3><div id="wf">Loading…</div></div></div>
  <div class="card"><h3>Document classification (leave-one-document-out)</h3><div id="cl">Loading…</div></div>
  <div class="card"><h3>Automated monthly risk report</h3><button id="rp" class="sec">Prepare report</button><div id="rpo"></div></div>`;
  $("#pa").onclick = async () => {
    try { const r = await api("/api/am/ops/policy", { method: "POST", body: JSON.stringify({ question: $("#pq").value }) }); $("#pao").innerHTML = `<div class="answer">${esc(r.answer)}</div>` + (r.citations || []).filter((c) => (r.cited_sources || []).includes(c.n)).map((c) => `<div class="cite"><b>[${c.n}]</b> ${esc(c.title)} — ${esc(c.locator)} v${c.version}</div>`).join(""); }
    catch (e) { $("#pao").innerHTML = `<div class="warnbox">${esc(e.message)}</div>`; }
  };
  try { const r = await api("/api/am/ops/exceptions"); $("#ex").innerHTML = table(r.items, [["severity", "Severity", st], ["type", "Type"], ["count", "Count", null, "n"], ["owner", "Owner"], ["due", "Due"], ["rule", "Rule"], ["detail", "Detail"]]); } catch (e) { $("#ex").innerHTML = `<span class="muted">${esc(e.message)}</span>`; }
  try { const r = await api("/api/am/ops/reconciliation"); $("#rc").innerHTML = `<p class="muted">Extraction field accuracy ${pct(r.extraction.field_accuracy)} (${r.extraction.fields_correct}/${r.extraction.fields_expected})</p>` + table(r.reconciliation, [["rule", "Rule"], ["policy", "Policy", (v) => esc(v ?? "-")], ["system", "System", (v) => esc(Array.isArray(v) ? v.join(", ") : v ?? "-")], ["status", "Status", (v) => st(v === "MATCH" ? "OK" : "WARNING") + " " + esc(v)]]); } catch (e) { $("#rc").innerHTML = esc(e.message); }
  try { const r = await api("/api/am/ops/workflow"); $("#wf").innerHTML = r.summary.map((x) => `<div>• ${esc(x)}</div>`).join("") + `<p class="muted">${esc(r.method)}</p>`; } catch (e) { $("#wf").innerHTML = esc(e.message); }
  try { const r = await api("/api/am/ops/classification"); $("#cl").innerHTML = kpis([["Documents", r.n_documents], ["Majority baseline", pct(r.majority_baseline_accuracy)], ["TF-IDF + LR accuracy", pct(r.tfidf_logreg.accuracy)], ["TF-IDF + LR macro-F1", num(r.tfidf_logreg.macro_f1, 3)], ["Embedding centroid accuracy", pct(r.embedding_centroid_bge_small.accuracy)]]) + `<p class="muted">${esc(r.note)}</p>`; } catch (e) { $("#cl").innerHTML = esc(e.message); }
  $("#rp").onclick = async () => { try { $("#rpo").innerHTML = `<pre>${esc(await api("/api/am/ops/report"))}</pre>`; } catch (e) { $("#rpo").innerHTML = `<div class="warnbox">${esc(e.message)} (requires risk, PM, IC or compliance)</div>`; } };
}
async function bizcase() {
  loading("business case");
  const r = await api("/api/am/business-case");
  if (stale("bizcase")) return;
  main.innerHTML = `<h2>Business Case</h2><div class="warnbox">${esc(r.caveat)}</div>
  ${kpis(Object.entries(r.hours_saved_per_month_by_function).map(([k, v]) => [k + " hours/month", v]).concat([["Total hours/month", r.hours_saved_per_month_total]]))}
  <div class="card">${table(r.workflows, [["id", "ID"], ["function", "Function"], ["name", "Workflow"], ["manual_minutes_assumed", "Manual min (assumed)", null, "n"], ["review_minutes_assumed", "Review min (assumed)", null, "n"], ["automated_runtime_seconds_measured", "Runtime s (measured)", null, "n"], ["time_saved_minutes_per_unit", "Saved min/unit", null, "n"], ["hours_saved_per_month", "Hours/month", null, "n"], ["accuracy", "Accuracy (measured)", (v) => Object.entries(v || {}).map(([k, x]) => `${esc(k)}: ${typeof x.value === "number" ? num(x.value, 3) : esc(x.value)}`).join("<br>")], ["oversight", "Human oversight"], ["controls", "Controls", (v) => esc((v || []).join(", "))]])}</div>`;
}

let CUR = null; // current section: async pages must not render after the user navigated away (race found in screenshot review)
const stale = (name) => CUR !== name;
const usd = (v, d = 2) => (v == null ? "n/a" : (v < 0 ? "-$" : "$") + Math.abs(v).toFixed(d) + "m");
const SECTIONS = { copilot, portfolio, quant, finetune, mrm, aigov, mlops, ops, workbench, research, pmrisk, opscenter, bizcase };
async function show(s) {
  CUR = s;
  document.querySelectorAll("nav a").forEach((a) => a.classList.toggle("active", a.dataset.s === s));
  try { await SECTIONS[s](); } catch (e) { if (!stale(s)) fail(e); } // a section left mid-load must not write into the next one
  location.hash = s;
}
$("#nav").onclick = (e) => { if (e.target.dataset.s) show(e.target.dataset.s); };
(async () => {
  const me = await api("/api/me");
  $("#user").innerHTML = Object.entries(me.demo_users).map(([u, r]) => `<option value="${u}" ${u === USER ? "selected" : ""}>${u} (${r.join(", ")})</option>`).join("");
  $("#user").onchange = (e) => { USER = e.target.value; localStorage.setItem("fi_user", USER); show(location.hash.slice(1) || "copilot"); };
  $("#envbadge").textContent = "LOCAL · DEMO AUTH";
  show(location.hash.slice(1) || "copilot");
})();
