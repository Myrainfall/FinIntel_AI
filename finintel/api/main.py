"""FinIntel AI — unified FastAPI application (single integrated app, eight sections).

Run locally:  uvicorn finintel.api.main:app --port 8000   then open http://localhost:8000

Authentication: demo mode only — the caller picks a demo user via the X-User header (local use).
A production deployment would put a real identity provider (OIDC/SAML SSO) in front of the app and
map its group/role claims onto the same role names used by `require()`.
"""
from __future__ import annotations

import json
import os
import time
from functools import lru_cache
from pathlib import Path

import yaml
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from finintel import audit
from finintel.governance import store
from finintel.mlops import monitoring, registry
from finintel.mlops.versioning import verify_manifest
from finintel.portfolio import analytics as pa
from finintel.rag.security import DEMO_USERS, ROLES, User

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "finintel" / "web" / "static"
# Authentication (security review, round 5).
#   demo  (default for `make run` on 127.0.0.1): the caller picks a demo user with the X-User header. Anyone who can
#          reach the port can claim any role, so demo mode must never be exposed beyond localhost.
#   token (default in the Docker image): `Authorization: Bearer <token>`; tokens are stored only as SHA-256 hashes in
#          FININTEL_TOKENS_FILE ({"<sha256>": "<demo user id>"}; create with scripts/make_token.py). Fails closed:
#          the app refuses to start in token mode without a readable, non-empty tokens file.
AUTH_MODE = os.environ.get("FININTEL_AUTH", "demo")
if AUTH_MODE not in ("demo", "token"):
    raise RuntimeError(f"FININTEL_AUTH must be 'demo' or 'token', not {AUTH_MODE!r}")


def _load_tokens() -> dict[str, str]:
    path = os.environ.get("FININTEL_TOKENS_FILE", "")
    try:
        tokens = json.loads(Path(path).read_text()) if path else {}
    except (OSError, ValueError) as e:
        raise RuntimeError(f"cannot read FININTEL_TOKENS_FILE: {e}") from e
    if not tokens or any(u not in DEMO_USERS for u in tokens.values()):
        raise RuntimeError("token mode needs FININTEL_TOKENS_FILE mapping sha256(token) -> a known user id")
    return tokens


TOKENS = _load_tokens() if AUTH_MODE == "token" else {}

app = FastAPI(title="FinIntel AI", version="0.4.0",
              description="Investment research, portfolio analytics, model risk management and AI governance platform "
                          "for a fictional asset manager. Synthetic + public data only.")


@app.middleware("http")
async def timing(request: Request, call_next):
    t0 = time.time()
    try:
        resp = await call_next(request)
    except Exception:
        monitoring.record_request(request.url.path, 500, time.time() - t0)
        raise
    monitoring.record_request(request.url.path, resp.status_code, time.time() - t0)
    resp.headers["X-Response-Time"] = f"{time.time() - t0:.3f}"
    return resp


def current_user(x_user: str | None = Header(default=None), authorization: str | None = Header(default=None)) -> User:
    if AUTH_MODE == "token":
        import hashlib
        import hmac
        tok = (authorization or "").removeprefix("Bearer ").strip()
        digest = hashlib.sha256(tok.encode()).hexdigest() if tok else ""
        uid = next((u for h, u in TOKENS.items() if hmac.compare_digest(h, digest)), None)
        if uid is None:
            raise HTTPException(401, "missing or invalid bearer token", headers={"WWW-Authenticate": "Bearer"})
        return DEMO_USERS[uid]
    u = DEMO_USERS.get(x_user or "ana.analyst")
    if u is None:
        raise HTTPException(401, "unknown demo user")
    return u


def require(*roles: str):
    def dep(user: User = Depends(current_user)) -> User:
        if not set(user.roles) & set(roles):
            audit.log_event(user.user_id, "authz.denied", ",".join(roles), {})
            raise HTTPException(403, f"requires one of roles {roles}")
        return user
    return dep


READ_PORTFOLIO = ("analyst", "portfolio_manager", "risk", "investment_committee", "compliance")
MRM_WRITE = ("risk", "model_validator", "investment_committee")


def _json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


@app.on_event("startup")
def startup() -> None:
    if not store.DB.exists():  # governance DB is rebuilt deterministically from evidence artifacts
        from finintel.governance.seed import run
        run()


# ------------------------------------------------------------------ shell
@app.get("/", include_in_schema=False)
def index():
    return FileResponse(WEB / "index.html")


app.mount("/static", StaticFiles(directory=WEB), name="static")


@app.get("/api/health")
def health():
    return {"status": "ok", "auth_mode": AUTH_MODE, "version": app.version}


@app.get("/api/me")
def me(user: User = Depends(current_user)):
    users = {k: v.roles for k, v in DEMO_USERS.items()} if AUTH_MODE == "demo" else {user.user_id: user.roles}
    return {"user_id": user.user_id, "roles": user.roles, "demo_users": users, "role_descriptions": ROLES, "auth_mode": AUTH_MODE}


# ------------------------------------------------------------------ 1. Investment Research Copilot
class AskBody(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    as_of: str | None = None
    generator: str = "extractive"
    method: str = "hybrid"
    rerank: bool = True


@app.post("/api/copilot/ask")
def copilot_ask(body: AskBody, user: User = Depends(current_user)):
    from finintel.rag.pipeline import RAGConfig, answer
    if body.generator not in ("extractive", "local_hf"):
        raise HTTPException(400, "unknown generator")
    try:
        return answer(body.question, user, RAGConfig(generator=body.generator, method=body.method, rerank=body.rerank), as_of=body.as_of)
    except RuntimeError as e:
        raise HTTPException(503, str(e))


@app.get("/api/research/alerts")
def research_alerts(user: User = Depends(require(*READ_PORTFOLIO))):
    from finintel.research import research_alerts as ra
    return ra()


@app.get("/api/research/dossier/{ticker}")
def dossier(ticker: str, user: User = Depends(require(*READ_PORTFOLIO))):
    from finintel.research import issuer_dossier
    try:
        return issuer_dossier(ticker.upper(), user)
    except KeyError:
        raise HTTPException(404, "issuer not in portfolio")


@app.get("/api/research/report/{ticker}", response_class=PlainTextResponse)
def research_report(ticker: str, user: User = Depends(require(*READ_PORTFOLIO))):
    from finintel.ops.workflows import research_report_markdown
    from finintel.research import issuer_dossier
    md = research_report_markdown(issuer_dossier(ticker.upper(), user))
    audit.log_event(user.user_id, "ops.draft_research_report", ticker.upper(), {})
    return md


# ------------------------------------------------------------------ 2. Portfolio analytics
@app.get("/api/portfolio/overview")
def portfolio_overview(user: User = Depends(require(*READ_PORTFOLIO))):
    from finintel.research import distress_tickers, holding_scores
    scores = holding_scores()
    h = pa.holdings()
    cols = ["position_id", "ticker", "issuer", "sector", "internal_rating", "coupon_pct", "maturity", "face_musd", "price",
            "market_value_musd", "weight", "ytm", "modified_duration", "convexity", "dv01_usd"]
    smap = {s["ticker"]: s for s in scores}
    holdings = [{**r, "distress_status": smap[r["ticker"]]["status"], "distress_score": smap[r["ticker"]]["score"],
                 "distress_percentile": smap[r["ticker"]]["percentile"]} for r in h[cols].to_dict(orient="records")]
    return {"summary": pa.summary(), "concentration": pa.concentration(), "limits": pa.check_limits(distress_tickers(scores)),
            "holdings": holdings, "volatility": pa.historical_vol()}


@app.get("/api/portfolio/scenarios")
def portfolio_scenarios(user: User = Depends(require(*READ_PORTFOLIO))):
    return pa.all_scenarios()


# ------------------------------------------------------------------ 3. Quant model development
@app.get("/api/quant/metrics")
def quant_metrics(user: User = Depends(current_user)):
    m = _json(ROOT / "artifacts" / "quant" / "metrics.json")
    return {"metrics": m, "champion": registry.champion(), "registry_history": registry.history()}


@app.get("/api/quant/v2")
def quant_v2(user: User = Depends(current_user)):
    """DM-001 v2 development analysis, candidate metrics and the (simulated) independent validation."""
    a = _json(ROOT / "artifacts" / "quant" / "v2" / "analysis.json") or {}
    m = _json(ROOT / "artifacts" / "quant" / "v2" / "metrics.json") or {}
    v = _json(ROOT / "artifacts" / "validation" / "v2" / "validation_results.json") or {}
    slim = {k: {s: {x: r[s][x] for x in ("roc_auc", "roc_auc_ci95", "pr_auc", "ks", "brier", "ece", "pred_to_obs")} for s in ("validation", "test", "oot")}
            for k, r in m.get("models", {}).items()}
    return {"provenance": a.get("provenance"), "eda_by_year": a.get("eda", {}).get("by_year"), "leakage": a.get("leakage"),
            "vif": a.get("correlation", {}).get("vif"), "high_correlation_pairs": a.get("correlation", {}).get("high_correlation_pairs"),
            "imbalance": a.get("imbalance"), "missingness": a.get("missingness", {}).get("by_field"),
            "champion_rule": m.get("champion_rule"), "candidates": slim, "tuning_best": {k: v_["best"] for k, v_ in m.get("tuning", {}).items()},
            "shap": m.get("shap", {}).get("global"), "figures": m.get("figures", []), "validation": v}


app.mount("/figures", StaticFiles(directory=ROOT / "docs" / "models" / "figures", check_dir=False), name="figures")


@app.get("/api/quant/score/{ticker}")
def quant_score(ticker: str, user: User = Depends(require(*READ_PORTFOLIO))):
    from finintel.quant.predict import score_issuer
    h = pa.holdings()
    row = h[h.ticker == ticker.upper()]
    if row.empty:
        raise HTTPException(404, "issuer not in portfolio")
    return score_issuer(int(row.iloc[0].cik))


# ------------------------------------------------------------------ 4. Fine-tuning laboratory
@app.get("/api/finetune/results")
def finetune_results(user: User = Depends(current_user)):
    d = ROOT / "artifacts" / "finetune"
    return {"dataset_card": _json(ROOT / "data" / "finetune" / "dataset_card.json"), "train_meta": _json(d / "train_meta.json"),
            "results": _json(d / "results.json")}


@app.get("/api/finetune/v2")
def finetune_v2(user: User = Depends(current_user)):
    """v2 experiment: dataset card, training runs (loss curves), evaluation of the five systems."""
    d = ROOT / "artifacts" / "finetune" / "v2"
    runs = {}
    for run in ("lora_r16", "qlora_r16"):
        log = d / run / "train_log.jsonl"
        runs[run] = {"model_card": _json(d / run / "model_card.json"),
                     "log": [json.loads(l) for l in log.read_text().splitlines()] if log.exists() else []}
    from finintel.finetune import extractor
    return {"dataset_card": _json(ROOT / "data" / "finetune_v2" / "dataset_card.json"), "runs": runs,
            "results": _json(d / "results_v2.json"), "decision": _json(d / "decision.json"),
            "extractor_available": extractor.available()}


class ExtractBody(BaseModel):
    text: str | None = Field(default=None, max_length=4000)
    question: str | None = Field(default=None, max_length=500)


@app.post("/api/extract")
def extract_risks(body: ExtractBody, user: User = Depends(current_user)):
    """Structured risk extraction with the fine-tuned model. `text`: extract from pasted text.
    `question`: retrieve entitlement-filtered passages first (fine-tuned model + RAG)."""
    from finintel.finetune import extractor
    if body.question:
        return extractor.extract_rag(body.question, user)
    if not body.text:
        raise HTTPException(422, "provide text or question")
    res = extractor.extract(body.text)
    audit.log_event(user.user_id, "extract.text", "finetune", {"chars": len(body.text), "items": len(res.get("risks", []))})
    return res


# ------------------------------------------------------------------ 5. Model risk management
@app.get("/api/mrm/dashboard")
def mrm_dashboard(user: User = Depends(current_user)):
    return store.dashboard()


@app.get("/api/mrm/models")
def mrm_models(user: User = Depends(current_user)):
    return store.list_models()


@app.get("/api/mrm/models/{model_id}")
def mrm_model(model_id: str, user: User = Depends(current_user)):
    m = store.get_model(model_id)
    if not m:
        raise HTTPException(404)
    q = lambda t: store.rows(f"SELECT * FROM {t} WHERE model_id=? ORDER BY 1", (model_id,))  # noqa: E731  # nosec B608: t is one of five literals below
    return {**m, "validations": q("validations"), "findings": q("findings"), "challenges": q("challenges"),
            "changes": q("changes"), "approvals": q("approvals")}


class TransitionBody(BaseModel):
    new_status: str
    note: str = ""


@app.post("/api/mrm/models/{model_id}/transition")
def mrm_transition(model_id: str, body: TransitionBody, user: User = Depends(require(*MRM_WRITE))):
    try:
        return store.transition(user.user_id, model_id, body.new_status, body.note)
    except (ValueError, KeyError) as e:
        raise HTTPException(400, str(e))


class ChallengeBody(BaseModel):
    topic: str
    challenge: str
    response: str = ""
    outcome: str = "Open"


@app.post("/api/mrm/models/{model_id}/challenge")
def mrm_challenge(model_id: str, body: ChallengeBody, user: User = Depends(require(*MRM_WRITE))):
    return {"challenge_id": store.add_challenge(user.user_id, model_id, body.topic, body.challenge, body.response, body.outcome)}


@app.get("/api/mrm/sr26-2-mapping")
def sr_mapping(user: User = Depends(current_user)):
    return yaml.safe_load((ROOT / "finintel" / "governance" / "sr26_2_mapping.yaml").read_text())


@app.get("/api/mrm/validation")
def validation_results(user: User = Depends(current_user)):
    return _json(ROOT / "artifacts" / "validation" / "validation_results.json")


@app.get("/api/mrm/documents/{name}", response_class=PlainTextResponse)
def model_document(name: str, user: User = Depends(current_user)):
    p = (ROOT / "docs" / "models" / name).resolve()
    if p.parent != (ROOT / "docs" / "models").resolve() or not p.exists():  # path traversal guard
        raise HTTPException(404)
    return p.read_text()


# ------------------------------------------------------------------ 6. AI governance & evaluation
@app.get("/api/eval/summary")
def eval_summary(user: User = Depends(current_user)):
    e = ROOT / "artifacts" / "eval"
    out = {"retrieval_comparison": _json(e / "retrieval_comparison.json"), "judge": _json(e / "judge_eval.json"),
           "e2e": {}}
    for p in sorted(e.glob("rag_e2e_*.json")):
        out["e2e"][p.stem.replace("rag_e2e_", "")] = json.loads(p.read_text())["summary"]
    out["gates"] = yaml.safe_load((ROOT / "config" / "release_gates.yaml").read_text())
    return out


# ------------------------------------------------------------------ 7. MLOps monitoring
@lru_cache(maxsize=1)
def _drift_cached():
    return monitoring.feature_drift()


@app.get("/api/mlops/status")
def mlops_status(user: User = Depends(current_user)):
    from finintel.llm.providers import load_prompt
    from finintel.rag.index import get_index
    return {"release_gate": monitoring.release_gate(), "drift": _drift_cached(), "requests": monitoring.request_metrics(),
            "registry": {"champion": registry.champion(), "history": registry.history()},
            "data_manifest_changed_files": verify_manifest(),
            "prompt": {k: v for k, v in load_prompt("rag_answer").items() if k in ("id", "version", "sha256")},
            "embedding_index": get_index("bge").version, "audit_chain": audit.verify_chain(),
            "environment": {"name": os.environ.get("FININTEL_ENV", "local"), "auth_mode": AUTH_MODE}}


@app.get("/api/mlops/audit")
def audit_events(limit: int = 100, user: User = Depends(require("risk", "compliance", "model_validator"))):
    return audit.read_events(limit)


class RegistryBody(BaseModel):
    model: str | None = None
    reason: str


@app.post("/api/mlops/registry/promote")
def registry_promote(body: RegistryBody, user: User = Depends(require("risk", "investment_committee"))):
    try:
        return registry.promote(body.model, user.user_id, body.reason)
    except (PermissionError, FileNotFoundError, KeyError) as e:
        raise HTTPException(400, str(e))


@app.post("/api/mlops/registry/rollback")
def registry_rollback(body: RegistryBody, user: User = Depends(require("risk", "investment_committee"))):
    try:
        return registry.rollback(user.user_id, body.reason)
    except RuntimeError as e:
        raise HTTPException(400, str(e))


# ------------------------------------------------------------------ 8. Operational intelligence
@app.get("/api/ops/procedures")
def ops_procedures(user: User = Depends(current_user)):
    from finintel.ops.workflows import extract_rules, procedure_summary
    ids = ["op-001", "op-002", "op-003", "op-004", "op-005"]
    return [{"summary": procedure_summary(i), "extracted": extract_rules(i)} for i in ids]


@app.get("/api/ops/exceptions")
def ops_exceptions(user: User = Depends(require("operations", "risk", "portfolio_manager"))):
    import pandas as pd
    from finintel.ops.workflows import OPS, before_after_evaluation, detect_exceptions, make_settlements
    df = pd.read_csv(OPS / "settlements_synthetic.csv") if (OPS / "settlements_synthetic.csv").exists() else make_settlements()
    det = detect_exceptions(df)
    exc = det[det.is_exception]
    cols = ["trade_id", "trade_date", "counterparty", "notional_usd", "late_or_failed", "qty_break", "price_break",
            "escalate_pm_same_day", "report_to_risk_repeat_cp"]
    return {"exceptions": exc[cols].head(200).to_dict(orient="records"), "count": int(len(exc)),
            "before_after": before_after_evaluation(), "classifier": _json(ROOT / "artifacts" / "ops" / "classifier_eval.json")}


@app.get("/api/ops/ic-memo", response_class=PlainTextResponse)
def ops_ic_memo(user: User = Depends(require("portfolio_manager", "investment_committee", "risk"))):
    from finintel.ops.workflows import ic_memo_markdown
    from finintel.research import distress_tickers, research_alerts
    md = ic_memo_markdown(research_alerts(), pa.check_limits(distress_tickers()))
    audit.log_event(user.user_id, "ops.draft_ic_memo", "ic-memo", {})
    return md


@app.exception_handler(PermissionError)
def perm_handler(request: Request, exc: PermissionError):
    return JSONResponse(status_code=403, content={"detail": str(exc)})


# ------------------------------------------------------------------ 9. Asset management (research / portfolio / operations)
from finintel.api.am_routes import router as am_router  # noqa: E402  (imported last: it uses require/current_user above)

app.include_router(am_router)
