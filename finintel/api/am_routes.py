"""Asset-management endpoints (/api/am/*): research, portfolio management, operations, business case, demo.

Same demo authentication and role checks as the rest of the API. Two information-security rules specific
to this layer: compliance-list membership is disclosed only to the compliance role, and the document
classifier's per-document errors (which name restricted documents) are returned only to compliance/risk.
"""
from __future__ import annotations

import json

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from finintel import audit
from finintel.api.main import READ_PORTFOLIO, current_user, require
from finintel.rag.security import User

router = APIRouter(prefix="/api/am", tags=["asset management"])


def clean(x):
    """JSON-safe copy: NaN/inf -> None, numpy scalars -> Python (pandas leaves both in analytics output)."""
    import math
    import numpy as np
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x
MEMO_ROLES = ("portfolio_manager", "investment_committee", "risk")


def _tickers(s: str) -> list[str]:
    return [t.strip().upper() for t in s.split(",") if t.strip()][:8]


# ----------------------------------------------------------------------------- portfolio
@router.get("/overview")
def overview(user: User = Depends(require(*READ_PORTFOLIO))):
    from finintel.am import data, portfolio as pm
    ic_view = bool(set(user.roles) & {"portfolio_manager", "investment_committee", "risk", "compliance"})
    restrictions = pm.restriction_status()
    if not ic_view:  # enhanced-monitoring decisions come from confidential IC minutes
        restrictions = [r | {"subject": "(restricted)"} if r["rule"] == "enhanced_monitoring_holdings" else r for r in restrictions]
    return clean({"fund": {k: v for k, v in data.fund().items() if k != "enhanced_monitoring" or ic_view},
            "exposures": pm.exposures(), "credit_quality": pm.credit_quality(), "risk_indicators": pm.risk_indicators(),
            "restrictions": restrictions, "quant": pm.quant_integration()})


@router.get("/portfolio/stress")
def stress(notches: int = 2, recovery: float = 0.40, user: User = Depends(require(*READ_PORTFOLIO))):
    from finintel.am import portfolio as pm
    if not (1 <= notches <= 6 and 0.0 <= recovery <= 1.0):
        raise HTTPException(422, "notches 1-6, recovery 0-1")
    return clean({"scenarios": pm.standard_scenarios(), "migration": pm.rating_migration_stress(notches=notches),
            "default": pm.default_stress(recovery=recovery), "reverse": pm.reverse_stress()})


class Trade(BaseModel):
    trade_id: str = Field(max_length=20)
    side: str = Field(pattern="^(BUY|SELL)$")
    ticker: str = Field(max_length=10)
    face_musd: float = Field(gt=0, le=1000)
    price: float = Field(gt=0, le=300)


class TradesBody(BaseModel):
    trades: list[Trade] = Field(min_length=1, max_length=50)


@router.post("/portfolio/pretrade")
def pretrade(body: TradesBody, user: User = Depends(require("portfolio_manager", "compliance", "risk"))):
    import pandas as pd
    from finintel.am import portfolio as pm
    role = "compliance" if "compliance" in user.roles else "other"
    df = pd.DataFrame([t.model_dump() | {"ticker": t.ticker.upper()} for t in body.trades])
    res = [{k: v for k, v in r.items() if k != "_rules_internal"} for r in pm.pretrade_check(df, role=role)]
    audit.log_event(user.user_id, "am.pretrade_check", ",".join(t.trade_id for t in body.trades),
                    {"results": [(r["trade_id"], r["status"]) for r in res]})
    return clean(res)


@router.get("/portfolio/pretrade/evaluation")
def pretrade_eval(user: User = Depends(require("compliance", "risk"))):
    from finintel.am import portfolio as pm
    e = pm.evaluate_pretrade()
    if "compliance" not in user.roles:  # risk sees accuracy, not which names are on compliance lists
        for c in e["cases"]:
            for k in ("expected", "actual"):
                c[k] = c[k].replace("restricted_list", "compliance_list").replace("watch_list", "compliance_list")
    return clean(e)


# ----------------------------------------------------------------------------- research
@router.get("/research/compare")
def compare(tickers: str = "LUMN,AMC,AAL,XRX", fiscal_year: int = 2025, user: User = Depends(require(*READ_PORTFOLIO))):
    from finintel.am import research as rs
    try:
        return clean(rs.compare_issuers(_tickers(tickers), fiscal_year))
    except KeyError as e:
        raise HTTPException(404, f"issuer not in portfolio: {e}")


@router.get("/research/outlook")
def outlook(user: User = Depends(require(*READ_PORTFOLIO))):
    from finintel.am import research as rs
    return clean(rs.outlook_changes())


@router.get("/research/outlook/{ticker}")
def outlook_one(ticker: str, user: User = Depends(require(*READ_PORTFOLIO))):
    from finintel.am import research as rs
    return clean(rs.outlook_history(ticker.upper()))


@router.get("/research/alerts")
def alerts(user: User = Depends(require(*READ_PORTFOLIO))):
    from finintel.am import research as rs
    return clean(rs.distress_alerts())


@router.get("/research/risk-factors/{ticker}")
def risk_factors(ticker: str, extractor: bool = False, user: User = Depends(require(*READ_PORTFOLIO))):
    from finintel.am import research as rs
    try:
        return clean(rs.risk_factors(ticker.upper(), user, use_extractor=extractor))
    except KeyError:
        raise HTTPException(404, "issuer not in portfolio")


@router.get("/research/summary/{ticker}")
def summary(ticker: str, user: User = Depends(require(*READ_PORTFOLIO))):
    from finintel.am import research as rs
    try:
        return clean(rs.evidence_summary(ticker.upper(), user))
    except KeyError:
        raise HTTPException(404, "issuer not in portfolio")


class QABody(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    tickers: list[str] | None = Field(default=None, max_length=8)


@router.post("/research/qa")
def qa(body: QABody, user: User = Depends(current_user)):
    from finintel.am import research as rs
    return clean(rs.research_qa(body.question, user, [t.upper() for t in body.tickers] if body.tickers else None))


class MemoBody(BaseModel):
    tickers: list[str] | None = Field(default=None, max_length=8)


@router.post("/research/ic-memo")
def ic_memo(body: MemoBody, user: User = Depends(require(*MEMO_ROLES))):
    from finintel.am import research as rs
    tickers = [t.upper() for t in body.tickers] if body.tickers else rs.deteriorating_issuers()
    m = rs.ic_memo(tickers, user)
    audit.log_event(user.user_id, "am.draft_ic_memo", ",".join(tickers), m["audit"])
    return clean(m)


# ----------------------------------------------------------------------------- operations
class PolicyBody(BaseModel):
    question: str = Field(min_length=3, max_length=500)


@router.post("/ops/policy")
def policy(body: PolicyBody, user: User = Depends(current_user)):
    from finintel.am import operations as ops
    return clean(ops.policy_assistant(body.question, user))


@router.get("/ops/classification")
def classification(user: User = Depends(current_user)):
    from finintel.am import data
    p = data.ART / "doc_classification.json"
    if not p.exists():
        raise HTTPException(404, "run python -m finintel.am.business_case first")
    r = json.loads(p.read_text())
    if not set(user.roles) & {"compliance", "risk"}:
        for m in ("tfidf_logreg", "embedding_centroid_bge_small"):
            r[m]["errors"] = f"{len(r[m]['errors'])} misclassified documents (details restricted to compliance/risk)"
    return clean(r)


@router.get("/ops/reconciliation")
def reconciliation(user: User = Depends(current_user)):
    from finintel.am import operations as ops
    return clean({"extraction": ops.extract_policy_limits(), "reconciliation": ops.policy_reconciliation()})


@router.get("/ops/exceptions")
def exceptions(user: User = Depends(require("operations", "risk", "portfolio_manager", "compliance"))):
    from finintel.am import operations as ops
    return clean(ops.exception_register())


@router.get("/ops/report", response_class=PlainTextResponse)
def report(user: User = Depends(require("risk", "portfolio_manager", "investment_committee", "compliance"))):
    from finintel.am import operations as ops
    r = ops.portfolio_report()
    audit.log_event(user.user_id, "am.portfolio_report", r["path"], {"seconds": r["seconds"]})
    return r["markdown"]


@router.get("/ops/workflow")
def workflow(user: User = Depends(current_user)):
    from finintel.am import operations as ops
    return clean(ops.workflow_summary())


# ----------------------------------------------------------------------------- business case and demo
@router.get("/business-case")
def business_case(user: User = Depends(current_user)):
    from finintel.am import data
    p = data.ART / "business_case.json"
    if not p.exists():
        raise HTTPException(404, "run python -m finintel.am.business_case first")
    r = json.loads(p.read_text())
    r.pop("pretrade_evaluation", None)  # case-level detail names compliance-list issuers
    return clean(r)


@router.get("/demo")
def demo(user: User = Depends(require(*MEMO_ROLES))):
    from finintel.am import demo as d
    r = d.run(user, save=False)
    audit.log_event(user.user_id, "am.demo_scenario", ",".join(r["deteriorating_issuers"]), {"seconds": r["seconds"]})
    return clean(r)
