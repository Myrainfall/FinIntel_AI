"""Real estate documents for the RAG corpus (data/corpus/synthetic/re/).

  re_market_note       one per metro: every figure COMPUTED from the public Case-Shiller indices and 10y yields;
                       the commentary sentences are template text (SYNTHETIC author)
  property_report      one per selected SYNTHETIC portfolio property: NOI, cap rate, LTV, DSCR, DCF, stress (finintel/re/finance)
  re_investment_memo   SYNTHETIC investment committee memos (confidential: PM / IC / risk)
  re_portfolio_report  SYNTHETIC portfolio risk report (confidential)
  policy               SYNTHETIC real estate valuation policy (internal)
Run: python scripts/build_re_corpus.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from finintel.re import finance as f  # noqa: E402
from finintel.re.data import case_shiller, macro, synthetic_portfolio  # noqa: E402

OUT = ROOT / "data" / "corpus" / "synthetic" / "re"
BANNER = "SYNTHETIC DOCUMENT - fictional Harborview Asset Management - not investment advice."
RESTRICTED = ["portfolio_manager", "investment_committee", "risk", "compliance"]
META: dict = {}


def write(name: str, title: str, sections: list[tuple[str, str]], **kw) -> None:
    body = "\n\n".join(f"## {h}\n\n{t}" for h, t in sections)
    (OUT / name).write_text(f"# {title}\n\n{BANNER}\n\n{body}\n")
    META[f"re/{name}"] = {"synthetic": True, "version": 1, "classification": "internal", "allowed_roles": ["all"], "issuer": None,
                          "title": title, **kw}


def pct(x: float) -> str:
    return f"{100 * x:+.1f}%"


def market_notes() -> list[dict]:
    cs = case_shiller(sa=True)
    m = macro()
    ust, ust_chg = float(m.ust10y.dropna().iloc[-1]), float(m.ust10y.dropna().diff(12).iloc[-1])
    facts = []
    for metro in ["NY-New York", "CA-Los Angeles", "CA-San Francisco", "TX-Dallas", "FL-Miami", "GA-Atlanta", "WA-Seattle",
                  "AZ-Phoenix", "IL-Chicago", "MI-Detroit"]:
        s = cs[metro].dropna()
        last, d = float(s.iloc[-1]), s.index[-1]
        yoy, three = last / float(s.iloc[-13]) - 1, last / float(s.iloc[-37]) - 1
        pre = s.loc["2004":"2007"]
        peak_d, peak = pre.idxmax(), float(pre.max())
        trough_s = s.loc[peak_d:"2013"]
        trough_d, trough = trough_s.idxmin(), float(trough_s.min())
        rec = s.loc[trough_d:][s.loc[trough_d:] >= peak]
        recovered = rec.index[0].strftime("%B %Y") if len(rec) else "not yet recovered"
        p22 = s.loc["2022":]
        dd22 = float(p22.iloc[-1] / p22.max() - 1)
        city = metro.split("-", 1)[1]
        tone = ("prices are still rising" if yoy > 0.02 else "prices are broadly flat" if yoy > -0.02 else "prices are falling")
        name = f"market_note_{metro.split('-')[1].replace(' ', '_').lower()}.md"
        write(name, f"Harborview Residential Market Note - {city}", [
            ("Summary", f"As of {d.strftime('%B %Y')}, the S&P CoreLogic Case-Shiller seasonally adjusted index for {city} stood at "
                        f"{last:.1f}, a change of {pct(yoy)} over twelve months and {pct(three)} over three years; {tone}. "
                        f"The ten-year Treasury yield was {ust:.2f}%, {ust_chg:+.2f} percentage points from a year earlier."),
            ("Housing cycle", f"In the last cycle the {city} index peaked at {peak:.1f} in {peak_d.strftime('%B %Y')} and fell to "
                              f"{trough:.1f} in {trough_d.strftime('%B %Y')}, a decline of {pct(trough / peak - 1)}. The index regained its "
                              f"pre-crisis peak in {recovered}. Since its 2022-or-later high it is {pct(dd22)} from the peak."),
            ("Implications for the portfolio", f"Residential exposure in {city} should be stress tested with a price decline at least as "
                                               f"large as the last cycle's {pct(trough / peak - 1)}; rental demand assumptions should be "
                                               "re-checked against affordability while mortgage rates remain elevated."),
            ("Data note", "All index figures are computed from public Case-Shiller data (datahub.io mirror). The commentary is synthetic."),
        ], doc_id=f"re-market-{metro.lower().replace(' ', '-')}", doc_type="re_market_note", effective_date=d.strftime("%Y-%m-%d"),
            source="public data + synthetic commentary", metro=metro)
        facts.append({"metro": metro, "yoy": yoy, "drawdown_gfc": trough / peak - 1, "recovered": recovered, "as_of": d.strftime("%Y-%m-%d")})
    return facts


def property_reports() -> list[dict]:
    pf = synthetic_portfolio()
    chosen = [p for p in pf if p.kind == "office"][:3] + [p for p in pf if p.kind == "industrial"][:2] + \
             [p for p in pf if p.kind == "multifamily"][:2] + [p for p in pf if p.kind == "retail"][:1]
    facts = []
    for p in chosen:
        m = p.metrics()
        d = f.dcf(p, 10, 0.08, m["cap_rate"] + 0.005)
        st = {sc: f.stress(p, sc) for sc in ("rates_up_200", "recession", "office_downturn")}
        slug = p.name.lower().replace(" ", "_")
        write(f"property_report_{slug}.md", f"Property Analysis Report - {p.name}", [
            ("Property", f"{p.name} is {'an' if p.kind[0] in 'aeiou' else 'a'} {p.kind.replace('_', ' ')} asset in {p.meta['metro'].split('-')[1]} (metro tier {p.meta['tier']}), "
                         f"{p.meta['age']:.0f} years old, quality grade {p.meta['quality']} of 3, occupancy {1 - p.vacancy:.1%}."),
            ("Income and value", f"Potential gross income is ${p.pgi:,.0f}; after vacancy of {p.vacancy:.1%} and operating expenses of "
                                 f"${p.opex:,.0f}, net operating income is ${m['noi']:,.0f}. At the appraised value of ${p.value:,.0f} the "
                                 f"cap rate is {m['cap_rate']:.2%}."),
            ("Debt", f"The loan of ${p.loan:,.0f} ({'interest-only' if p.interest_only else 'amortising over 30 years'}) at {p.rate:.2%} gives "
                     f"a loan-to-value ratio of {m['ltv']:.1%}, a debt service coverage ratio of {m['dscr']:.2f}x and a debt yield of "
                     f"{m['debt_yield']:.1%}."),
            ("Discounted cash flow", f"A ten-year unlevered DCF with an 8.0% discount rate and an exit cap rate of {m['cap_rate'] + 0.005:.2%} "
                                     f"gives an IRR of {d['irr']:.2%}; the terminal value is {d['terminal_share_of_value']:.0%} of present value."),
            ("Stress tests", " ".join(f"Under the {sc.replace('_', ' ')} scenario the value changes by {pct(r['after']['value_change'])} and the "
                                      f"DSCR becomes {r['after']['dscr']:.2f}x" + (f", breaching the {', '.join(r['covenant_breaches'])} covenant." if r['covenant_breaches'] else ", within covenants.")
                                      for sc, r in st.items())),
        ], doc_id=f"re-property-{slug}", doc_type="property_report", effective_date="2026-11-30", property=p.name)
        facts.append({"property": p.name, "kind": p.kind, "noi": m["noi"], "cap_rate": m["cap_rate"], "ltv": m["ltv"], "dscr": m["dscr"],
                      "irr": d["irr"], "office_downturn_breach": st["office_downturn"]["covenant_breaches"],
                      "office_downturn_dscr": st["office_downturn"]["after"]["dscr"], "office_downturn_ltv": st["office_downturn"]["after"]["ltv"]})
    return facts


def memos_and_policy(prop_facts: list[dict]) -> None:
    office = [x for x in prop_facts if x["kind"] == "office"]
    worst = min(office, key=lambda x: x["office_downturn_dscr"])
    ind = [x for x in prop_facts if x["kind"] == "industrial"][0]
    write("ic_memo_re_2026-11-18.md", "Investment Committee Memorandum - Real Estate - 18 November 2026", [
        ("Decisions", f"The committee approved a hold-and-refinance plan for {worst['property']}: its current DSCR is {worst['dscr']:.2f}x, "
                      f"but under the office downturn scenario the DSCR falls to {worst['office_downturn_dscr']:.2f}x and the LTV rises to "
                      f"{worst['office_downturn_ltv']:.0%}, "
                      + ("breaching the " + " and ".join({"LTV": "75% LTV", "DSCR": "1.20x DSCR"}[b] for b in worst["office_downturn_breach"])
                         + " covenant" + ("s" if len(worst["office_downturn_breach"]) > 1 else "") if worst["office_downturn_breach"]
                         else "remaining within covenants")
                      + ". The asset manager must "
                      "present a refinancing and leasing plan. New office acquisitions remain suspended until office vacancy stabilises."),
        ("Industrial allocation", f"The committee endorsed adding industrial exposure, citing {ind['property']} at a {ind['cap_rate']:.2%} cap rate "
                                  "and stronger rent growth; target allocation to industrial raised to 45% of real estate value."),
        ("Risk discussion", "Members asked Risk to report the recession stress result monthly and to include the reverse stress test "
                            "for the real estate book in the next pack."),
    ], doc_id="re-ic-2026-11", doc_type="re_investment_memo", effective_date="2026-11-18", classification="confidential",
        allowed_roles=RESTRICTED)
    write("re_valuation_policy.md", "RE-POL-001 Real Estate Valuation Policy", [
        ("Frequency", "Every directly held property is valued by an independent external appraiser at least annually and internally "
                      "each quarter. Internal quarterly values use direct capitalisation cross-checked with a ten-year DCF."),
        ("Models", "Automated valuation models may be used for screening and quarterly roll-forward of residential holdings only; they "
                   "may not replace an appraisal of record. Any model used must be registered in the model inventory and validated."),
        ("Challenges", "A valuation is challenged when the internal value differs from the appraisal by more than 5%, or when the "
                       "implied cap rate moves by more than 50 basis points in a quarter. Challenges go to the Valuation Committee "
                       "within ten business days."),
        ("Stress testing", "Risk reports value, LTV and DSCR under rate, recession and sector scenarios monthly; any loan breaching "
                           "its LTV or DSCR covenant under the recession scenario is placed on the watch list."),
    ], doc_id="re-pol-001", doc_type="policy", effective_date="2026-06-01")


def portfolio_report() -> None:
    r = json.loads((ROOT / "artifacts" / "re" / "portfolio_analytics.json").read_text())
    s, st = r["summary"], r["stress"]
    write("re_portfolio_risk_report_2026-11.md", "Real Estate Portfolio Risk Report - November 2026", [
        ("Summary", f"The real estate book holds {s['properties']} properties valued at ${s['gross_value_musd']:,.0f} million with "
                    f"${s['debt_musd']:,.0f} million of debt (loan-to-value {s['portfolio_ltv']:.1%}). The value-weighted cap rate is "
                    f"{s['value_weighted_cap_rate']:.2%} and portfolio DSCR is {s['portfolio_dscr']:.2f}x."),
        ("Stress tests", " ".join(f"{k.replace('_', ' ').capitalize()}: value {pct(v['value_change'])}, {v['loans_breaching']} of {s['properties']} "
                                  "loans breach a covenant." for k, v in st.items())),
        ("Allocation", "By value: " + ", ".join(f"{k.replace('_', ' ')} {v:.1%}" for k, v in s["by_kind_value_share"].items()) + "."),
    ], doc_id="re-portfolio-report-2026-11", doc_type="re_portfolio_report", effective_date="2026-11-30",
        classification="confidential", allowed_roles=RESTRICTED)


def main() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    mf = market_notes()
    pf = property_reports()
    memos_and_policy(pf)
    portfolio_report()
    (OUT / "metadata.json").write_text(json.dumps(META, indent=2))
    facts = {"market": mf, "properties": pf}
    (OUT / "facts.json").write_text(json.dumps(facts, indent=2, default=float))
    return {"documents": len(META)}


if __name__ == "__main__":
    print(main())
    _ = np
