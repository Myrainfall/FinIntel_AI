"""Institutional asset-management layer (fourth development round).

Three business functions on top of the shared platform (RAG engine, model registry, governance store,
evaluation infrastructure):
  research.py    investment research
  portfolio.py   portfolio management
  operations.py  operational efficiency
  business_case.py  manual vs automated workflow, measured time and accuracy, risks and controls
  demo.py        one end-to-end portfolio-manager scenario

All business data is SYNTHETIC (fictional Harborview Credit Fund) except issuer financials, which are
public SEC XBRL data. The workflows are generic industry patterns; they do not describe or replicate any
real firm's confidential systems.
"""
