"""Build the REAL-text test set for the v2 risk-extraction model.

Passages are verbatim excerpts of public SEC 10-K filings already in the RAG corpus
(data/corpus/public_sec/). Each passage is located by a start and end snippet in the filing body
(whitespace-normalised), so the text cannot drift from the source. Labels follow
docs/finetune/ANNOTATION_GUIDELINES.md. Annotation was AI-assisted (single annotator) and is
PENDING HUMAN REVIEW; inter-annotator agreement has not been measured.

The set is TEST ONLY: never used for training, prompt design or checkpoint selection.
Run: python scripts/build_real_extraction_set.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SRC = ROOT / "data" / "corpus" / "public_sec"
OUT = ROOT / "data" / "finetune_v2" / "real_test.jsonl"


def R(prefix, category, driver, direction, severity, values=()):
    return {"prefix": prefix, "category": category, "driver": driver, "direction": direction, "severity": severity,
            "values": list(values)}


# (file, start snippet, end snippet, [risk items]); an empty list = passage with no extractable risk.
ANNOTATIONS = [
    ("AAL_10K_2025.md", "Our largest exposure with respect to variable-rate debt", "would increase by approximately $60 million.", [
        R("Variable-rate debt instruments represented 47%", "interest_rate", "variable-rate debt", "exposure", "high", ["47%"]),
        R("If annual interest rates increase 100 basis points", "interest_rate", "interest expense sensitivity", "exposure", "medium",
          ["100", "$130 million", "$60 million"])]),
    ("AAL_10K_2025.md", "Our net cash provided by operating activities was $3.1 billion", "net changes in working capital.", [
        R("Our net cash provided by operating activities", "liquidity", "operating cash flow", "deteriorating", "high",
          ["$3.1 billion", "$4.0 billion", "$884 million"])]),
    ("AMC_10K_2025.md", "In the event the Company’s revenues do not increase", "total loss of their investment.", [
        R("Ultimately, if revenues do not improve", "liquidity", "bankruptcy risk", "exposure", "high")]),
    ("AMC_10K_2025.md", "We have a substantial amount of indebtedness, which requires", "remaining lease term of 7.7 years).", [
        R("As of December 31, 2025, the carrying value of our corporate borrowings", "leverage", "corporate borrowings", "exposure", "high",
          ["$4,038.5 million", "$4,024.2 million", "$52.5 million"]),
        R("As of December 31, 2025, we also had approximately $4.0 billion", "leverage", "operating lease obligations", "exposure", "medium",
          ["$4.0 billion", "7.7"])]),
    ("AMC_10K_2025.md", "We have a significant amount of goodwill on our balance sheet", "may be impaired in future periods.", [
        R("As of December 31, 2025, goodwill recorded", "profitability", "goodwill", "exposure", "medium", ["$2,416.1 million"])]),
    ("BA_10K_2025.md", "At December 31, 2025 and 2024, our pension plans were", "higher contributions to our pension plans in future years.", [
        R("At December 31, 2025 and 2024, our pension plans", "leverage", "pension deficit", "improving", "low", ["$4.3 billion", "$4.8 billion"])]),
    ("BA_10K_2025.md", "Commercial aircraft financing commitments include commitments", "significant portion of our financing commitments as we continue to work with third party financiers to provide alternative financing to customers.", [
        R("Customer financing commitments totaled", "liquidity", "customer financing commitments", "improving", "low", ["$15.2 billion", "$17.1 billion"])]),
    ("BA_10K_2025.md", "Due to the significance of judgment in the estimation process", "by approximately $320 million.", [
        R("If the combined gross margins for our profitable long-term contracts", "profitability", "contract margin sensitivity", "exposure", "medium",
          ["1%", "$320 million"])]),
    ("BA_10K_2025.md", "Our contracts with the Society of Professional Engineering Employees", "results of operations and cash flows.", [
        R("Our contracts with the Society", "operational", "labour contract expiry", "exposure", "medium", ["16,000"])]),
    ("BA_10K_2025.md", "Revenues decreased by $11,277 million in 2024", "higher commercial services revenue.", [
        R("Revenues decreased by $11,277 million", "demand", "revenue", "deteriorating", "medium", ["$11,277 million"])]),
    ("CCL_10K_2025.md", "Interest expense, net of capitalized interest, decreased by $406 million", "increased capitalized interest.", [
        R("Interest expense, net of capitalized interest, decreased", "interest_rate", "interest expense", "improving", "low",
          ["$406 million", "23%", "$1.3 billion", "$1.8 billion"])]),
    ("CCL_10K_2025.md", "Debt extinguishment and modification costs increased", "during the respective periods.", [
        R("Debt extinguishment and modification costs increased", "refinancing", "debt extinguishment costs", "deteriorating", "high",
          ["$330 million", "$409 million", "$79 million"])]),
    ("CCL_10K_2025.md", "As of November 30, 2025, we had $6.4 billion of liquidity", "to fund future ship deliveries.", []),
    ("CVS_10K_2025.md", "If any of the following risks or uncertainties develops into actual events", "and/or stock price, among other effects on us.", []),
    ("CZR_10K_2025.md", "We completed our annual impairment tests as of October 1, 2025.", "for the year ended December 31, 2025.", [
        R("This resulted in trademark impairment", "profitability", "goodwill impairment", "deteriorating", "medium", ["$22 million", "$160 million"])]),
    ("CZR_10K_2025.md", "As of December 31, 2025, the face value of long-term debt was $11.9 billion", "No amounts were outstanding under the CVA Revolving Credit Facility.", [
        R("As of December 31, 2025, the face value of long-term debt", "interest_rate", "variable-rate debt", "exposure", "high",
          ["$11.9 billion", "$6.1 billion"])]),
    ("CZR_10K_2025.md", "As of December 31, 2025, borrowings outstanding under our CEI credit agreement", "based on gross amounts outstanding at December 31, 2025.", [
        R("Assuming a 100 basis-point increase in Term SOFR", "interest_rate", "interest cost sensitivity", "exposure", "medium", ["100", "$61 million"])]),
    ("CZR_10K_2025.md", "Consolidated net revenues increased for the year ended December 31, 2025", "lower table games hold compared to the same prior year period.", [
        R("Consolidated net revenues increased", "demand", "net revenues", "improving", "low"),
        R("These increases were partially offset by declines in net revenues", "demand", "regional and Las Vegas revenue", "deteriorating", "medium")]),
    ("DAL_10K_2025.md", "Our 2025 operating income was $5.8 billion, a decrease of $173 million", "in recognition of these achievements.", [
        R("Our 2025 operating income was $5.8 billion", "profitability", "operating income", "deteriorating", "low",
          ["$5.8 billion", "$173 million", "$212 million"])]),
    ("DAL_10K_2025.md", "Our total operating cost per available seat mile", "investments in the customer experience.", [
        R("Our total operating cost per available seat mile", "operational", "unit costs", "stable", "low", ["19.31", "3%"]),
        R("Non-fuel unit costs", "operational", "non-fuel unit costs", "deteriorating", "low", ["2.4%", "13.86"])]),
    ("DAL_10K_2025.md", "Domestic passenger revenue in 2025 increased 1%", "primarily due to weakness in main cabin demand.", [
        R("Domestic passenger revenue in 2025 increased 1%", "demand", "domestic passenger revenue", "improving", "low", ["1%", "3%"]),
        R("Domestic passenger unit revenue", "demand", "domestic unit revenue", "deteriorating", "low", ["2%"])]),
    ("DAL_10K_2025.md", "Revenue in the Pacific region increased 10%", "new route from Salt Lake City to Seoul-Incheon.", [
        R("Revenue in the Pacific region increased 10%", "demand", "Pacific revenue", "improving", "low", ["10%", "9%"])]),
    ("F_10K_2025.md", "Equity. At December 31, 2024, total equity attributable to Ford was $44.8 billion", "a decrease of $8.9 billion compared with December 31, 2024.", [
        R("At December 31, 2024, total equity", "leverage", "total equity", "improving", "low", ["$44.8 billion", "$2.1 billion"]),
        R("At December 31, 2025, total equity attributable to Ford", "leverage", "total equity", "deteriorating", "medium", ["$36.0 billion", "$8.9 billion"])]),
    ("KSS_10K_2026.md", "Other revenue decreased $84 million in 2025", "lower sales to our Kohl's credit card customer.", [
        R("Other revenue decreased $84 million", "demand", "credit card revenue", "deteriorating", "medium", ["$84 million"])]),
    ("KSS_10K_2026.md", "Gross margin is calculated as net sales less cost of merchandise sold. Gross margin in 2025 was 37.5%", "receipts for the year were down 8%.", [
        R("Gross margin in 2025 was 37.5%", "profitability", "gross margin", "improving", "low", ["37.5%", "34"]),
        R("Strong inventory management was driven by fewer clearance markdowns", "operational", "inventory", "improving", "low", ["7%", "8%"])]),
    ("KSS_10K_2026.md", "We will continue to invest in the business, as we plan to invest approximately $350 to $400 million", "We did not complete any share repurchases during fiscal 2025.", [
        R("In the second quarter of 2025, we issued $360 million", "refinancing", "refinancing cost", "deteriorating", "high",
          ["$360 million", "10.000%", "$353 million", "4.25%"]),
        R("In the fourth quarter of 2025, we reduced our outstanding debt", "leverage", "total debt", "improving", "low", ["$87 million"])]),
    ("KSS_10K_2026.md", "Our period-end cash and cash equivalents balance increased to $674 million", "dollar limits on our investments in individual funds or instruments.", [
        R("Our period-end cash and cash equivalents balance increased", "liquidity", "cash and equivalents", "improving", "low", ["$674 million", "$134 million"])]),
    ("KSS_10K_2026.md", "Operating activities generated cash of $1.4 billion in 2025", "compared to an increase of 2% in 2024.", [
        R("Operating activities generated cash of $1.4 billion", "liquidity", "operating cash flow", "improving", "low", ["$1.4 billion", "$648 million"])]),
    ("KSS_10K_2026.md", "Our corporate website is https://corporate.kohls.com.", "after such material has been filed with, or furnished to, the SEC.", []),
    ("LUMN_10K_2025.md", "From time to time, we experience outages in our network", "regulatory fines, and reputational harm.", [
        R("From time to time, we experience outages", "operational", "network outages", "exposure", "medium")]),
    ("M_10K_2026.md", "services Macy's and Bloomingdale's private label and co-branded credit cards.", "receiving lower payments under the credit card program.", [
        R("Credit card revenues, net were $669 million", "demand", "credit card revenues", "exposure", "low", ["$669 million", "3.1%"])]),
    ("M_10K_2026.md", "Fiscal 2025, no individual supplier accounted for more than 4%", "adapt to shifting consumer preferences.", [
        R("Fiscal 2025, no individual supplier", "operational", "supplier concentration", "exposure", "low", ["4%"])]),
    ("M_10K_2026.md", "Macy’s, Inc. (the “Company”, “we”, “us” or “our”) is a premier omnichannel retail organization", "nearly 40 million active consumers.", []),
    ("NCLH_10K_2025.md", "Financial covenants include free liquidity of no less than $250,000,000", "prior to any covenant violation.", [
        R("Financial covenants include free liquidity", "refinancing", "financial covenants", "exposure", "medium",
          ["$250,000,000", "1.25", "1.00", "$300,000,000"])]),
    ("NWL_10K_2025.md", "Ownership of the Company’s securities involves a number of risks and uncertainties.", "adversely affect its financial condition or results of operations.", []),
    ("UAL_10K_2025.md", "The Company has $8.6 billion in variable rate debt", "could be affected by changes in tax laws.", [
        R("The Company has $8.6 billion in variable rate debt", "interest_rate", "variable-rate debt", "exposure", "medium", ["$8.6 billion", "$5.4 billion"])]),
    ("UAL_10K_2025.md", "Our operational and financial results can be significantly impacted by changes in the price and availability of aircraft fuel.", "projected fuel expense by approximately $116 million.", [
        R("A one-dollar change in the price of a barrel", "commodity", "fuel price sensitivity", "exposure", "medium", ["$116 million"])]),
    ("UAL_10K_2025.md", "The result of a uniform 1% strengthening in the value of the U.S. dollar", "as of December 31, 2025.", [
        R("The result of a uniform 1% strengthening", "currency", "foreign currency sensitivity", "exposure", "medium", ["1%", "$12 million"])]),
    ("XRX_10K_2025.md", "Strengthen the Balance Sheet: Reduction of debt is our primary capital allocation priority.", "total debt to EBITDA.", []),
    ("XRX_10K_2025.md", "In 2026, the focus of Reinvention will progress to specific initiatives", "continuous operating efficiencies.", []),
    ("BA_10K_2025.md", "Management uses Core operating earnings/(loss), Core operating margins", "costs not allocable to U.S. government contracts.", []),
    ("CCL_10K_2025.md", "Passenger ticket revenues made up 65% of our 2025 total revenues.", "to $17.4 billion in 2025 from $16.5 billion in 2024.", [
        R("Passenger ticket revenues increased by $956 million", "demand", "passenger ticket revenues", "improving", "low",
          ["$956 million", "5.8%", "$17.4 billion", "$16.5 billion"])]),
]

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z“\"(•])")


def body(fname: str) -> tuple[dict, str]:
    raw = (SRC / fname).read_text()
    _, fm, text = raw.split("---", 2)
    meta = {}
    for line in fm.strip().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
    return meta, re.sub(r"\s+", " ", text)


def build() -> list[dict]:
    rows = []
    for k, (fname, start, end, items) in enumerate(ANNOTATIONS):
        meta, text = body(fname)
        i = text.find(start)
        assert i >= 0, (fname, start)
        j = text.find(end, i)
        assert j >= 0, (fname, end)
        excerpt = text[i:j + len(end)].strip()
        sents = SENT_SPLIT.split(excerpt)
        risks = []
        for it in items:
            hits = [s for s in sents if s.startswith(it["prefix"])]
            assert len(hits) == 1, (fname, it["prefix"], len(hits))
            ev = hits[0]
            for v in it["values"]:
                assert v in ev, (fname, v, ev)
            risks.append({"category": it["category"], "driver": it["driver"], "direction": it["direction"],
                          "severity": it["severity"], "values": it["values"], "evidence": ev})
        fy = meta["fiscal_period_end"][:4]
        name = meta["issuer"]
        header = f"Excerpt from the fiscal {fy} Form 10-K of {name}" + ("" if name.endswith(".") else ".")
        rows.append({"id": f"real-{k:03d}", "text": f"{header} {excerpt}",
                     "label": {"issuer": meta["issuer"], "risks": risks}, "source": "public_sec_10k",
                     "doc_id": meta["doc_id"], "ticker": meta["ticker"], "source_url": meta["source_url"],
                     "fiscal_period_end": meta["fiscal_period_end"], "split": "real_test",
                     "annotation": "AI-assisted single annotator; pending human review",
                     "rag_query": (f"{meta['issuer']}: " + ", ".join(sorted({r['category'].replace('_', ' ') for r in risks})) + " risks")
                     if risks else None})
    return rows


if __name__ == "__main__":
    rows = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(len(rows), "passages,", sum(len(r["label"]["risks"]) for r in rows), "items,",
          sum(1 for r in rows if not r["label"]["risks"]), "negatives")
