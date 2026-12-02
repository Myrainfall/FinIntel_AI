"""Download excerpts of actual public 10-K filings for the RAG corpus (Module A).

For each issuer: find the latest 10-K via the SEC submissions API, download the primary HTML
document, convert to text, and keep Item 1A (Risk Factors) and Item 7 (MD&A) excerpts.
Output: data/corpus/public_sec/<TICKER>_10K_<FY>.md with a YAML-ish metadata header.
"""
from __future__ import annotations

import html
import re
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "corpus" / "public_sec"
UA = {"User-Agent": "FinIntelAI-research-prototype admin@example.org"}
ISSUERS = {"F": 37996, "BA": 12927, "CCL": 815097, "AMC": 1411579, "M": 794367, "KSS": 885639,
           "LUMN": 18926, "XRX": 1770450, "NWL": 814453, "DAL": 27904, "UAL": 100517, "AAL": 6201,
           "NCLH": 1513761, "CZR": 1590895, "CVS": 64803}
FILINGS_PER_ISSUER = 2  # two most recent annual reports -> time-sensitive questions
MAX_CHARS = 18000  # per section; keeps the corpus small enough to commit


def html_to_text(raw: str) -> str:
    raw = re.sub(r"(?is)<(script|style|ix:header).*?</\1>", " ", raw)
    raw = re.sub(r"(?i)<br\s*/?>|</p>|</div>|</tr>|</h\d>", "\n", raw)
    txt = html.unescape(re.sub(r"<[^>]+>", " ", raw))
    txt = re.sub(r"[ \t\xa0]+", " ", txt)
    return re.sub(r"\n\s*\n+", "\n\n", txt)


def section(text: str, start_pat: str, end_pat: str) -> str:
    # Skip the table of contents: take the LAST start match that is followed by >5k chars.
    starts = [m.start() for m in re.finditer(start_pat, text, re.I)]
    for s in reversed(starts):
        end = re.search(end_pat, text[s + 200:], re.I)
        body = text[s: s + 200 + end.start()] if end else text[s: s + MAX_CHARS]
        if len(body) > 5000:
            return body[:MAX_CHARS]
    return ""


def fetch(ticker: str, cik: int, client: httpx.Client) -> list[Path]:
    """Download the most recent FILINGS_PER_ISSUER 10-Ks. Each filing becomes a VERSION of the
    document id sec-<ticker>-10k (version 1 = older), so as-of retrieval selects the filing that
    was current on a given date and history mode returns both."""
    sub = client.get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json").json()
    rec = sub["filings"]["recent"]
    idx = [i for i, f in enumerate(rec["form"]) if f == "10-K"][:FILINGS_PER_ISSUER]
    out = []
    for version, i in enumerate(reversed(idx), 1):
        acc = rec["accessionNumber"][i].replace("-", "")
        doc, fdate, period = rec["primaryDocument"][i], rec["filingDate"][i], rec["reportDate"][i]
        url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/{doc}"
        time.sleep(0.25)
        text = html_to_text(client.get(url).text)
        rf = section(text, r"item\s*1a\.?\s*risk\s*factors", r"item\s*1b\.?|item\s*2\.?\s*properties")
        mda = section(text, r"item\s*7\.?\s*management.s\s*discussion", r"item\s*7a\.?|item\s*8\.?")
        if len(rf) + len(mda) < 3000:
            print(ticker, period, "SKIPPED: could not locate Item 1A / Item 7 text", file=sys.stderr)
            continue
        name, sic = sub.get("name"), sub.get("sicDescription")
        body = (f"---\ndoc_id: sec-{ticker.lower()}-10k\ntitle: {name} Form 10-K for fiscal period ended {period} (excerpts)\n"
                f"issuer: {name}\nticker: {ticker}\ndoc_type: sec_filing\nsource: PUBLIC SEC EDGAR\nsource_url: {url}\n"
                f"effective_date: {fdate}\nversion: {version}\nfiscal_period_end: {period}\nclassification: public\n"
                f"allowed_roles: [all]\nsic: {sic}\n---\n\n"
                f"## Item 1A. Risk Factors (excerpt)\n\n{rf.strip()}\n\n## Item 7. MD&A (excerpt)\n\n{mda.strip()}\n")
        p = OUT / f"{ticker}_10K_{period[:4]}.md"
        p.write_text(body)
        out.append(p)
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with httpx.Client(headers=UA, timeout=60, follow_redirects=True) as c:
        for t, cik in ISSUERS.items():
            try:
                for p in fetch(t, cik, c):
                    print(t, p.name, p.stat().st_size)
            except Exception as e:  # report and continue; partial corpus is still useful
                print(t, "ERROR", e, file=sys.stderr)
            time.sleep(0.3)


if __name__ == "__main__":
    main()
