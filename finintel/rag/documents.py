"""Document ingestion and chunking (Module A).

Parsers keep a *locator* for every passage so answers can cite evidence precisely:
  PDF  -> page number ("p.2")            via pypdf
  DOCX -> section heading ("§ 3. Escalation") via python-docx
  CSV  -> row range ("rows 1-10")
  MD   -> "## " section heading           (SEC 10-K excerpts, vendor notes)
A layout-aware OCR/parsing service would be the production upgrade for scanned or complex PDFs;
the local parsers are sufficient for the text-based documents used here.
"""
from __future__ import annotations

import csv
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "data" / "corpus"


@dataclass
class Document:
    doc_id: str
    title: str
    file: str
    doc_type: str
    effective_date: str
    version: int = 1
    classification: str = "internal"
    allowed_roles: list[str] = field(default_factory=lambda: ["all"])
    issuer: str | None = None
    ticker: str | None = None
    source: str = "synthetic"
    synthetic: bool = True
    sections: list[tuple[str, str]] = field(default_factory=list)  # (locator, text)

    def meta(self) -> dict:
        d = asdict(self)
        d.pop("sections")
        return d


@dataclass
class Chunk:
    chunk_id: str
    doc: Document
    locator: str
    text: str


VALUE = re.compile(r"^(?:[-$]?\$?-?[\d,.]+(?:bn|m|%|x)?|n/a|[A-C]{1,3}[+-]?)$")


def linearize_tables(lines: list[str]) -> list[str]:
    """Rebuild tables that pypdf emits one CELL PER LINE into one sentence per row.

    Column count c = 1 + length of the run of value-like cells after the first row label; the
    header is the c lines before that label; rows are accepted while they match the shape
    (text label + c-1 value cells). Rows become "Label: header_1 value_1; header_2 value_2."
    Found during benchmark construction: without this, table numbers merged into one run-on
    string that the answer composer discarded (and the CSV failure D01 had the same cause).
    """
    is_val = lambda x: bool(VALUE.match(x.strip()))  # noqa: E731
    out, i, n = [], 0, len(lines)
    while i < n:
        f = next((k for k in range(i, min(i + 12, n)) if is_val(lines[k])), None)
        if f is None or f - 1 < i or is_val(lines[f - 1]):
            out.append(lines[i]); i += 1
            continue
        run = 0
        while f + run < n and is_val(lines[f + run]):
            run += 1
        c = run + 1
        start_header = f - 1 - c
        if c < 3 or start_header < i:
            out.append(lines[i]); i += 1
            continue
        header = lines[start_header:f - 1]
        out.extend(lines[i:start_header])
        r = f - 1
        rows = 0
        while r + c <= n and not is_val(lines[r]) and all(is_val(x) for x in lines[r + 1:r + c]):
            row = lines[r:r + c]
            out.append(f"{row[0]}: " + "; ".join(f"{h} {v}" for h, v in zip(header[1:], row[1:])) + ".")
            r += c; rows += 1
        if rows == 0:
            out.extend(lines[start_header:f]); i = f
        else:
            i = r
    return out


def parse_pdf(path: Path) -> list[tuple[str, str]]:
    from pypdf import PdfReader
    pages = []
    for i, page in enumerate(PdfReader(str(path)).pages, 1):
        lines = [x.strip() for x in (page.extract_text() or "").splitlines() if x.strip()]
        pages.append((f"p.{i}", "\n".join(linearize_tables(lines))))
    return pages


def parse_docx(path: Path) -> list[tuple[str, str]]:
    from docx import Document as Docx
    sections, head, buf = [], "Preamble", []
    for p in Docx(str(path)).paragraphs:
        if p.style.name.startswith("Heading") or p.style.name == "Title":
            if buf:
                sections.append((f"§ {head}", "\n".join(buf)))
            head, buf = p.text.strip(), []
        elif p.text.strip():
            buf.append(p.text.strip())
    if buf:
        sections.append((f"§ {head}", "\n".join(buf)))
    return sections


def parse_csv(path: Path, rows_per_chunk: int = 8) -> list[tuple[str, str]]:
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header, body = rows[0], rows[1:]
    out = []
    for i in range(0, len(body), rows_per_chunk):
        block = body[i:i + rows_per_chunk]
        text = "\n".join("; ".join(f"{h}: {v}" for h, v in zip(header, r)) + "." for r in block)  # one sentence per row
        out.append((f"rows {i + 1}-{i + len(block)}", text))
    return out


def parse_markdown(text: str) -> tuple[dict, list[tuple[str, str]]]:
    meta = {}
    m = re.match(r"^---\n(.*?)\n---\n", text, re.S)
    if m:
        for line in m.group(1).splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                v = v.strip()
                meta[k.strip()] = [x.strip() for x in v.strip("[]").split(",")] if v.startswith("[") else v
        text = text[m.end():]
    parts = re.split(r"^## (.+)$", text, flags=re.M)
    sections = []
    if parts[0].strip():
        sections.append(("§ Preamble", parts[0].strip()))
    for i in range(1, len(parts), 2):
        sections.append((f"§ {parts[i].strip()}", parts[i + 1].strip()))
    return meta, sections


def load_corpus() -> list[Document]:
    docs: list[Document] = []
    syn_meta = json.loads((CORPUS / "synthetic" / "metadata.json").read_text())
    # sub-corpora: research/ (second-generation credit research), re/ (real estate, sixth round)
    for sub in ("research", "re"):
        sub_meta = CORPUS / "synthetic" / sub / "metadata.json"
        if sub_meta.exists():
            syn_meta.update(json.loads(sub_meta.read_text()))
    for fname, m in syn_meta.items():
        path = CORPUS / "synthetic" / fname
        if path.suffix == ".pdf":
            sections = parse_pdf(path)
        elif path.suffix == ".docx":
            sections = parse_docx(path)
        elif path.suffix == ".csv":
            sections = parse_csv(path)
        else:
            sections = parse_markdown(path.read_text())[1]
        docs.append(Document(doc_id=m["doc_id"], title=m["title"], file=f"synthetic/{fname}", doc_type=m["doc_type"],
                             effective_date=m["effective_date"], version=int(m.get("version", 1)),
                             classification=m.get("classification", "internal"), allowed_roles=m.get("allowed_roles", ["all"]),
                             issuer=m.get("issuer"), ticker=m.get("ticker"), source=m.get("source", "synthetic"),
                             synthetic=True, sections=sections))
    for path in sorted((CORPUS / "public_sec").glob("*.md")):
        meta, sections = parse_markdown(path.read_text())
        docs.append(Document(doc_id=meta["doc_id"], title=meta["title"], file=f"public_sec/{path.name}", doc_type="sec_filing",
                             effective_date=meta["effective_date"], version=int(meta.get("version", 1)), classification="public",
                             allowed_roles=["all"], issuer=meta.get("issuer"), ticker=meta.get("ticker"),
                             source=meta.get("source_url", "SEC EDGAR"), synthetic=False, sections=sections))
    return docs


SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9$(\"'])")


def _fixed(words: list[str], size: int, overlap: int) -> list[str]:
    step = max(size - overlap, 1)
    return [" ".join(words[s:s + size]) for s in range(0, max(len(words) - overlap, 1), step)]


def _sentence_pack(text: str, size: int, overlap_sentences: int = 1) -> list[str]:
    """Pack whole sentences until `size` words; next chunk starts with the last sentence(s)."""
    sents = []
    for x in SENT_SPLIT.split(" ".join(text.split())):
        xw = x.split()
        if len(xw) > size:  # unpunctuated runs (10-K bullet lists) would create giant chunks
            sents.extend(_fixed(xw, size, 0))
        elif xw:
            sents.append(x.strip())
    chunks, cur, n = [], [], 0
    for s in sents:
        w = len(s.split())
        if cur and n + w > size:
            chunks.append(" ".join(cur))
            cur = cur[-overlap_sentences:] if overlap_sentences else []
            n = sum(len(x.split()) for x in cur)
        cur.append(s); n += w
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def chunk_documents(docs: list[Document], words: int = 140, overlap: int = 30, strategy: str = "fixed") -> list[Chunk]:
    """Chunking strategies (chunks never cross a page/section, so every chunk cites ONE locator):
       fixed    : sliding windows of `words` with `overlap` words shared between neighbours
       sentence : whole sentences packed up to `words`, one sentence of overlap
       section  : one chunk per section; sections longer than `words` fall back to fixed windows
    A contextual header (document title | locator) is prepended to every chunk."""
    chunks = []
    for d in docs:
        for locator, text in d.sections:
            w = text.split()
            if not w:
                continue
            if strategy == "fixed":
                pieces = _fixed(w, words, overlap)
            elif strategy == "sentence":
                pieces = _sentence_pack(text, words)
            elif strategy == "section":
                pieces = [" ".join(w)] if len(w) <= words else _fixed(w, words, overlap)
            else:
                raise ValueError(strategy)
            for j, piece in enumerate(pieces):
                chunks.append(Chunk(f"{d.file}#{locator}#{j}", d, locator, f"{d.title} | {locator}\n{piece}"))
    return chunks
