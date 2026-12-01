"""Document ingestion and chunking (Module A).

Parsers keep a *locator* for every passage so answers can cite evidence precisely:
  PDF  -> page number ("p.2")            via pypdf
  DOCX -> section heading ("§ 3. Escalation") via python-docx
  CSV  -> row range ("rows 1-10")
  MD   -> "## " section heading           (SEC 10-K excerpts, vendor notes)
Azure AI Document Intelligence is the production alternative for layout-aware PDF parsing
(finintel/azure/clients.py); the local parsers are the zero-cost development mode.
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


def parse_pdf(path: Path) -> list[tuple[str, str]]:
    from pypdf import PdfReader
    return [(f"p.{i}", (page.extract_text() or "").strip()) for i, page in enumerate(PdfReader(str(path)).pages, 1)]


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
        text = "\n".join("; ".join(f"{h}: {v}" for h, v in zip(header, r)) for r in block)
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


def chunk_documents(docs: list[Document], words: int = 140, overlap: int = 30) -> list[Chunk]:
    """Sliding word windows inside each section; a chunk never spans two locators, so every
    chunk maps to exactly one page/section for citation."""
    chunks = []
    for d in docs:
        for locator, text in d.sections:
            w = text.split()
            if not w:
                continue
            step = words - overlap
            for j, start in enumerate(range(0, max(len(w) - overlap, 1), step)):
                piece = " ".join(w[start:start + words])
                header = f"{d.title} | {locator}"  # contextual header improves retrieval of short chunks
                chunks.append(Chunk(f"{d.file}#{locator}#{j}", d, locator, f"{header}\n{piece}"))
    return chunks
