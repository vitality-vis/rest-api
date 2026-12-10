"""Extract a small paper record from a PDF and find an existing identity."""
from __future__ import annotations

import re
from pathlib import Path

from service.fulltext import format_pdf_pages
from repositories.zilliz.paper_repository import (
    find_corpus_papers_by_dois, find_corpus_papers_by_title, get_papers_by_ids,
)

DOI_RE = re.compile(r"10\.\d{4,9}/[^\s<>\]\[{}]+", re.IGNORECASE)
YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")


def normalized_doi(value: object) -> str:
    match = DOI_RE.search(str(value or ""))
    return match.group(0).rstrip(".,;:)").casefold() if match else ""


def normalized_title(value: object) -> str:
    return " ".join(str(value or "").split()).casefold()


def extract_pdf_metadata(pdf_bytes: bytes, filename: str) -> dict[str, object]:
    metadata, _, _ = extract_pdf_content(pdf_bytes, filename)
    return metadata


def extract_pdf_content(pdf_bytes: bytes, filename: str) -> tuple[dict[str, object], str, int]:
    """Read metadata and searchable text while the PDF is open once."""
    try:
        import fitz
        with fitz.open(stream=pdf_bytes, filetype="pdf") as document:
            if not len(document):
                raise ValueError("PDF has no pages")
            metadata = document.metadata or {}
            pages = [page.get_text("text") or "" for page in document]
    except Exception as error:
        raise ValueError("This PDF could not be read. Please upload a valid PDF.") from error
    page_text = pages[0]
    full_text = format_pdf_pages(pages)
    lines = [line.strip() for line in page_text.splitlines() if line.strip()]
    heading = next((line for line in lines[:12] if len(line) > 12 and not DOI_RE.search(line)
                    and not YEAR_RE.fullmatch(line)), "")
    title = str(metadata.get("title") or "").strip()
    if not title or title.lower() in {"untitled", "unknown"}:
        title = heading or Path(filename).stem
    title = title[:2000]
    author_text = str(metadata.get("author") or "").strip()
    if not author_text and heading in lines:
        heading_index = lines.index(heading)
        candidate = lines[heading_index + 1] if heading_index + 1 < len(lines) else ""
        if candidate and len(candidate) < 180 and not re.search(r"@|\b(?:university|institute|abstract)\b", candidate, re.IGNORECASE):
            author_text = candidate
    authors = [part.strip() for part in re.split(r"\s*(?:;|\band\b)\s*", author_text) if part.strip()][:50]
    year_match = YEAR_RE.search(str(metadata.get("creationDate") or "") + " " + page_text[:3000])
    abstract_match = re.search(r"\babstract\b[\s:—-]*(.*?)(?:\n\s*\n|\bkeywords\b|\bintroduction\b)", page_text,
                               re.IGNORECASE | re.DOTALL)
    abstract = (abstract_match.group(1) if abstract_match else page_text[:1500]).strip()[:1500]
    extracted = {
        "Title": title, "Abstract": abstract or title, "Authors": authors,
        "Keywords": [], "Source": "", "Year": int(year_match.group()) if year_match else None,
        "CitationCounts": None,
        "doi": normalized_doi(" ".join(str(value or "") for value in metadata.values()) + " " + page_text[:5000]) or None,
        "umap": None,
    }
    return extracted, full_text, len(pages)


def find_matching_paper(metadata: dict[str, object], library_rows: list[dict[str, object]]) -> tuple[str, dict[str, object], bool] | None:
    """Return (ID, display metadata, imported) with DOI taking precedence."""
    doi = normalized_doi(metadata.get("doi"))
    title = normalized_title(metadata.get("Title"))
    def match_library(key: str, target: str):
        if not target:
            return None
        for row in library_rows:
            snapshot = row.get("metadata") or row.get("metadata_snapshot") or {}
            if not isinstance(snapshot, dict):
                continue
            value = normalized_doi(snapshot.get(key)) if key == "doi" else normalized_title(snapshot.get(key))
            if value == target:
                return str(row["paper_id"]), snapshot, row.get("origin") == "user"
        return None

    library_doi = match_library("doi", doi)
    if library_doi:
        return library_doi
    if doi:
        found = find_corpus_papers_by_dois([doi])
        uid = found.get(doi)
        if uid:
            from repositories.zilliz.mappers import paper_to_api_response
            records = get_papers_by_ids([uid])
            if records:
                return uid, paper_to_api_response(records[0]), False
    library_title = match_library("Title", title)
    if library_title:
        return library_title
    if title:
        rows = find_corpus_papers_by_title(str(metadata["Title"]))
        uid = next((str(row["paper_uid"]) for row in rows if normalized_title(row.get("title")) == title), None)
        if uid:
            from repositories.zilliz.mappers import paper_to_api_response
            records = get_papers_by_ids([uid])
            if records:
                return uid, paper_to_api_response(records[0]), False
    return None
