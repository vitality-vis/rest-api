"""Unified full-text resolution and line-oriented paper tools."""
from __future__ import annotations

import base64
import re
from typing import Any

from service.paper_registry import (
    LibraryPaperResolutionError,
    ResolvedLibraryPaper,
    resolve_selected_papers,
)

STANDARD_SECTIONS = re.compile(
    r"^(?:abstract|introduction|related work|background|methods?|methodology|"
    r"evaluation|experiments?|results?|discussion|conclusions?|references|"
    r"appendix(?:\s+[A-Z0-9]+)?)$",
    re.I,
)
NUMBERED_SECTION = re.compile(
    r"^(?:\d+(?:\.\d+)*|[IVX]+)\s*[.)]?\s+(.{3,90})$", re.I
)
PAGE_MARKER = re.compile(r"^(?:\[Page\s+(\d+)\]|#{1,6}\s*Page\s+(\d+))$", re.I)


def _page_number(match: re.Match[str]) -> int:
    return int(match.group(1) or match.group(2))


class LibraryFulltextError(RuntimeError):
    pass


def resolve_paper_full_text(
    *, user_id: str | None, paper: ResolvedLibraryPaper
) -> dict[str, Any] | None:
    """Prefer a user's PDF text, then reconstruct corpus Markdown."""
    if user_id and paper.library_paper is not None:
        from repositories.supabase.user_paper_full_texts_repository import (
            get_user_paper_full_text,
        )

        row = get_user_paper_full_text(user_id=user_id, paper_id=paper.paper_id)
        if row and isinstance(row.get("full_text"), str) and row["full_text"].strip():
            return {
                **row,
                "source": "uploaded",
                "can_view_pages": bool(row.get("storage_path")),
            }
    if paper.origin == "corpus" or not paper.paper_id.startswith("user:"):
        from repositories.zilliz.paper_repository import get_corpus_full_text

        full_text = get_corpus_full_text(paper.paper_id)
    else:
        full_text = None
    if isinstance(full_text, str) and full_text.strip():
        return {
            "paper_id": paper.paper_id,
            "full_text": full_text,
            "page_count": sum(bool(PAGE_MARKER.fullmatch(line.strip())) for line in full_text.splitlines()),
            "char_count": len(full_text),
            "storage_path": None,
            "source": "corpus",
            "can_view_pages": False,
        }
    return None


def _selected(
    *, user_id: str | None, project_id: str | None,
    selected_paper_ids: list[str], paper_id: str,
) -> ResolvedLibraryPaper:
    try:
        papers = resolve_selected_papers(
            user_id=user_id, project_id=project_id, paper_ids=[paper_id]
        )
    except LibraryPaperResolutionError as error:
        raise LibraryFulltextError(str(error)) from error
    if not papers:
        raise LibraryFulltextError("Paper is unavailable.")
    return papers[0]


def _paper_text(*, user_id: str | None, paper: ResolvedLibraryPaper) -> dict[str, Any] | None:
    try:
        return resolve_paper_full_text(user_id=user_id, paper=paper)
    except Exception as error:
        if isinstance(error, LibraryFulltextError):
            raise
        raise LibraryFulltextError("Full text is temporarily unavailable.") from error


def _sections(text: str) -> list[dict[str, object]]:
    sections: list[dict[str, object]] = []
    page = 1
    for line_no, line in enumerate(text.splitlines(), 1):
        raw = line.strip()
        page_match = PAGE_MARKER.fullmatch(raw)
        if page_match:
            page = _page_number(page_match)
            continue
        markdown = raw.startswith("#") and bool(re.match(r"^#{1,6}\s+\S", raw))
        clean = re.sub(r"^#{1,6}\s+", "", raw).strip().rstrip(".: ")
        numbered = NUMBERED_SECTION.fullmatch(clean)
        if (
            len(clean) <= 100
            and len(clean.split()) <= 12
            and (markdown or numbered or STANDARD_SECTIONS.fullmatch(clean))
            and not clean.endswith(("?", "!"))
        ):
            sections.append({"line": line_no, "page": page, "heading": clean})
    return sections[:200]


def get_paper_full_text_outline(
    *, user_id: str | None, project_id: str | None,
    selected_paper_ids: list[str], paper_id: str,
) -> dict[str, Any]:
    paper = _selected(
        user_id=user_id, project_id=project_id,
        selected_paper_ids=selected_paper_ids, paper_id=paper_id,
    )
    resolved = _paper_text(user_id=user_id, paper=paper)
    if not resolved:
        return {
            "paper_id": paper_id, "full_text_available": False, "source": None,
            "can_view_pages": False, "total_lines": 0, "total_chars": 0,
            "page_count": 0, "sections": [],
        }
    text = resolved["full_text"]
    return {
        "paper_id": paper_id, "full_text_available": True,
        "source": resolved["source"], "can_view_pages": resolved["can_view_pages"],
        "total_lines": len(text.splitlines()), "total_chars": len(text),
        "page_count": int(resolved.get("page_count") or 0),
        "sections": _sections(text),
    }


def _target_ids(*, selected_paper_ids: list[str], selected_paper_groups: dict[str, list[str]] | None,
                paper_ids: list[str] | None, group: str) -> list[str]:
    if paper_ids is not None:
        if not isinstance(paper_ids, list) or any(not isinstance(pid, str) for pid in paper_ids):
            raise LibraryFulltextError("paper_ids must be an array of paper IDs.")
        normalized = [pid.strip() for pid in paper_ids if pid.strip()]
        if normalized:
            return list(dict.fromkeys(normalized))[:100]
    selected = list(dict.fromkeys(selected_paper_ids))
    groups = selected_paper_groups or {}
    candidates = selected if group == "all" else groups.get(group)
    if candidates is None:
        raise LibraryFulltextError(f"Unknown paper group: {group}.")
    candidates = [paper_id for paper_id in candidates if paper_id in selected]
    return list(dict.fromkeys(candidates))[:100]


def _unsafe_search_pattern(pattern: str) -> bool:
    """Use literal search for backreferences or quantified groups with inner quantifiers."""
    groups: list[bool] = []
    in_class = False
    index = 0
    while index < len(pattern):
        char = pattern[index]
        if char == "\\" and index + 1 < len(pattern):
            if not in_class and pattern[index + 1] in "123456789":
                return True
            index += 2
            continue
        if char == "[" and not in_class:
            in_class = True
        elif char == "]" and in_class:
            in_class = False
        elif not in_class:
            if char == "(":
                groups.append(False)
            elif char == ")" and groups:
                has_quantifier = groups.pop()
                if has_quantifier and index + 1 < len(pattern) and pattern[index + 1] in "+*{":
                    return True
                if has_quantifier and groups:
                    groups[-1] = True
            elif char in "+*{" and groups:
                groups[-1] = True
        index += 1
    return False


def grep_paper_full_text(*, user_id: str | None, project_id: str | None,
                         selected_paper_ids: list[str], selected_paper_groups: dict[str, list[str]] | None,
                         pattern: str, paper_ids: list[str] | None = None, group: str = "all",
                         context_lines: int = 2, max_matches: int = 30) -> dict[str, Any]:
    if not isinstance(pattern, str) or not pattern.strip():
        raise LibraryFulltextError("A search pattern is required.")
    if len(pattern) > 200:
        raise LibraryFulltextError("Search pattern is too long.")
    targets = _target_ids(selected_paper_ids=selected_paper_ids, selected_paper_groups=selected_paper_groups,
                          paper_ids=paper_ids, group=group)
    try:
        regex = re.compile(re.escape(pattern) if _unsafe_search_pattern(pattern) else pattern, re.I)
    except re.error:
        regex = re.compile(re.escape(pattern), re.I)
    try:
        papers = resolve_selected_papers(
            user_id=user_id, project_id=project_id, paper_ids=targets
        )
    except LibraryPaperResolutionError as error:
        raise LibraryFulltextError(str(error)) from error
    uploaded_by_id: dict[str, dict[str, Any]] = {}
    if user_id:
        from repositories.supabase.user_paper_full_texts_repository import get_user_paper_full_texts_for_papers
        library_ids = [paper.paper_id for paper in papers if paper.library_paper is not None]
        if library_ids:
            try:
                rows = get_user_paper_full_texts_for_papers(user_id=user_id, paper_ids=library_ids)
                uploaded_by_id = {str(row["paper_id"]): row for row in rows}
            except Exception as error:
                raise LibraryFulltextError("Full text is temporarily unavailable.") from error
    corpus_by_id: dict[str, str] = {}
    corpus_ids = [
        paper.paper_id for paper in papers
        if (paper.origin == "corpus" or not paper.paper_id.startswith("user:"))
        and not (
            (row := uploaded_by_id.get(paper.paper_id))
            and isinstance(row.get("full_text"), str)
            and row["full_text"].strip()
        )
    ]
    if corpus_ids:
        from repositories.zilliz.paper_repository import get_corpus_full_texts_by_uids

        try:
            corpus_by_id = get_corpus_full_texts_by_uids(corpus_ids)
        except Exception as error:
            raise LibraryFulltextError("Full text is temporarily unavailable.") from error
    matches: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    searched: list[str] = []
    match_limit = max(1, min(int(max_matches), 100))
    context = max(0, min(int(context_lines), 10))
    for paper in papers:
        pid = paper.paper_id
        row = uploaded_by_id.get(pid)
        if row and isinstance(row.get("full_text"), str) and row["full_text"].strip():
            resolved = {**row, "source": "uploaded"}
        else:
            full_text = corpus_by_id.get(pid)
            resolved = (
                {"full_text": full_text, "source": "corpus"}
                if isinstance(full_text, str) and full_text.strip()
                else None
            )
        if not resolved:
            skipped.append({"paper_id": pid, "reason": "full_text_unavailable"})
            continue
        searched.append(pid)
        lines = resolved["full_text"].splitlines()
        page = 1
        for index, line in enumerate(lines):
            page_match = PAGE_MARKER.fullmatch(line.strip())
            if page_match:
                page = _page_number(page_match)
            if regex.search(line):
                left = max(0, index - context)
                right = min(len(lines), index + context + 1)
                matches.append({
                    "paper_id": pid, "source": resolved["source"], "line": index + 1,
                    "page": page, "snippet": "\n".join(lines[left:right])[:1200],
                })
                if len(matches) >= match_limit:
                    break
        if len(matches) >= match_limit:
            break
    return {
        "searched_paper_ids": searched, "skipped_papers": skipped,
        "match_count": len(matches), "truncated": len(matches) >= match_limit,
        "matches": matches,
    }


def read_paper_full_text(*, user_id: str | None, project_id: str | None,
                         selected_paper_ids: list[str], paper_id: str, start_line: int = 1,
                         end_line: int = 160, max_chars: int = 16000) -> dict[str, Any]:
    paper = _selected(user_id=user_id, project_id=project_id, selected_paper_ids=selected_paper_ids, paper_id=paper_id)
    resolved = _paper_text(user_id=user_id, paper=paper)
    if not resolved:
        return {
            "paper_id": paper_id, "full_text_available": False,
            "source": None, "can_view_pages": False, "text": "",
        }
    lines = resolved["full_text"].splitlines()
    start = max(1, int(start_line))
    total = len(lines)
    if start > total:
        return {
            "paper_id": paper_id, "source": resolved["source"],
            "can_view_pages": resolved["can_view_pages"], "start_line": start,
            "end_line": total, "total_lines": total, "has_more": False,
            "next_start_line": None, "text": "",
        }
    end = min(total, max(start, int(end_line)))
    limit = max(1, min(int(max_chars), 32000))
    chunks = []
    returned_end = start - 1
    size = 0
    for number in range(start, end + 1):
        chunk = f"{number}: {lines[number - 1]}"
        added = len(chunk) + (1 if chunks else 0)
        if size + added > limit:
            if not chunks:
                chunks.append(chunk[:limit])
                returned_end = number
            break
        chunks.append(chunk)
        size += added
        returned_end = number
    return {
        "paper_id": paper_id, "source": resolved["source"],
        "can_view_pages": resolved["can_view_pages"], "start_line": start,
        "end_line": returned_end, "total_lines": total,
        "has_more": returned_end < total,
        "next_start_line": returned_end + 1 if returned_end < total else None,
        "text": "\n".join(chunks),
    }


def view_paper_page(*, user_id: str | None, project_id: str | None, selected_paper_ids: list[str],
                    paper_id: str, page: int) -> dict[str, Any]:
    paper = _selected(user_id=user_id, project_id=project_id, selected_paper_ids=selected_paper_ids, paper_id=paper_id)
    resolved = _paper_text(user_id=user_id, paper=paper)
    if not resolved:
        return {
            "contentItems": [{
                "type": "inputText", "text": "Full text is unavailable for this paper."
            }],
            "success": True,
        }
    page = int(page)
    if page < 1 or (resolved["page_count"] and page > resolved["page_count"]):
        raise LibraryFulltextError("page must be within the paper's 1-indexed page range.")
    if not resolved.get("storage_path"):
        message = (
            f"Visual page viewing is unavailable for this {resolved['source']} full text. "
            "Use grep_paper_full_text or read_paper_full_text for text and figure "
            f"captions. [[ID:{paper_id}]]"
        )
        return {
            "contentItems": [{"type": "inputText", "text": message}],
            "success": True,
        }
    if not user_id or not str(resolved["storage_path"]).startswith(f"{user_id}/"):
        raise LibraryFulltextError("This PDF page is unavailable.")
    from repositories.supabase.storage_repository import download_pdf_bytes
    try:
        import fitz
    except ImportError as error:
        raise LibraryFulltextError("PDF page rendering is unavailable on this server.") from error
    try:
        data = download_pdf_bytes(str(resolved["storage_path"]))
        with fitz.open(stream=data, filetype="pdf") as doc:
            if page > len(doc):
                raise LibraryFulltextError("Requested page is outside this PDF.")
            target = doc[page - 1]
            scale = min(2.0, 1600 / max(target.rect.width, target.rect.height, 1))
            pix = target.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
            png = pix.tobytes("png")
    except LibraryFulltextError:
        raise
    except Exception as error:
        raise LibraryFulltextError("Could not render this PDF page. Please try again.") from error
    caption = next(
        (
            line.strip()
            for line in resolved["full_text"].splitlines()
            if re.search(r"\b(fig(?:ure)?|table)\s*\d+", line, re.I)
        ),
        "",
    )
    text = f"Paper {paper_id}, page {page}. {caption}\nCite this paper as [[ID:{paper_id}]]."
    return {
        "contentItems": [
            {"type": "inputText", "text": text},
            {
                "type": "inputImage",
                "imageUrl": "data:image/png;base64," + base64.b64encode(png).decode("ascii"),
            },
        ],
        "success": True,
    }
