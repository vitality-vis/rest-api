"""Persistence for parsed full text and optional uploaded PDF metadata."""
from __future__ import annotations

import requests

from repositories.supabase.client import get_supabase_settings, pooled_request, service_role_headers

TIMEOUT_SECONDS = 10
COLUMNS = "user_id,paper_id,full_text,page_count,char_count,filename,storage_path,pdf_size_bytes,created_at,updated_at"


class UserPaperFullTextsPersistenceError(RuntimeError):
    pass


def _quoted_filter(value: str) -> str:
    """Quote a PostgREST filter value; requests encodes it for the URL."""
    return '"' + value.replace('\\', '\\\\').replace('"', '\\"') + '"'


def upsert_user_paper_full_text(*, user_id: str, paper_id: str, full_text: str,
                                page_count: int, char_count: int, filename: str | None,
                                storage_path: str | None, pdf_size_bytes: int) -> dict[str, object]:
    response = _request("POST", "user_paper_full_texts",
        params={"on_conflict": "user_id,paper_id"},
        headers={"Prefer": "resolution=merge-duplicates,return=representation"},
        json={"user_id": user_id, "paper_id": paper_id, "full_text": full_text,
              "page_count": page_count, "char_count": char_count, "filename": filename,
              "storage_path": storage_path, "pdf_size_bytes": pdf_size_bytes})
    if response.status_code not in {200, 201}:
        raise UserPaperFullTextsPersistenceError("Could not save parsed paper full text")
    rows = _rows(response)
    if len(rows) != 1:
        raise UserPaperFullTextsPersistenceError("Paper full-text save returned an invalid response")
    return rows[0]


def get_user_paper_full_text(*, user_id: str, paper_id: str) -> dict[str, object] | None:
    response = _request("GET", "user_paper_full_texts", params={"user_id": f"eq.{user_id}",
        "paper_id": f"eq.{paper_id}", "select": COLUMNS, "limit": "1"})
    if response.status_code != 200:
        raise UserPaperFullTextsPersistenceError("Could not load paper full text")
    rows = _rows(response)
    return rows[0] if rows else None


def set_user_paper_storage_path(*, user_id: str, paper_id: str, storage_path: str,
                                expected_updated_at: str) -> bool:
    """Attach an upload only if the full-text row has not been replaced."""
    response = _request("PATCH", "user_paper_full_texts",
        params={"user_id": f"eq.{user_id}", "paper_id": f"eq.{paper_id}",
                "updated_at": f"eq.{expected_updated_at}", "storage_path": "is.null"},
        headers={"Prefer": "return=representation"},
        json={"storage_path": storage_path})
    if response.status_code != 200:
        raise UserPaperFullTextsPersistenceError("Could not attach uploaded PDF storage path")
    return len(_rows(response)) == 1


def get_user_paper_full_texts_for_papers(*, user_id: str, paper_ids: list[str],
                                         include_full_text: bool = True) -> list[dict[str, object]]:
    if not paper_ids:
        return []
    ids = list(dict.fromkeys(paper_ids))
    columns = COLUMNS if include_full_text else COLUMNS.replace("full_text,", "")
    response = _request("GET", "user_paper_full_texts", params={"user_id": f"eq.{user_id}",
        "paper_id": "in.(" + ",".join(_quoted_filter(value) for value in ids) + ")",
        "select": columns})
    if response.status_code != 200:
        raise UserPaperFullTextsPersistenceError("Could not load paper full texts")
    return _rows(response)


def delete_user_paper_full_text(*, user_id: str, paper_id: str) -> dict[str, object] | None:
    existing = get_user_paper_full_text(user_id=user_id, paper_id=paper_id)
    response = _request("DELETE", "user_paper_full_texts", params={"user_id": f"eq.{user_id}",
        "paper_id": f"eq.{paper_id}"}, headers={"Prefer": "return=representation"})
    if response.status_code not in {200, 204}:
        raise UserPaperFullTextsPersistenceError("Could not delete paper full text")
    rows = _rows(response) if response.content else []
    return rows[0] if rows else existing


def _request(method: str, path: str, **kwargs) -> requests.Response:
    settings = get_supabase_settings()
    headers = service_role_headers(settings)
    headers.update(kwargs.pop("headers", {}))
    try:
        return pooled_request(method, f"{settings.url}/rest/v1/{path}", headers=headers,
                              timeout=TIMEOUT_SECONDS, **kwargs)
    except requests.RequestException as error:
        raise UserPaperFullTextsPersistenceError("Could not reach the paper full-text database") from error


def _rows(response: requests.Response) -> list[dict[str, object]]:
    try:
        payload = response.json()
    except ValueError as error:
        raise UserPaperFullTextsPersistenceError("Paper full-text response was invalid") from error
    if not isinstance(payload, list) or not all(isinstance(row, dict) for row in payload):
        raise UserPaperFullTextsPersistenceError("Paper full-text response was invalid")
    return payload
