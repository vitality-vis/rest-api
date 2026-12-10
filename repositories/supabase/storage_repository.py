"""Small pooled REST client for private Supabase Storage objects."""
from __future__ import annotations

from urllib.parse import quote

import requests

import config
from repositories.supabase.client import get_supabase_settings, pooled_request, service_role_headers

TIMEOUT_SECONDS = 30


class StorageRepositoryError(RuntimeError):
    pass


def _url(path: str, bucket: str) -> str:
    safe_path = "/".join(quote(part, safe="") for part in path.split("/"))
    return f"{get_supabase_settings().url}/storage/v1/object/{quote(bucket, safe='')}/{safe_path}"


def upload_pdf_bytes(storage_path: str, pdf_bytes: bytes, *, bucket: str | None = None) -> None:
    settings = get_supabase_settings()
    headers = service_role_headers(settings)
    headers.update({"Content-Type": "application/pdf", "x-upsert": "true"})
    _request("POST", _url(storage_path, bucket or config.SUPABASE_PDF_STORAGE_BUCKET),
             headers=headers, data=pdf_bytes)


def download_pdf_bytes(storage_path: str, *, bucket: str | None = None) -> bytes:
    response = _request("GET", _url(storage_path, bucket or config.SUPABASE_PDF_STORAGE_BUCKET))
    return response.content


def delete_storage_object(storage_path: str, *, bucket: str | None = None) -> None:
    try:
        _request("DELETE", _url(storage_path, bucket or config.SUPABASE_PDF_STORAGE_BUCKET))
    except StorageRepositoryError as error:
        if getattr(error, "status_code", None) == 404:
            return
        raise


def _request(method: str, url: str, **kwargs) -> requests.Response:
    settings = get_supabase_settings()
    headers = service_role_headers(settings)
    headers.update(kwargs.pop("headers", {}))
    try:
        response = pooled_request(method, url, headers=headers, timeout=TIMEOUT_SECONDS, **kwargs)
    except requests.RequestException as error:
        raise StorageRepositoryError("Could not reach PDF storage") from error
    if response.status_code not in ({200, 201} if method in {"POST", "GET"} else {200, 204}):
        error = StorageRepositoryError("PDF storage request failed")
        error.status_code = response.status_code
        raise error
    return response
