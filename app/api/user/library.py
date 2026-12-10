"""Authenticated API endpoints for a user's personal paper library."""

from __future__ import annotations

import json
import math
import tempfile
from concurrent.futures import ThreadPoolExecutor
from typing import BinaryIO
from uuid import UUID, uuid4

from flask import Blueprint, Response, current_app, jsonify, request, stream_with_context
from flask_cors import cross_origin
from werkzeug.datastructures import FileStorage

import config
from repositories.supabase.auth import (
    SupabaseAuthenticationError,
    SupabaseConfigurationError,
    verify_access_token,
)
from repositories.supabase.project_papers_repository import (
    ProjectPaperNotFoundError, ProjectPapersPersistenceError, add_project_paper,
    has_any_membership, list_project_papers, remove_project_paper,
    update_project_paper_tags,
)
from repositories.supabase.projects_repository import (
    ProjectNotFoundError, ProjectsPersistenceError, get_project,
)
from repositories.supabase.user_papers_repository import (
    UserPaperNotFoundError,
    UserPapersPersistenceError,
    clear_user_paper_file,
    delete_user_paper,
    get_user_paper,
    get_user_papers_by_ids,
    import_user_papers,
    list_user_papers,
    save_user_paper,
    save_user_papers,
    upsert_user_paper_file,
)
from repositories.supabase.user_paper_full_texts_repository import (
    UserPaperFullTextsPersistenceError, get_user_paper_full_text,
)
from service.fulltext import (
    LibraryIndexError, LibraryIndexPersistenceError,
    detach_user_paper_file, store_uploaded_paper,
)
from service.paper_registry import LibraryPaperResolutionError, resolve_library_rows
from service.pdf_ingest import extract_pdf_content, find_bm25_match_or_enrich_metadata, find_matching_paper
from repositories.zilliz.paper_repository import RepositoryUnavailableError


library_bp = Blueprint("library", __name__)

MAX_PAPER_ID_LENGTH = 1024
MAX_DOI_LENGTH = 512
MAX_TITLE_LENGTH = 2_000
MAX_ABSTRACT_LENGTH = 100_000
MAX_SOURCE_LENGTH = 2_000
MAX_LIST_ITEMS = 500
MAX_LIST_ITEM_LENGTH = 2_000
MAX_BULK_SAVE_PAPERS = 100
MAX_IMPORT_ITEMS = 100
MAX_RAW_METADATA_BYTES = 512 * 1024
MAX_RAW_FORMAT_LENGTH = 64
MAX_PAPER_TAGS = 20
MAX_PAPER_TAG_LENGTH = 64
PDF_MAGIC = b"%PDF-"
READ_CHUNK_BYTES = 64 * 1024
SPOOLED_PDF_MEMORY_BYTES = 8 * 1024 * 1024


def _pdf_max_bytes() -> int:
    return config.LIBRARY_PDF_MAX_BYTES


def _get_authenticated_user_id() -> str:
    authorization = request.headers.get("Authorization")
    if not authorization:
        raise SupabaseAuthenticationError("Missing authorization header")
    scheme, _, access_token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not access_token.strip():
        raise SupabaseAuthenticationError("Malformed authorization header")
    return verify_access_token(access_token.strip())


def _validate_paper_id(value: str) -> str:
    if not isinstance(value, str) or not value or len(value) > MAX_PAPER_ID_LENGTH:
        raise ValueError("paper_id is invalid")
    if any(character.isspace() or ord(character) < 32 for character in value):
        raise ValueError("paper_id is invalid")
    return value


def _bounded_text(value: object, field_name: str, maximum: int) -> str:
    if not isinstance(value, str) or len(value) > maximum:
        raise ValueError(f"{field_name} is invalid")
    return value


def _string_list(value: object, field_name: str) -> list[str]:
    if not isinstance(value, list) or len(value) > MAX_LIST_ITEMS:
        raise ValueError(f"{field_name} is invalid")
    return [_bounded_text(item, field_name, MAX_LIST_ITEM_LENGTH) for item in value]


def _validate_tags(value: object) -> list[str]:
    if not isinstance(value, list) or len(value) > MAX_PAPER_TAGS:
        raise ValueError(f"tags must contain at most {MAX_PAPER_TAGS} items")

    tags: list[str] = []
    normalized_tags: set[str] = set()
    for value_item in value:
        if not isinstance(value_item, str):
            raise ValueError("tags must contain strings")
        tag = value_item.strip()
        if not tag or len(tag) > MAX_PAPER_TAG_LENGTH:
            raise ValueError(
                f"each tag must contain between 1 and {MAX_PAPER_TAG_LENGTH} characters"
            )
        normalized_tag = tag.casefold()
        if normalized_tag not in normalized_tags:
            normalized_tags.add(normalized_tag)
            tags.append(tag)
    return tags


def _nullable_integer(value: object, field_name: str) -> int | None:
    """Accept ints or whole-number floats (Zilliz/JSON may surface either)."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{field_name} is invalid")
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value) and value == int(value):
        return int(value)
    raise ValueError(f"{field_name} is invalid")


def _metadata_paper_id(value: object) -> str:
    """Normalise body ID to the string form used in path params and filters."""
    if isinstance(value, bool) or value is None:
        raise ValueError("Paper metadata ID must match paper_id")
    if isinstance(value, str):
        return value
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float) and math.isfinite(value) and value == int(value):
        return str(int(value))
    raise ValueError("Paper metadata ID must match paper_id")


def _nullable_coordinate(value: object, field_name: str) -> dict[str, object] | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError(f"{field_name} is invalid")
    coordinates: dict[str, object] = {}
    for axis in ("x", "y"):
        coordinate = value.get(axis)
        if isinstance(coordinate, bool) or not isinstance(coordinate, (int, float)):
            raise ValueError(f"{field_name} is invalid")
        coordinate = float(coordinate)
        if not math.isfinite(coordinate):
            raise ValueError(f"{field_name} is invalid")
        coordinates[axis] = coordinate
    embedding_model = value.get("embedding_model")
    if embedding_model is not None:
        if not isinstance(embedding_model, str) or not embedding_model.strip():
            raise ValueError(f"{field_name} is invalid")
        coordinates["embedding_model"] = embedding_model
    return coordinates


def _has_valid_doi(value: dict[str, object]) -> bool:
    """Whether this paper can be rehydrated from the canonical catalog by DOI."""
    doi = value.get("doi")
    if doi is None:
        return False
    if not isinstance(doi, str) or len(doi) > MAX_DOI_LENGTH:
        raise ValueError("doi is invalid")
    return bool(doi.strip())


def _validate_metadata_snapshot(value: object, paper_id: str) -> dict[str, object] | None:
    """Return a fallback snapshot only for papers that do not have a DOI."""
    if not isinstance(value, dict):
        raise ValueError("Paper metadata must be an object")

    # Ignore response-only retrieval scores from paper_to_api_response.
    if _metadata_paper_id(value.get("ID")) != paper_id:
        raise ValueError("Paper metadata ID must match paper_id")

    # DOI-backed papers are resolved from the current catalog when a library is
    # loaded, so avoid persisting duplicate metadata. Papers without a DOI keep
    # this snapshot as their display fallback.
    if _has_valid_doi(value):
        return None

    return {
        "ID": paper_id,
        "Title": _bounded_text(value.get("Title"), "Title", MAX_TITLE_LENGTH),
        "Abstract": _bounded_text(value.get("Abstract"), "Abstract", MAX_ABSTRACT_LENGTH),
        "Authors": _string_list(value.get("Authors"), "Authors"),
        "Keywords": _string_list(value.get("Keywords"), "Keywords"),
        "Source": _bounded_text(value.get("Source"), "Source", MAX_SOURCE_LENGTH),
        "Year": _nullable_integer(value.get("Year"), "Year"),
        "CitationCounts": _nullable_integer(value.get("CitationCounts"), "CitationCounts"),
        "umap": _nullable_coordinate(value.get("umap"), "umap"),
    }


def _require_authenticated_user_id() -> tuple[str | None, Response | None]:
    try:
        return _get_authenticated_user_id(), None
    except SupabaseConfigurationError:
        current_app.logger.error("Supabase is not configured for the library")
        return None, Response("Library is unavailable", status=503, mimetype="text/plain")
    except SupabaseAuthenticationError:
        return None, Response("Unauthorized", status=401, mimetype="text/plain")


def _resolve_project(*, user_id: str, project_id: str):
    try:
        project = get_project(user_id=user_id, project_id=project_id)
    except ProjectNotFoundError:
        return None, Response("Project not found", status=404, mimetype="text/plain")
    except ProjectsPersistenceError as error:
        current_app.logger.error("Could not resolve library project: %s", error)
        return None, Response("Library is unavailable", status=503, mimetype="text/plain")
    return project, None


def _add_memberships(*, user_id: str, project_id: str, papers: list[dict[str, object]]) -> None:
    for paper in papers:
        asset_id = paper.get("id")
        if not isinstance(asset_id, str):
            raise ProjectPapersPersistenceError("Saved paper has no asset ID")
        add_project_paper(user_id=user_id, project_id=project_id, user_paper_id=asset_id)


def _save_response(paper: dict[str, object]) -> dict[str, object]:
    """Return the compact representation defined by the PUT /saved contract."""
    snapshot = paper.get("metadata_snapshot")
    title = snapshot.get("Title") if isinstance(snapshot, dict) else None
    return {
        "id": paper.get("id"),
        "paper_id": paper.get("paper_id"),
        "title": title,
        "is_saved": True,
        "azure_file_id": paper.get("azure_file_id"),
    }


def _file_response(paper: dict[str, object]) -> dict[str, object]:
    return {
        "paper_id": paper.get("paper_id"),
        "azure_file_id": paper.get("azure_file_id"),
        "filename": paper.get("uploaded_filename"),
        "bytes": paper.get("uploaded_bytes"),
        "uploaded_at": paper.get("uploaded_at"),
        "vs_file_status": paper.get("vs_file_status"),
        "vs_last_error": paper.get("vs_last_error"),
    }


def _validate_bulk_save_papers(value: object) -> list[tuple[str, dict[str, object]]]:
    if not isinstance(value, dict) or not isinstance(value.get("papers"), list):
        raise ValueError("papers must be an array")
    papers = value["papers"]
    if not papers or len(papers) > MAX_BULK_SAVE_PAPERS:
        raise ValueError(f"papers must contain between 1 and {MAX_BULK_SAVE_PAPERS} items")

    validated: list[tuple[str, dict[str, object] | None]] = []
    paper_ids: set[str] = set()
    for paper in papers:
        if not isinstance(paper, dict):
            raise ValueError("Paper metadata must be an object")
        paper_id = _validate_paper_id(_metadata_paper_id(paper.get("ID")))
        if paper_id in paper_ids:
            raise ValueError("papers must not contain duplicate IDs")
        paper_ids.add(paper_id)
        validated.append((paper_id, _validate_metadata_snapshot(paper, paper_id)))
    return validated


def _required_import_text(value: object, field_name: str, maximum: int) -> str:
    text = _bounded_text(value, field_name, maximum).strip()
    if not text:
        raise ValueError(f"{field_name} is required")
    return text


def _optional_import_text(value: object, field_name: str, maximum: int) -> str:
    if value is None:
        return ""
    return _bounded_text(value, field_name, maximum).strip()


def _optional_import_string_list(value: object, field_name: str) -> list[str]:
    if value is None:
        return []
    return [item.strip() for item in _string_list(value, field_name) if item.strip()]


def _validate_user_import_id(value: object) -> str:
    if not isinstance(value, str) or not value.startswith("user:"):
        raise ValueError("Imported paper ID must use the user:<uuid> format")
    raw_uuid = value.removeprefix("user:")
    try:
        parsed = UUID(raw_uuid)
    except (TypeError, ValueError, AttributeError) as error:
        raise ValueError("Imported paper ID must use the user:<uuid> format") from error
    if parsed.version != 4 or str(parsed) != raw_uuid:
        raise ValueError("Imported paper ID must use the user:<uuid> format")
    return value


def _validate_import_raw(value: object) -> dict[str, object] | None:
    """Validate a bounded source-payload envelope without interpreting it."""
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("raw must be an object")

    format_name = value.get("format")
    if (
        not isinstance(format_name, str)
        or not format_name.strip()
        or len(format_name) > MAX_RAW_FORMAT_LENGTH
    ):
        raise ValueError("raw.format is invalid")
    if "payload" not in value:
        raise ValueError("raw.payload is required")

    raw = {"format": format_name.strip(), "payload": value["payload"]}
    parser_version = value.get("parser_version")
    if parser_version is not None:
        raw["parser_version"] = _bounded_text(
            parser_version, "raw.parser_version", MAX_RAW_FORMAT_LENGTH
        ).strip()

    try:
        encoded = json.dumps(raw, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise ValueError("raw is not JSON serializable") from error
    if len(encoded) > MAX_RAW_METADATA_BYTES:
        raise ValueError("raw exceeds the 512 KiB limit")
    return raw


def _validate_user_import_item(value: object) -> tuple[str, dict[str, object], dict[str, object] | None]:
    """Map one normalized import item into its immutable library snapshot."""
    if not isinstance(value, dict):
        raise ValueError("Import item must be an object")
    paper = value.get("paper")
    if not isinstance(paper, dict):
        raise ValueError("paper must be an object")

    requested_id = paper.get("ID")
    paper_id = (
        _validate_user_import_id(requested_id)
        if requested_id is not None
        else f"user:{uuid4()}"
    )
    doi = paper.get("doi")
    if doi is not None:
        doi = _bounded_text(doi, "doi", MAX_DOI_LENGTH).strip() or None

    snapshot: dict[str, object] = {
        "ID": paper_id,
        "Title": _required_import_text(paper.get("title"), "title", MAX_TITLE_LENGTH),
        "Abstract": _required_import_text(
            paper.get("abstract"), "abstract", MAX_ABSTRACT_LENGTH
        ),
        "Authors": _optional_import_string_list(paper.get("authors"), "authors"),
        "Keywords": _optional_import_string_list(paper.get("keywords"), "keywords"),
        "Source": _optional_import_text(paper.get("source"), "source", MAX_SOURCE_LENGTH),
        "Year": _nullable_integer(paper.get("year"), "year"),
        "CitationCounts": None,
        "doi": doi,
        "umap": None,
    }
    return paper_id, snapshot, _validate_import_raw(value.get("raw"))


def _parse_saved_only_query() -> bool:
    raw = request.args.get("saved")
    if raw is None:
        return False
    if raw.lower() in {"1", "true", "yes"}:
        return True
    if raw.lower() in {"0", "false", "no"}:
        return False
    raise ValueError("saved must be a boolean")


def _read_and_validate_pdf(upload: FileStorage, maximum_bytes: int) -> tuple[tempfile.SpooledTemporaryFile, int, str]:
    """Stream the upload into a spooled file while checking PDF magic and size."""
    content_type = (upload.mimetype or "").split(";", 1)[0].strip().lower()
    if content_type and content_type not in {"application/pdf", "application/x-pdf", "application/octet-stream"}:
        raise UnsupportedMediaType("Only PDF uploads are supported")

    filename = upload.filename or "upload.pdf"
    if not filename.lower().endswith(".pdf"):
        filename = f"{filename}.pdf"

    spooled: tempfile.SpooledTemporaryFile = tempfile.SpooledTemporaryFile(
        max_size=SPOOLED_PDF_MEMORY_BYTES
    )
    total = 0
    header = b""

    stream: BinaryIO = upload.stream
    while True:
        chunk = stream.read(READ_CHUNK_BYTES)
        if not chunk:
            break
        if len(header) < len(PDF_MAGIC):
            needed = len(PDF_MAGIC) - len(header)
            header += chunk[:needed]
            if len(header) >= len(PDF_MAGIC) and not header.startswith(PDF_MAGIC):
                spooled.close()
                raise UnsupportedMediaType("Only PDF uploads are supported")
        total += len(chunk)
        if total > maximum_bytes:
            spooled.close()
            raise PayloadTooLarge("PDF exceeds the configured size limit")
        spooled.write(chunk)

    if total == 0 or not header.startswith(PDF_MAGIC):
        spooled.close()
        raise UnsupportedMediaType("Only PDF uploads are supported")

    spooled.seek(0)
    return spooled, total, filename


class UnsupportedMediaType(ValueError):
    """Raised when the upload is not a PDF."""


class PayloadTooLarge(ValueError):
    """Raised when the upload exceeds the configured limit."""


@library_bp.route("/library/papers", methods=["GET"])
@library_bp.route("/projects/<project_id>/library/papers", methods=["GET"])
@cross_origin()
def get_library_papers(project_id: str | None = None):
    """List project shelf memberships, or user-level assets when unscoped.

    The unscoped response supports upload/import asset management and does not
    represent shelf membership; project shelves come only from ``project_papers``.
    """
    user_id, error_response = _require_authenticated_user_id()
    if error_response is not None:
        return error_response
    try:
        _parse_saved_only_query()
    except ValueError as error:
        return jsonify({"error": str(error)}), 400
    try:
        if project_id is None:
            library_papers = list_user_papers(user_id=user_id)
        else:
            project, project_error = _resolve_project(user_id=user_id, project_id=project_id)
            if project_error is not None:
                return project_error
            library_papers = list_project_papers(user_id=user_id, project_id=str(project["id"]))
    except (UserPapersPersistenceError, ProjectPapersPersistenceError) as error:
        current_app.logger.error("Could not load library papers: %s", error)
        return Response("Library is unavailable", status=503, mimetype="text/plain")
    try:
        resolved_papers = resolve_library_rows(library_papers=library_papers)
    except LibraryPaperResolutionError as error:
        current_app.logger.error("Could not resolve library papers: %s", error)
        return Response("Library metadata is unavailable", status=503, mimetype="text/plain")

    return jsonify(
        {
            "papers": [
                {
                    "paper_id": paper.paper_id,
                    "origin": paper.origin,
                    "metadata": paper.metadata,
                    "is_saved": project_id is not None,
                    "tags": paper.library_paper.get("tags") or [],
                    "azure_file_id": paper.library_paper.get("azure_file_id"),
                    "uploaded_filename": paper.library_paper.get("uploaded_filename"),
                    "uploaded_bytes": paper.library_paper.get("uploaded_bytes"),
                    "uploaded_at": paper.library_paper.get("uploaded_at"),
                    "vs_file_status": paper.library_paper.get("vs_file_status"),
                    "vs_last_error": paper.library_paper.get("vs_last_error"),
                    "created_at": paper.library_paper.get("created_at"),
                    "updated_at": paper.library_paper.get("updated_at"),
                }
                for paper in resolved_papers
            ]
        }
    )


@library_bp.route("/projects/<project_id>/library/papers/saved", methods=["POST"])
@cross_origin()
def post_library_papers_saved(project_id: str):
    user_id, error_response = _require_authenticated_user_id()
    if error_response is not None:
        return error_response
    try:
        papers = _validate_bulk_save_papers(request.get_json(silent=True))
    except ValueError as error:
        return jsonify({"error": str(error)}), 400

    project, project_error = _resolve_project(user_id=user_id, project_id=project_id)
    if project_error is not None:
        return project_error
    try:
        saved_papers = save_user_papers(user_id=user_id, papers=papers)
        _add_memberships(user_id=user_id, project_id=str(project["id"]), papers=saved_papers)
    except (UserPapersPersistenceError, ProjectPapersPersistenceError) as error:
        current_app.logger.error("Could not bulk-save library papers: %s", error)
        return Response("Library is unavailable", status=503, mimetype="text/plain")
    return jsonify({"papers": [_save_response(paper) for paper in saved_papers]})


@library_bp.route("/projects/<project_id>/library/papers/unsave", methods=["POST"])
@cross_origin()
def post_library_papers_unsave(project_id: str):
    user_id, error_response = _require_authenticated_user_id()
    if error_response is not None:
        return error_response
    payload = request.get_json(silent=True)
    paper_ids = payload.get("paper_ids") if isinstance(payload, dict) else None
    if not isinstance(paper_ids, list) or not paper_ids or len(paper_ids) > MAX_BULK_SAVE_PAPERS:
        return jsonify({"error": f"paper_ids must contain between 1 and {MAX_BULK_SAVE_PAPERS} IDs"}), 400
    try:
        normalized_ids = [_validate_paper_id(_metadata_paper_id(paper_id)) for paper_id in paper_ids]
    except ValueError as error:
        return jsonify({"error": str(error)}), 400
    if len(set(normalized_ids)) != len(normalized_ids):
        return jsonify({"error": "paper_ids must not contain duplicates"}), 400
    project, project_error = _resolve_project(user_id=user_id, project_id=project_id)
    if project_error is not None:
        return project_error
    try:
        assets = {str(row.get("paper_id")): row for row in get_user_papers_by_ids(user_id=user_id, paper_ids=normalized_ids)}
        if set(assets) != set(normalized_ids):
            raise UserPaperNotFoundError()
        for paper_id in normalized_ids:
            asset_id = assets[paper_id].get("id")
            if not isinstance(asset_id, str) or not remove_project_paper(
                user_id=user_id, project_id=str(project["id"]), user_paper_id=asset_id
            ):
                raise UserPaperNotFoundError()
    except UserPaperNotFoundError:
        return Response("Not found", status=404, mimetype="text/plain")
    except (UserPapersPersistenceError, ProjectPapersPersistenceError) as error:
        current_app.logger.error("Could not bulk-unsave library papers: %s", error)
        return Response("Library is unavailable", status=503, mimetype="text/plain")
    return jsonify({"paper_ids": normalized_ids})


@library_bp.route("/projects/<project_id>/library/papers/import", methods=["POST"])
@cross_origin()
def post_library_papers_import(project_id: str):
    """Import normalized user-supplied paper metadata to the personal library.

    Each valid item receives a permanent ``user:`` ID and snapshot. This is
    deliberately separate from the corpus ``/saved`` APIs: imported DOI-backed
    papers must retain their own metadata rather than relying on catalog hydrate.
    """
    user_id, error_response = _require_authenticated_user_id()
    if error_response is not None:
        return error_response

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
        return jsonify({"error": "items must be an array"}), 400
    items = payload["items"]
    if not items or len(items) > MAX_IMPORT_ITEMS:
        return jsonify(
            {"error": f"items must contain between 1 and {MAX_IMPORT_ITEMS} items"}
        ), 400

    project, project_error = _resolve_project(user_id=user_id, project_id=project_id)
    if project_error is not None:
        return project_error

    results: list[dict[str, object]] = []
    valid_items: list[dict[str, object]] = []
    seen_ids: set[str] = set()
    for index, item in enumerate(items):
        try:
            paper_id, snapshot, raw = _validate_user_import_item(item)
            if paper_id in seen_ids:
                raise ValueError("items must not contain duplicate user paper IDs")
            seen_ids.add(paper_id)
            valid_items.append(
                {
                    "index": index,
                    "paper_id": paper_id,
                    "metadata_snapshot": snapshot,
                    "metadata_raw": raw,
                }
            )
        except ValueError as error:
            results.append({"index": index, "status": "invalid", "reason": str(error)})

    if valid_items:
        try:
            persisted = import_user_papers(
                user_id=user_id, papers=valid_items
            )
            if len(persisted) != len(valid_items):
                raise UserPapersPersistenceError(
                    "User paper import returned an unexpected row count"
                )
            _add_memberships(
                user_id=user_id,
                project_id=str(project["id"]),
                papers=persisted,
            )
        except (UserPapersPersistenceError, ProjectPapersPersistenceError) as error:
            current_app.logger.error("Could not import library papers: %s", error)
            return Response("Library is unavailable", status=503, mimetype="text/plain")

        results.extend(
            {
                "index": item["index"],
                "status": "imported",
                "paper_id": item["paper_id"],
                "paper": item["metadata_snapshot"],
            }
            for item in valid_items
        )

    return jsonify({"results": sorted(results, key=lambda result: int(result["index"]))})


@library_bp.route("/projects/<project_id>/library/papers/ingest-pdf", methods=["POST"])
@cross_origin()
def post_library_paper_ingest_pdf(project_id: str):
    user_id, error_response = _require_authenticated_user_id()
    if error_response is not None:
        return error_response
    project, project_error = _resolve_project(user_id=user_id, project_id=project_id)
    if project_error is not None:
        return project_error
    upload = request.files.get("file")
    if upload is None or not upload.filename:
        return jsonify({"error": "file is required"}), 400
    try:
        spooled, _, filename = _read_and_validate_pdf(upload, _pdf_max_bytes())
        try:
            pdf_bytes = spooled.read()
        finally:
            spooled.close()
    except UnsupportedMediaType as error:
        return Response(str(error), status=415, mimetype="text/plain")
    except PayloadTooLarge as error:
        return Response(str(error), status=413, mimetype="text/plain")
    except (UserPapersPersistenceError, ProjectPapersPersistenceError,
            LibraryIndexPersistenceError, LibraryPaperResolutionError,
            RepositoryUnavailableError) as error:
        current_app.logger.error("Could not ingest library PDF: %s", error)
        return Response("Library is unavailable", status=503, mimetype="text/plain")
    except (ValueError, LibraryIndexError) as error:
        return Response(str(error), status=422, mimetype="text/plain")

    events = _ingest_pdf_events(user_id, str(project["id"]), pdf_bytes, filename)
    if request.args.get("stream") == "1" or "application/x-ndjson" in request.headers.get("Accept", ""):
        def stream():
            try:
                for event in events:
                    yield json.dumps(event, ensure_ascii=False) + "\n"
            except (UserPapersPersistenceError, ProjectPapersPersistenceError,
                    LibraryIndexPersistenceError, LibraryPaperResolutionError,
                    RepositoryUnavailableError) as error:
                current_app.logger.error("Could not ingest library PDF: %s", error)
                yield json.dumps({"type": "error", "error": "Library is unavailable"}) + "\n"
            except (ValueError, LibraryIndexError) as error:
                yield json.dumps({"type": "error", "error": str(error)}) + "\n"
            except Exception:
                current_app.logger.exception("Could not ingest library PDF")
                yield json.dumps({"type": "error", "error": "Could not ingest PDF"}) + "\n"

        response = Response(stream_with_context(stream()), mimetype="application/x-ndjson")
        response.headers["Cache-Control"] = "no-cache"
        response.headers["X-Accel-Buffering"] = "no"
        return response

    try:
        done = next(event for event in events if event["type"] == "done")
        return jsonify({key: done[key] for key in ("status", "paper", "file")})
    except (UserPapersPersistenceError, ProjectPapersPersistenceError,
            LibraryIndexPersistenceError, LibraryPaperResolutionError,
            RepositoryUnavailableError) as error:
        current_app.logger.error("Could not ingest library PDF: %s", error)
        return Response("Library is unavailable", status=503, mimetype="text/plain")
    except (ValueError, LibraryIndexError) as error:
        return Response(str(error), status=422, mimetype="text/plain")


def _ingest_pdf_events(user_id: str, project_id: str, pdf_bytes: bytes, filename: str):
    yield {"type": "stage", "stage": "extracting", "label": "Extracting PDF text…"}
    metadata, full_text, page_count = extract_pdf_content(pdf_bytes, filename)
    yield {"type": "stage", "stage": "matching", "label": "Matching paper in library & corpus…"}
    library_rows = list_user_papers(user_id=user_id)
    match = find_matching_paper(metadata, library_rows)
    if match is None:
        match = find_bm25_match_or_enrich_metadata(metadata, full_text, filename)
    yield {"type": "stage", "stage": "saving", "label": "Saving full text to library…"}
    if match:
        paper_id, paper_metadata, imported = match
        existing = next((row for row in library_rows if str(row.get("paper_id")) == paper_id), None)
        if existing is None:
            snapshot = _validate_metadata_snapshot(paper_metadata, paper_id)
            asset, _ = save_user_paper(user_id=user_id, paper_id=paper_id,
                                       metadata_snapshot=snapshot)
        else:
            asset = existing
        status = "matched"
    else:
        paper_id = f"user:{uuid4()}"
        paper_metadata = {"ID": paper_id, **metadata}
        persisted = import_user_papers(user_id=user_id, papers=[{
            "index": 0, "paper_id": paper_id, "metadata_snapshot": paper_metadata,
            "metadata_raw": None,
        }])
        if not persisted:
            raise UserPapersPersistenceError("PDF import returned no paper")
        asset = persisted[0]
        imported = True
        status = "imported"
    with ThreadPoolExecutor(max_workers=2) as executor:
        membership_future = executor.submit(
            _add_memberships, user_id=user_id, project_id=project_id, papers=[asset]
        )
        stored_future = executor.submit(
            store_uploaded_paper,
            user_id=user_id, paper_id=paper_id, pdf_bytes=pdf_bytes, filename=filename,
            metadata_snapshot=None, create_if_missing=False,
            preserve_metadata_snapshot=imported, full_text=full_text,
            page_count=page_count, background_storage=False,
        )
        membership_future.result()
        stored = stored_future.result()
    yield {"type": "done", "status": status, "paper": paper_metadata, "file": _file_response(stored)}


@library_bp.route("/projects/<project_id>/library/papers/<path:paper_id>/saved", methods=["PUT"])
@cross_origin()
def put_library_paper_saved(project_id: str, paper_id: str):
    user_id, error_response = _require_authenticated_user_id()
    if error_response is not None:
        return error_response
    try:
        paper_id = _validate_paper_id(paper_id)
        metadata_snapshot = _validate_metadata_snapshot(request.get_json(silent=True), paper_id)
    except ValueError as error:
        return jsonify({"error": str(error)}), 400

    project, project_error = _resolve_project(user_id=user_id, project_id=project_id)
    if project_error is not None:
        return project_error
    try:
        paper, was_created = save_user_paper(
            user_id=user_id, paper_id=paper_id, metadata_snapshot=metadata_snapshot
        )
        _add_memberships(user_id=user_id, project_id=str(project["id"]), papers=[paper])
    except (UserPapersPersistenceError, ProjectPapersPersistenceError) as error:
        current_app.logger.error("Could not save library paper: %s", error)
        return Response("Library is unavailable", status=503, mimetype="text/plain")
    return jsonify(_save_response(paper)), 201 if was_created else 200


@library_bp.route("/projects/<project_id>/library/papers/<path:paper_id>/saved", methods=["DELETE"])
@cross_origin()
def delete_library_paper_saved(project_id: str, paper_id: str):
    user_id, error_response = _require_authenticated_user_id()
    if error_response is not None:
        return error_response
    try:
        paper_id = _validate_paper_id(paper_id)
    except ValueError as error:
        return jsonify({"error": str(error)}), 400

    project, project_error = _resolve_project(user_id=user_id, project_id=project_id)
    if project_error is not None:
        return project_error
    try:
        paper = get_user_paper(user_id=user_id, paper_id=paper_id)
        asset_id = paper.get("id") if paper else None
        if not isinstance(asset_id, str) or not remove_project_paper(
            user_id=user_id, project_id=str(project["id"]), user_paper_id=asset_id
        ):
            raise UserPaperNotFoundError()
    except UserPaperNotFoundError:
        return Response("Not found", status=404, mimetype="text/plain")
    except (UserPapersPersistenceError, ProjectPapersPersistenceError) as error:
        current_app.logger.error("Could not unsave library paper: %s", error)
        return Response("Library is unavailable", status=503, mimetype="text/plain")
    return Response(status=204)


@library_bp.route("/projects/<project_id>/library/papers/<path:paper_id>/tags", methods=["PUT"])
@cross_origin()
def put_library_paper_tags(project_id: str, paper_id: str):
    """Replace the complete tag set for one paper on the Saved shelf."""
    user_id, error_response = _require_authenticated_user_id()
    if error_response is not None:
        return error_response
    payload = request.get_json(silent=True)
    try:
        paper_id = _validate_paper_id(paper_id)
        tags = _validate_tags(payload.get("tags") if isinstance(payload, dict) else None)
    except ValueError as error:
        return jsonify({"error": str(error)}), 400

    project, project_error = _resolve_project(user_id=user_id, project_id=project_id)
    if project_error is not None:
        return project_error
    try:
        asset = get_user_paper(user_id=user_id, paper_id=paper_id)
        asset_id = asset.get("id") if asset else None
        if not isinstance(asset_id, str):
            raise UserPaperNotFoundError()
        paper = update_project_paper_tags(
            user_id=user_id, project_id=str(project["id"]), user_paper_id=asset_id, tags=tags
        )
    except (UserPaperNotFoundError, ProjectPaperNotFoundError):
        return Response("Not found", status=404, mimetype="text/plain")
    except (UserPapersPersistenceError, ProjectPapersPersistenceError) as error:
        current_app.logger.error("Could not update tags for library paper: %s", error)
        return Response("Library is unavailable", status=503, mimetype="text/plain")
    return jsonify(
        {
            "paper_id": paper_id,
            "tags": paper.get("tags") or [],
        }
    )


@library_bp.route("/library/papers/<path:paper_id>", methods=["DELETE"])
@cross_origin()
def delete_imported_library_paper(paper_id: str):
    """Permanently remove a user-imported paper and its optional full text."""
    user_id, error_response = _require_authenticated_user_id()
    if error_response is not None:
        return error_response
    try:
        paper_id = _validate_paper_id(paper_id)
    except ValueError as error:
        return jsonify({"error": str(error)}), 400
    try:
        paper = get_user_paper(user_id=user_id, paper_id=paper_id)
    except UserPapersPersistenceError as error:
        current_app.logger.error("Could not load imported paper before delete: %s", error)
        return Response("Library is unavailable", status=503, mimetype="text/plain")

    if paper is None or paper.get("origin") != "user":
        return Response("Not found", status=404, mimetype="text/plain")
    try:
        if has_any_membership(user_id=user_id, user_paper_id=str(paper["id"])):
            return Response("Remove paper from all projects first", status=409, mimetype="text/plain")
    except ProjectPapersPersistenceError as error:
        current_app.logger.error("Could not check paper memberships before delete: %s", error)
        return Response("Library is unavailable", status=503, mimetype="text/plain")

    try:
        detach_user_paper_file(user_id=user_id, paper=paper)
        delete_user_paper(user_id=user_id, paper_id=paper_id)
    except (LibraryIndexError, UserPapersPersistenceError) as error:
        current_app.logger.error("Could not permanently delete imported paper %s: %s", paper_id, error)
        return Response("Could not delete imported paper", status=502, mimetype="text/plain")
    return Response(status=204)


@library_bp.route("/library/papers/<path:paper_id>/file", methods=["PUT"])
@cross_origin()
def put_library_paper_file(paper_id: str):
    user_id, error_response = _require_authenticated_user_id()
    if error_response is not None:
        return error_response
    try:
        paper_id = _validate_paper_id(paper_id)
    except ValueError as error:
        return jsonify({"error": str(error)}), 400

    upload = request.files.get("file")
    if upload is None or not upload.filename:
        return jsonify({"error": "file is required"}), 400

    try:
        existing = get_user_paper(user_id=user_id, paper_id=paper_id)
    except UserPapersPersistenceError as error:
        current_app.logger.error("Could not load library paper before upload: %s", error)
        return Response("Library is unavailable", status=503, mimetype="text/plain")

    is_imported_paper = existing is not None and existing.get("origin") == "user"
    if is_imported_paper:
        # The import API created this snapshot as the canonical metadata. Do
        # not accept a browser copy or pass it through the corpus DOI fallback.
        if not isinstance(existing.get("metadata_snapshot"), dict):
            return Response(
                "Imported paper metadata is unavailable", status=409, mimetype="text/plain"
            )
        metadata_snapshot = None
    else:
        # A user-prefixed ID must have been created through the import API; do
        # not let the generic upload path create a corpus-origin row for it.
        if paper_id.startswith("user:"):
            return Response("Not found", status=404, mimetype="text/plain")
        metadata_raw = request.form.get("metadata")
        if not metadata_raw:
            return jsonify({"error": "metadata is required"}), 400
        try:
            metadata_payload = json.loads(metadata_raw)
            metadata_snapshot = _validate_metadata_snapshot(metadata_payload, paper_id)
        except (json.JSONDecodeError, ValueError) as error:
            return jsonify({"error": str(error)}), 400

    maximum_bytes = _pdf_max_bytes()
    spooled = None
    try:
        spooled, size, filename = _read_and_validate_pdf(upload, maximum_bytes)
        pdf_bytes = spooled.read()
        paper = store_uploaded_paper(user_id=user_id, paper_id=paper_id,
            pdf_bytes=pdf_bytes, filename=filename, metadata_snapshot=metadata_snapshot,
            create_if_missing=True, preserve_metadata_snapshot=is_imported_paper)
    except UnsupportedMediaType as error:
        return Response(str(error), status=415, mimetype="text/plain")
    except PayloadTooLarge as error:
        return Response(str(error), status=413, mimetype="text/plain")
    except LibraryIndexPersistenceError as error:
        current_app.logger.error("Could not save uploaded PDF paper_id=%s: %s", paper_id, error)
        return Response("Library is unavailable", status=503, mimetype="text/plain")
    except LibraryIndexError as error:
        current_app.logger.warning("Could not process uploaded PDF: %s", error)
        return Response(str(error), status=422, mimetype="text/plain")
    except UserPapersPersistenceError as error:
        current_app.logger.error("Could not persist library file metadata paper_id=%s: %s", paper_id, error)
        return Response("Library is unavailable", status=503, mimetype="text/plain")
    finally:
        if spooled is not None:
            spooled.close()

    return jsonify(_file_response(paper))


@library_bp.route("/library/papers/<path:paper_id>/file", methods=["DELETE"])
@cross_origin()
def delete_library_paper_file(paper_id: str):
    user_id, error_response = _require_authenticated_user_id()
    if error_response is not None:
        return error_response
    try:
        paper_id = _validate_paper_id(paper_id)
    except ValueError as error:
        return jsonify({"error": str(error)}), 400

    try:
        paper = get_user_paper(user_id=user_id, paper_id=paper_id)
    except UserPapersPersistenceError as error:
        current_app.logger.error("Could not load library paper before file delete: %s", error)
        return Response("Library is unavailable", status=503, mimetype="text/plain")

    if paper is None:
        return Response("Not found", status=404, mimetype="text/plain")
    if paper.get("azure_file_id") is None and paper.get("vs_file_status") is None:
        try:
            full_text = get_user_paper_full_text(user_id=user_id, paper_id=paper_id)
        except UserPaperFullTextsPersistenceError as error:
            current_app.logger.error("Could not load paper full text before file delete: %s", error)
            return Response("Library is unavailable", status=503, mimetype="text/plain")
        if full_text is None:
            return Response("Not found", status=404, mimetype="text/plain")

    try:
        if has_any_membership(user_id=user_id, user_paper_id=str(paper["id"])):
            return Response("Remove paper from all projects first", status=409, mimetype="text/plain")
    except ProjectPapersPersistenceError as error:
        current_app.logger.error("Could not check memberships before file delete: %s", error)
        return Response("Library is unavailable", status=503, mimetype="text/plain")

    try:
        detach_user_paper_file(user_id=user_id, paper=paper)
    except LibraryIndexError as error:
        current_app.logger.error("Paper PDF delete failed paper_id=%s: %s", paper_id, error)
        return Response("File delete failed", status=502, mimetype="text/plain")

    try:
        clear_user_paper_file(user_id=user_id, paper_id=paper_id)
    except UserPaperNotFoundError:
        return Response("Not found", status=404, mimetype="text/plain")
    except UserPapersPersistenceError as error:
        current_app.logger.error(
            "Removed paper full text but could not update file state paper_id=%s: %s",
            paper_id, error,
        )
        return Response("Library is unavailable", status=503, mimetype="text/plain")

    return Response(status=204)


__all__ = ["library_bp"]
