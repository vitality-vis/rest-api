"""Synchronous PDF parsing and optional private-object storage."""
from __future__ import annotations

import hashlib
import logging
import re
from threading import Thread

import config
from repositories.supabase.storage_repository import (
    StorageRepositoryError, delete_storage_object, upload_pdf_bytes,
)
from repositories.supabase.user_paper_full_texts_repository import (
    UserPaperFullTextsPersistenceError, delete_user_paper_full_text,
    get_user_paper_full_text, set_user_paper_storage_path, upsert_user_paper_full_text,
)
from repositories.supabase.user_papers_repository import (
    UserPapersPersistenceError, update_user_paper_index_state,
    upsert_user_paper_file,
)


class LibraryIndexError(RuntimeError):
    pass


class LibraryIndexPersistenceError(LibraryIndexError):
    pass


def parse_pdf_bytes(pdf_bytes: bytes) -> tuple[str, int]:
    try:
        import fitz
    except ImportError as error:
        raise LibraryIndexError("PDF processing is unavailable on this server.") from error
    try:
        with fitz.open(stream=pdf_bytes, filetype="pdf") as document:
            pages = [page.get_text("text") or "" for page in document]
            page_count = len(document)
    except Exception as error:
        raise LibraryIndexError("This PDF could not be read. Please upload a valid PDF.") from error
    text = format_pdf_pages(pages)
    return text, page_count


def format_pdf_pages(pages: list[str]) -> str:
    text = "\n\n".join(f"[Page {number}]\n{page.strip()}" for number, page in enumerate(pages, 1))
    text = re.sub(r"\n[ \t]*\n(?:[ \t]*\n)+", "\n\n", text).strip()
    if not text or not any(page.strip() for page in pages):
        raise LibraryIndexError("This PDF contains no readable text.")
    return text


def store_uploaded_paper(*, user_id: str, paper_id: str, pdf_bytes: bytes,
                         filename: str, metadata_snapshot: dict[str, object] | None,
                         create_if_missing: bool = True,
                         preserve_metadata_snapshot: bool = False,
                         full_text: str | None = None, page_count: int | None = None,
                         background_storage: bool = False) -> dict[str, object]:
    if full_text is None or page_count is None:
        full_text, page_count = parse_pdf_bytes(pdf_bytes)
    try:
        previous = get_user_paper_full_text(user_id=user_id, paper_id=paper_id)
    except UserPaperFullTextsPersistenceError as error:
        raise LibraryIndexPersistenceError("Could not load the paper file state.") from error
    storage_path = None
    paper_hash = hashlib.sha256(paper_id.encode("utf-8")).hexdigest()[:32]
    content_hash = hashlib.sha256(pdf_bytes).hexdigest()[:16]
    target_path = f"{user_id}/{paper_hash}-{content_hash}.pdf"
    should_upload = len(pdf_bytes) <= config.LIBRARY_PDF_STORAGE_MAX_BYTES
    if should_upload and not background_storage:
        try:
            upload_pdf_bytes(target_path, pdf_bytes)
            storage_path = target_path
        except StorageRepositoryError as error:
            logging.warning("PDF storage upload failed; retaining parsed text only: %s", error)
    fulltext_saved = False
    try:
        saved_fulltext = upsert_user_paper_full_text(user_id=user_id, paper_id=paper_id, full_text=full_text,
            page_count=page_count, char_count=len(full_text), filename=filename,
            storage_path=storage_path, pdf_size_bytes=len(pdf_bytes))
        fulltext_saved = True
        paper = upsert_user_paper_file(user_id=user_id, paper_id=paper_id,
            metadata_snapshot=metadata_snapshot, azure_file_id=f"fulltext:{paper_id}",
            uploaded_filename=filename, uploaded_bytes=len(pdf_bytes),
            create_if_missing=create_if_missing,
            preserve_metadata_snapshot=preserve_metadata_snapshot)
        result = update_user_paper_index_state(user_id=user_id, paper_id=paper_id,
            azure_file_id=f"fulltext:{paper_id}", status="completed") or paper
    except (UserPaperFullTextsPersistenceError, UserPapersPersistenceError) as error:
        if fulltext_saved:
            try:
                if previous is None:
                    delete_user_paper_full_text(user_id=user_id, paper_id=paper_id)
                else:
                    upsert_user_paper_full_text(
                        user_id=user_id, paper_id=paper_id,
                        full_text=str(previous["full_text"]),
                        page_count=int(previous["page_count"]),
                        char_count=int(previous["char_count"]),
                        filename=previous.get("filename"),
                        storage_path=previous.get("storage_path"),
                        pdf_size_bytes=int(previous["pdf_size_bytes"]),
                    )
            except UserPaperFullTextsPersistenceError as rollback_error:
                logging.warning("Could not restore paper full text after failed upload: %s", rollback_error)
        if storage_path and storage_path != (previous or {}).get("storage_path"):
            try:
                delete_storage_object(storage_path)
            except StorageRepositoryError as rollback_error:
                logging.warning("Could not clean up failed PDF upload at %s: %s", storage_path, rollback_error)
        raise LibraryIndexPersistenceError("Could not save the uploaded paper. Please try again.") from error
    previous_path = (previous or {}).get("storage_path")
    if background_storage and should_upload:
        def upload_in_background() -> None:
            try:
                upload_pdf_bytes(target_path, pdf_bytes)
                if not set_user_paper_storage_path(
                    user_id=user_id, paper_id=paper_id, storage_path=target_path,
                    expected_updated_at=str(saved_fulltext["updated_at"]),
                ):
                    logging.warning("PDF upload completed after full text changed for paper %s", paper_id)
                    return
                if (isinstance(previous_path, str) and previous_path.startswith(f"{user_id}/")
                        and previous_path != target_path):
                    delete_storage_object(previous_path)
            except Exception:
                logging.exception("Background PDF storage upload failed for paper %s", paper_id)

        try:
            Thread(target=upload_in_background, daemon=True, name="library-pdf-storage").start()
        except Exception:
            logging.exception("Could not start background PDF storage upload for paper %s", paper_id)
    elif (
        previous
        and isinstance(previous.get("storage_path"), str)
        and previous["storage_path"].startswith(f"{user_id}/")
        and previous["storage_path"] != storage_path
    ):
        try:
            delete_storage_object(str(previous["storage_path"]))
        except StorageRepositoryError as error:
            logging.warning("Could not remove replaced PDF object: %s", error)
    return result


def remove_uploaded_paper(*, user_id: str, paper_id: str) -> None:
    try:
        row = get_user_paper_full_text(user_id=user_id, paper_id=paper_id)
        if row and row.get("storage_path"):
            if not str(row["storage_path"]).startswith(f"{user_id}/"):
                raise LibraryIndexError("This paper file is unavailable.")
            delete_storage_object(str(row["storage_path"]))
        delete_user_paper_full_text(user_id=user_id, paper_id=paper_id)
    except (UserPaperFullTextsPersistenceError, StorageRepositoryError) as error:
        raise LibraryIndexError("Could not delete the uploaded paper file.") from error


def detach_user_paper_file(*, user_id: str, paper: dict[str, object]) -> None:
    remove_uploaded_paper(user_id=user_id, paper_id=str(paper.get("paper_id") or ""))
