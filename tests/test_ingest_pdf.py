"""PDF ingestion keeps project membership and paper identity together."""
from io import BytesIO
from unittest.mock import patch

import pytest
from flask import Flask

from app.api.user.library import library_bp
from service.pdf_ingest import find_matching_paper

PROJECT = {"id": "project-1", "user_id": "user-1"}
METADATA = {"Title": "A Study", "Abstract": "Summary", "Authors": [], "Keywords": [],
            "Source": "", "Year": 2024, "CitationCounts": None, "doi": "10.1234/study", "umap": None}


@pytest.fixture
def client():
    app = Flask(__name__)
    app.register_blueprint(library_bp)
    return app.test_client()


def send(client, data=b"%PDF-1.4\ncontent", filename="study.pdf"):
    return client.post("/projects/project-1/library/papers/ingest-pdf",
                       headers={"Authorization": "Bearer token"},
                       data={"file": (BytesIO(data), filename)},
                       content_type="multipart/form-data")


def common_patches():
    return patch("app.api.user.library.verify_access_token", return_value="user-1"), \
        patch("app.api.user.library.get_project", return_value=PROJECT), \
        patch("app.api.user.library.extract_pdf_content", return_value=(METADATA, "text", 1)), \
        patch("app.api.user.library.list_user_papers", return_value=[])


def test_matched_paper_is_saved_and_uploaded(client):
    paper = {"ID": "corpus-1", **METADATA}
    asset = {"id": "asset-1", "paper_id": "corpus-1", "origin": "corpus", "metadata_snapshot": paper}
    with common_patches()[0], common_patches()[1], common_patches()[2], \
         patch("app.api.user.library.list_user_papers", return_value=[asset]), \
         patch("app.api.user.library.find_matching_paper", wraps=find_matching_paper) as find, \
         patch("app.api.user.library.get_user_paper") as get, \
         patch("app.api.user.library.add_project_paper") as add, \
         patch("app.api.user.library.store_uploaded_paper", return_value={**asset, "azure_file_id": "fulltext:corpus-1"}) as upload:
        response = send(client)
    assert response.status_code == 200
    assert response.json["status"] == "matched"
    assert response.json["paper"] == paper
    find.assert_called_once_with(METADATA, [asset])
    get.assert_not_called()
    add.assert_called_once_with(user_id="user-1", project_id="project-1", user_paper_id="asset-1")
    assert upload.call_args.kwargs["paper_id"] == "corpus-1"
    assert upload.call_args.kwargs["full_text"] == "text"
    assert upload.call_args.kwargs["page_count"] == 1
    assert upload.call_args.kwargs["background_storage"] is True


def test_unmatched_pdf_is_imported_saved_and_uploaded(client):
    asset = {"id": "asset-2", "paper_id": "user:id", "origin": "user"}
    with common_patches()[0], common_patches()[1], common_patches()[2], \
         common_patches()[3], \
         patch("app.api.user.library.find_matching_paper", return_value=None), \
         patch("app.api.user.library.import_user_papers", return_value=[asset]) as imported, \
         patch("app.api.user.library.add_project_paper") as add, \
         patch("app.api.user.library.store_uploaded_paper", return_value={**asset, "azure_file_id": "fulltext:user:id"}) as upload:
        response = send(client)
    assert response.status_code == 200
    assert response.json["status"] == "imported"
    assert response.json["paper"]["ID"].startswith("user:")
    assert imported.call_args.kwargs["papers"][0]["metadata_snapshot"]["Title"] == "A Study"
    add.assert_called_once()
    assert upload.call_args.kwargs["preserve_metadata_snapshot"] is True


def test_corpus_match_missing_from_library_creates_asset(client):
    paper = {"ID": "corpus-1", **METADATA}
    asset = {"id": "asset-3", "paper_id": "corpus-1", "origin": "corpus"}
    with common_patches()[0], common_patches()[1], common_patches()[2], common_patches()[3], \
         patch("app.api.user.library.find_matching_paper", return_value=("corpus-1", paper, False)), \
         patch("app.api.user.library.get_user_paper") as get, \
         patch("app.api.user.library.save_user_paper", return_value=(asset, True)) as save, \
         patch("app.api.user.library.add_project_paper"), \
         patch("app.api.user.library.store_uploaded_paper", return_value=asset):
        response = send(client)
    assert response.status_code == 200
    get.assert_not_called()
    save.assert_called_once()


def test_extract_pdf_content_reads_document_once(monkeypatch):
    import fitz
    from service.pdf_ingest import extract_pdf_content

    document = fitz.open()
    document.set_metadata({"title": "A Study", "author": "Ada; Grace"})
    page = document.new_page()
    page.insert_text((72, 72), "A Study\n10.1234/study\nAbstract\nSummary")
    pdf_bytes = document.tobytes()
    document.close()
    real_open = fitz.open
    opened = []

    def counted_open(*args, **kwargs):
        opened.append(1)
        return real_open(*args, **kwargs)

    monkeypatch.setattr(fitz, "open", counted_open)
    metadata, full_text, page_count = extract_pdf_content(pdf_bytes, "study.pdf")
    assert len(opened) == 1
    assert metadata["Title"] == "A Study"
    assert metadata["doi"] == "10.1234/study"
    assert "Summary" in full_text
    assert page_count == 1


def test_invalid_file_is_rejected_before_metadata_or_storage(client):
    with common_patches()[0], common_patches()[1], \
         patch("app.api.user.library.extract_pdf_content") as extract:
        response = send(client, b"not a pdf", "bad.pdf")
    assert response.status_code == 415
    extract.assert_not_called()


def test_doi_match_precedes_library_title_match():
    rows = [{"paper_id": "local-title", "origin": "user",
             "metadata_snapshot": {"ID": "local-title", "Title": "A Study", "doi": None}}]
    corpus = {"paper_uid": "corpus-doi", "title": "Different Title", "doi": "10.1234/study"}
    with patch("service.pdf_ingest.find_corpus_papers_by_dois", return_value={"10.1234/study": "corpus-doi"}), \
         patch("service.pdf_ingest.get_papers_by_ids", return_value=[corpus]):
        match = find_matching_paper(METADATA, rows)
    assert match is not None
    assert match[0] == "corpus-doi"
