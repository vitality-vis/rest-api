"""PDF ingestion keeps project membership and paper identity together."""
from io import BytesIO
import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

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


def send(client, data=b"%PDF-1.4\ncontent", filename="study.pdf", stream=False):
    path = "/projects/project-1/library/papers/ingest-pdf"
    return client.post(path + ("?stream=1" if stream else ""),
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
         patch("service.pdf_ingest.search") as search, \
         patch("service.pdf_ingest.get_llm") as llm, \
         patch("app.api.user.library.get_user_paper") as get, \
         patch("app.api.user.library.add_project_paper") as add, \
         patch("app.api.user.library.store_uploaded_paper", return_value={**asset, "azure_file_id": "fulltext:corpus-1"}) as upload:
        response = send(client)
    assert response.status_code == 200
    assert response.json["status"] == "matched"
    assert response.json["paper"] == paper
    find.assert_called_once_with(METADATA, [asset])
    search.assert_not_called()
    llm.assert_not_called()
    get.assert_not_called()
    add.assert_called_once_with(user_id="user-1", project_id="project-1", user_paper_id="asset-1")
    assert upload.call_args.kwargs["paper_id"] == "corpus-1"
    assert upload.call_args.kwargs["full_text"] == "text"
    assert upload.call_args.kwargs["page_count"] == 1
    assert upload.call_args.kwargs["background_storage"] is False


def test_stream_reports_real_stages_then_done(client):
    paper = {"ID": "corpus-1", **METADATA}
    asset = {"id": "asset-1", "paper_id": "corpus-1", "origin": "corpus", "metadata_snapshot": paper}
    with common_patches()[0], common_patches()[1], common_patches()[2], \
         patch("app.api.user.library.list_user_papers", return_value=[asset]), \
         patch("app.api.user.library.find_matching_paper", return_value=("corpus-1", paper, False)), \
         patch("app.api.user.library.add_project_paper"), \
         patch("app.api.user.library.store_uploaded_paper", return_value={**asset, "azure_file_id": "fulltext:corpus-1"}):
        response = send(client, stream=True)
        events = [json.loads(line) for line in response.get_data(as_text=True).splitlines()]
    assert response.status_code == 200
    assert response.mimetype == "application/x-ndjson"
    assert response.headers["Cache-Control"] == "no-cache"
    assert response.headers["X-Accel-Buffering"] == "no"
    assert [(event["type"], event.get("stage")) for event in events] == [
        ("stage", "extracting"), ("stage", "matching"), ("stage", "saving"), ("done", None),
    ]
    assert events[-1]["status"] == "matched"
    assert events[-1]["paper"] == paper
    assert events[-1]["file"]["azure_file_id"] == "fulltext:corpus-1"


def test_unmatched_pdf_is_imported_saved_and_uploaded(client):
    asset = {"id": "asset-2", "paper_id": "user:id", "origin": "user"}
    with common_patches()[0], common_patches()[1], common_patches()[2], \
         common_patches()[3], \
         patch("app.api.user.library.find_matching_paper", return_value=None), \
         patch("app.api.user.library.find_bm25_match_or_enrich_metadata", return_value=None), \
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


def _llm_response(payload):
    model = Mock()
    model.bind.return_value.invoke.return_value = SimpleNamespace(content=json.dumps(payload))
    return model


def _miss_patches(metadata, model):
    return (
        patch("app.api.user.library.verify_access_token", return_value="user-1"),
        patch("app.api.user.library.get_project", return_value=PROJECT),
        patch("app.api.user.library.extract_pdf_content", return_value=(metadata, "[Page 1]\nPDF first page", 1)),
        patch("app.api.user.library.list_user_papers", return_value=[]),
        patch("service.pdf_ingest.find_corpus_papers_by_dois", return_value={}),
        patch("service.pdf_ingest.find_corpus_papers_by_title", return_value=[]),
        patch("service.pdf_ingest.config.resolve_chat_model", return_value="gpt-5-mini"),
        patch("service.pdf_ingest.config.resolve_chat_deployment", return_value="gpt-5-mini"),
        patch("service.pdf_ingest.get_llm", return_value=model),
        patch("app.api.user.library.add_project_paper"),
        patch("app.api.user.library.store_uploaded_paper", return_value={"id": "asset", "paper_id": "paper"}),
    )


def test_exact_miss_bm25_llm_selects_corpus_candidate(client):
    metadata = {**METADATA, "doi": None}
    candidate = {"ID": "corpus-2", "Title": "Actual Study", "Authors": ["Ada"], "Year": 2024, "doi": None}
    model = _llm_response({"matched_paper_id": "corpus-2", "metadata": {
        "title": "", "authors": [], "year": None, "abstract": "", "doi": None}})
    from contextlib import ExitStack
    with ExitStack() as stack:
        for context in _miss_patches(metadata, model):
            stack.enter_context(context)
        search = stack.enter_context(patch("service.pdf_ingest.search", return_value=SimpleNamespace(papers=[candidate])))
        hydrate = stack.enter_context(patch("service.pdf_ingest.get_papers_by_ids", return_value=[{"paper_uid": "corpus-2", "title": "Actual Study"}]))
        stack.enter_context(patch("app.api.user.library.save_user_paper", return_value=({"id": "asset", "paper_id": "corpus-2"}, True)))
        response = send(client)
    assert response.status_code == 200
    assert response.json["status"] == "matched"
    assert response.json["paper"]["ID"] == "corpus-2"
    assert search.call_args.args[0].search_mode == "bm25"
    assert search.call_args.args[0].limit == 5
    assert model.bind.call_args.kwargs["response_format"] == {"type": "json_object"}
    hydrate.assert_called_once_with(["corpus-2"])


def test_exact_miss_llm_clean_metadata_is_imported(client):
    metadata = {**METADATA, "doi": None, "Authors": [], "Year": None}
    clean = {"title": "Clean Study Title", "authors": ["Ada Lovelace", "Grace Hopper"],
             "year": 2023, "abstract": "A clean abstract.", "doi": "10.9999/clean"}
    model = _llm_response({"matched_paper_id": None, "metadata": clean})
    from contextlib import ExitStack
    with ExitStack() as stack:
        for context in _miss_patches(metadata, model):
            stack.enter_context(context)
        stack.enter_context(patch("service.pdf_ingest.search", return_value=SimpleNamespace(papers=[])))
        imported = stack.enter_context(patch("app.api.user.library.import_user_papers", return_value=[{"id": "asset", "paper_id": "user:1"}]))
        response = send(client)
    assert response.status_code == 200
    assert response.json["status"] == "imported"
    snapshot = imported.call_args.kwargs["papers"][0]["metadata_snapshot"]
    assert (snapshot["Title"], snapshot["Authors"], snapshot["Year"], snapshot["Abstract"], snapshot["doi"]) == (
        clean["title"], clean["authors"], clean["year"], clean["abstract"], clean["doi"])


@pytest.mark.parametrize("failure", [TimeoutError("timed out"), "invalid json"])
def test_llm_failure_falls_back_to_heuristic_metadata(client, failure):
    metadata = {**METADATA, "doi": None}
    model = Mock()
    if isinstance(failure, Exception):
        model.bind.return_value.invoke.side_effect = failure
    else:
        model.bind.return_value.invoke.return_value = SimpleNamespace(content=failure)
    from contextlib import ExitStack
    with ExitStack() as stack:
        for context in _miss_patches(metadata, model):
            stack.enter_context(context)
        stack.enter_context(patch("service.pdf_ingest.search", return_value=SimpleNamespace(papers=[])))
        imported = stack.enter_context(patch("app.api.user.library.import_user_papers", return_value=[{"id": "asset", "paper_id": "user:1"}]))
        response = send(client)
    assert response.status_code == 200
    assert response.json["status"] == "imported"
    assert imported.call_args.kwargs["papers"][0]["metadata_snapshot"]["Title"] == "A Study"
