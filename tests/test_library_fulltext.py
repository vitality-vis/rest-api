"""Tests for unified line-oriented paper full-text tools."""
from dataclasses import dataclass
import sys
from types import SimpleNamespace

import pytest

from service import library_fulltext as fulltext


@dataclass
class Paper:
    paper_id: str = "p1"
    origin: str = "corpus"
    metadata: dict | None = None
    library_paper: dict | None = None


def _resolved(monkeypatch, paper, text=None):
    monkeypatch.setattr(fulltext, "resolve_selected_papers", lambda **kwargs: [paper])
    monkeypatch.setattr("repositories.zilliz.paper_repository.get_corpus_full_text", lambda uid: text)
    monkeypatch.setattr("repositories.zilliz.paper_repository.get_corpus_full_texts_by_uids",
                        lambda uids: {uid: text for uid in uids} if text else {})


def test_nonselected_corpus_paper_can_be_read_and_grepped(monkeypatch):
    from service import paper_registry

    monkeypatch.setattr(paper_registry, "_catalog_metadata_by_id", lambda ids: {
        pid: {"ID": pid, "Title": "Corpus paper", "Abstract": "Abstract"} for pid in ids
    })
    monkeypatch.setattr("repositories.zilliz.paper_repository.get_corpus_full_text",
                        lambda uid: "## Methods\nrobust evidence" if uid == "corpus-2" else None)
    monkeypatch.setattr("repositories.zilliz.paper_repository.get_corpus_full_texts_by_uids",
                        lambda uids: {uid: "robust evidence" for uid in uids})
    kwargs = {"user_id": None, "project_id": None, "selected_paper_ids": ["corpus-1"]}

    outline = fulltext.get_paper_full_text_outline(**kwargs, paper_id="corpus-2")
    read = fulltext.read_paper_full_text(**kwargs, paper_id="corpus-2")
    page = fulltext.view_paper_page(**kwargs, paper_id="corpus-2", page=1)
    grep = fulltext.grep_paper_full_text(**kwargs, selected_paper_groups=None,
                                         pattern="robust", paper_ids=["corpus-2"])

    assert outline["sections"][0]["heading"] == "Methods"
    assert "robust evidence" in read["text"]
    assert "unavailable" in page["contentItems"][0]["text"]
    assert grep["searched_paper_ids"] == ["corpus-2"]


def test_nonselected_uploaded_paper_requires_current_user_and_project(monkeypatch):
    from service import paper_registry

    paper_id = "user:private"
    row = {"id": "asset-1", "paper_id": paper_id, "origin": "user",
           "metadata_snapshot": {"ID": paper_id, "Title": "Private", "Abstract": "Abstract"}}
    monkeypatch.setattr(paper_registry, "get_user_papers_by_ids",
                        lambda **kw: [row] if kw["user_id"] == "owner" else [])
    monkeypatch.setattr(paper_registry, "has_project_paper",
                        lambda **kw: kw["project_id"] == "project-a")
    monkeypatch.setattr("repositories.supabase.user_paper_full_texts_repository.get_user_paper_full_text",
                        lambda **kw: {"full_text": "private evidence", "page_count": 1,
                                      "storage_path": "owner/private.pdf"})
    monkeypatch.setattr("repositories.supabase.user_paper_full_texts_repository.get_user_paper_full_texts_for_papers",
                        lambda **kw: [{"paper_id": paper_id, "full_text": "private evidence"}])
    allowed = {"user_id": "owner", "project_id": "project-a", "selected_paper_ids": []}

    assert fulltext.get_paper_full_text_outline(**allowed, paper_id=paper_id)["source"] == "uploaded"
    assert "private evidence" in fulltext.read_paper_full_text(**allowed, paper_id=paper_id)["text"]
    assert fulltext.grep_paper_full_text(**allowed, selected_paper_groups=None,
                                         pattern="private", paper_ids=[paper_id])["match_count"] == 1
    for denied in ({**allowed, "user_id": "other"}, {**allowed, "project_id": "project-b"}):
        with pytest.raises(fulltext.LibraryFulltextError, match="unavailable"):
            fulltext.get_paper_full_text_outline(**denied, paper_id=paper_id)
        with pytest.raises(fulltext.LibraryFulltextError, match="unavailable"):
            fulltext.read_paper_full_text(**denied, paper_id=paper_id)
        with pytest.raises(fulltext.LibraryFulltextError, match="unavailable"):
            fulltext.view_paper_page(**denied, paper_id=paper_id, page=1)
        with pytest.raises(fulltext.LibraryFulltextError, match="unavailable"):
            fulltext.grep_paper_full_text(**denied, selected_paper_groups=None,
                                          pattern="private", paper_ids=[paper_id])


def test_other_project_corpus_upload_falls_back_to_public_text(monkeypatch):
    from service import paper_registry

    row = {"id": "asset-1", "paper_id": "corpus-1", "origin": "corpus"}
    monkeypatch.setattr(paper_registry, "get_user_papers_by_ids", lambda **kw: [row])
    monkeypatch.setattr(paper_registry, "has_project_paper", lambda **kw: False)
    monkeypatch.setattr(paper_registry, "_catalog_metadata_by_id", lambda ids: {
        pid: {"ID": pid, "Title": "Public", "Abstract": "Abstract"} for pid in ids
    })
    monkeypatch.setattr("repositories.supabase.user_paper_full_texts_repository.get_user_paper_full_text",
                        lambda **kw: pytest.fail("private upload must not be loaded"))
    monkeypatch.setattr("repositories.zilliz.paper_repository.get_corpus_full_text",
                        lambda uid: "public text")

    result = fulltext.read_paper_full_text(user_id="owner", project_id="project-b",
                                           selected_paper_ids=[], paper_id="corpus-1")
    assert result["source"] == "corpus"
    assert "public text" in result["text"]


def test_unknown_paper_id_raises_fulltext_error(monkeypatch):
    from service import paper_registry

    monkeypatch.setattr(paper_registry, "_catalog_metadata_by_id", lambda ids: {})
    with pytest.raises(fulltext.LibraryFulltextError, match="unavailable"):
        fulltext.read_paper_full_text(user_id=None, project_id=None,
                                      selected_paper_ids=[], paper_id="missing")


@pytest.mark.parametrize("paper_ids", [None, []])
def test_grep_without_explicit_ids_stays_within_selected_group(monkeypatch, paper_ids):
    calls = []
    def resolve(**kwargs):
        calls.append(kwargs["paper_ids"])
        return [Paper(paper_id=pid) for pid in kwargs["paper_ids"]]
    monkeypatch.setattr(fulltext, "resolve_selected_papers", resolve)
    monkeypatch.setattr("repositories.zilliz.paper_repository.get_corpus_full_texts_by_uids",
                        lambda ids: {pid: "match" for pid in ids})
    kwargs = {"user_id": None, "project_id": None, "selected_paper_ids": ["p1", "p2"],
              "selected_paper_groups": {"library": ["p2", "outside"]}, "pattern": "match"}

    grouped = fulltext.grep_paper_full_text(**kwargs, paper_ids=paper_ids, group="library")
    all_selected = fulltext.grep_paper_full_text(**kwargs, paper_ids=paper_ids)

    assert calls == [["p2"], ["p1", "p2"]]
    assert grouped["searched_paper_ids"] == ["p2"]
    assert all_selected["searched_paper_ids"] == ["p1", "p2"]


def test_uploaded_full_text_has_priority_over_corpus(monkeypatch):
    paper = Paper(metadata={"fullpaper_status": "found", "full_paper": True}, library_paper={"user_id": "u"})
    _resolved(monkeypatch, paper, "corpus text")
    monkeypatch.setattr("repositories.supabase.user_paper_full_texts_repository.get_user_paper_full_text",
        lambda **kwargs: {"full_text": "uploaded text", "page_count": 1, "storage_path": "u/p.pdf"})
    outline = fulltext.get_paper_full_text_outline(user_id="u", project_id=None,
        selected_paper_ids=["p1"], paper_id="p1")
    assert outline["source"] == "uploaded"
    assert outline["can_view_pages"] is True


def test_corpus_full_text_available_without_user_upload(monkeypatch):
    _resolved(monkeypatch, Paper(metadata={"fullpaper_status": "found"}), "## Page 1\nMethods\nWe tested this.")
    monkeypatch.setattr("repositories.supabase.user_paper_full_texts_repository.get_user_paper_full_text",
        lambda **kwargs: None)
    result = fulltext.read_paper_full_text(user_id="u", project_id=None,
        selected_paper_ids=["p1"], paper_id="p1")
    assert result["source"] == "corpus"
    assert "Methods" in result["text"]
    assert result["can_view_pages"] is False


def test_outline_grep_and_read(monkeypatch):
    _resolved(monkeypatch, Paper(metadata={"fullpaper_status": "found"}), "## Page 1\nMethods\nA robust method.")
    monkeypatch.setattr("repositories.supabase.user_paper_full_texts_repository.get_user_paper_full_text",
        lambda **kwargs: None)
    kwargs = {"user_id": None, "project_id": None, "selected_paper_ids": ["p1"]}
    outline = fulltext.get_paper_full_text_outline(**kwargs, paper_id="p1")
    assert outline["sections"][0]["heading"] == "Methods"
    assert outline["page_count"] == 1
    grep = fulltext.grep_paper_full_text(**kwargs, selected_paper_groups=None, pattern="robust")
    assert grep["match_count"] == 1
    read = fulltext.read_paper_full_text(**kwargs, paper_id="p1", start_line=2, end_line=2)
    assert "2: Methods" == read["text"]


def test_page_view_text_only_fallback(monkeypatch):
    _resolved(monkeypatch, Paper(metadata={"fullpaper_status": "found"}), "text")
    monkeypatch.setattr("repositories.supabase.user_paper_full_texts_repository.get_user_paper_full_text",
        lambda **kwargs: None)
    response = fulltext.view_paper_page(user_id=None, project_id=None,
        selected_paper_ids=["p1"], paper_id="p1", page=1)
    assert response["contentItems"][0]["type"] == "inputText"
    assert "unavailable" in response["contentItems"][0]["text"]


def test_pdf_storage_threshold_keeps_text_in_both_cases(monkeypatch):
    from service import fulltext as upload
    monkeypatch.setattr(upload, "parse_pdf_bytes", lambda data: ("[Page 1]\nText", 1))
    monkeypatch.setattr(upload, "get_user_paper_full_text", lambda **kw: None)
    saved = []
    monkeypatch.setattr(upload, "upsert_user_paper_full_text", lambda **kw: saved.append(kw))
    monkeypatch.setattr(upload, "upsert_user_paper_file", lambda **kw: {"paper_id": kw["paper_id"]})
    monkeypatch.setattr(upload, "update_user_paper_index_state", lambda **kw: {"vs_file_status": kw["status"]})
    uploaded = []
    monkeypatch.setattr(upload, "upload_pdf_bytes", lambda path, data: uploaded.append((path, data)))
    monkeypatch.setattr("config.LIBRARY_PDF_STORAGE_MAX_BYTES", 3)
    upload.store_uploaded_paper(user_id="u", paper_id="p1", pdf_bytes=b"123", filename="a.pdf", metadata_snapshot=None)
    upload.store_uploaded_paper(user_id="u", paper_id="p2", pdf_bytes=b"1234", filename="b.pdf", metadata_snapshot=None)
    assert len(uploaded) == 1
    assert saved[0]["storage_path"] is not None
    assert saved[1]["storage_path"] is None


def test_background_storage_saves_text_before_upload(monkeypatch):
    from service import fulltext as upload
    calls = []
    pending = []

    class DeferredThread:
        def __init__(self, *, target, daemon, name):
            assert daemon is True
            pending.append(target)

        def start(self):
            calls.append("thread_started")

    monkeypatch.setattr(upload, "Thread", DeferredThread)
    monkeypatch.setattr(upload, "parse_pdf_bytes", lambda data: pytest.fail("PDF was parsed twice"))
    monkeypatch.setattr(upload, "get_user_paper_full_text", lambda **kw: None)
    monkeypatch.setattr(upload, "upsert_user_paper_full_text",
                        lambda **kw: calls.append(("text", kw)) or {"updated_at": "2026-12-10T00:00:00Z"})
    monkeypatch.setattr(upload, "upsert_user_paper_file",
                        lambda **kw: calls.append("paper") or {"paper_id": "p1"})
    monkeypatch.setattr(upload, "update_user_paper_index_state",
                        lambda **kw: calls.append("index") or {"paper_id": "p1"})
    monkeypatch.setattr(upload, "upload_pdf_bytes", lambda path, data: calls.append(("upload", path, data)))
    monkeypatch.setattr(upload, "set_user_paper_storage_path",
                        lambda **kw: calls.append(("path", kw)) or True)
    monkeypatch.setattr(upload.config, "LIBRARY_PDF_STORAGE_MAX_BYTES", 100)

    result = upload.store_uploaded_paper(
        user_id="u", paper_id="p1", pdf_bytes=b"pdf", filename="a.pdf",
        metadata_snapshot=None, full_text="parsed text", page_count=2,
        background_storage=True,
    )
    assert result["paper_id"] == "p1"
    assert [item[0] if isinstance(item, tuple) else item for item in calls] == [
        "text", "paper", "index", "thread_started"]
    assert calls[0][1]["full_text"] == "parsed text"
    assert calls[0][1]["storage_path"] is None
    pending[0]()
    assert calls[-2][0] == "upload"
    assert calls[-1][0] == "path"
    assert calls[-1][1]["expected_updated_at"] == "2026-12-10T00:00:00Z"


def test_background_storage_failure_does_not_block_saved_text(monkeypatch, caplog):
    from service import fulltext as upload
    pending = []

    class DeferredThread:
        def __init__(self, *, target, daemon, name):
            pending.append(target)

        def start(self):
            pass

    monkeypatch.setattr(upload, "Thread", DeferredThread)
    monkeypatch.setattr(upload, "get_user_paper_full_text", lambda **kw: None)
    monkeypatch.setattr(upload, "upsert_user_paper_full_text",
                        lambda **kw: {"updated_at": "2026-12-10T00:00:00Z"})
    monkeypatch.setattr(upload, "upsert_user_paper_file", lambda **kw: {"paper_id": "p1"})
    monkeypatch.setattr(upload, "update_user_paper_index_state", lambda **kw: {"paper_id": "p1"})
    monkeypatch.setattr(upload.config, "LIBRARY_PDF_STORAGE_MAX_BYTES", 100)

    def failed_upload(path, data):
        raise upload.StorageRepositoryError("unavailable")

    monkeypatch.setattr(upload, "upload_pdf_bytes", failed_upload)
    monkeypatch.setattr(upload, "set_user_paper_storage_path",
                        lambda **kw: pytest.fail("Storage path must not be set after upload failure"))
    result = upload.store_uploaded_paper(
        user_id="u", paper_id="p1", pdf_bytes=b"pdf", filename="a.pdf",
        metadata_snapshot=None, full_text="text", page_count=1,
        background_storage=True,
    )
    pending[0]()
    assert result["paper_id"] == "p1"
    assert "Background PDF storage upload failed" in caplog.text


@pytest.mark.parametrize("previous,failed_write", [
    (None, "upsert_user_paper_file"),
    (None, "update_user_paper_index_state"),
    ({"full_text": "old text", "page_count": 2, "char_count": 8,
      "filename": "old.pdf", "storage_path": "u/old.pdf", "pdf_size_bytes": 42},
     "upsert_user_paper_file"),
    ({"full_text": "old text", "page_count": 2, "char_count": 8,
      "filename": "old.pdf", "storage_path": "u/old.pdf", "pdf_size_bytes": 42},
     "update_user_paper_index_state"),
])
def test_upload_rolls_back_full_text_and_new_object(monkeypatch, previous, failed_write):
    from service import fulltext as upload
    events = []
    monkeypatch.setattr(upload, "parse_pdf_bytes", lambda data: ("new text", 1))
    monkeypatch.setattr(upload, "get_user_paper_full_text", lambda **kw: previous)
    monkeypatch.setattr(upload, "upload_pdf_bytes", lambda path, data: events.append(("upload", path)))
    monkeypatch.setattr(upload, "delete_storage_object", lambda path: events.append(("delete_object", path)))
    monkeypatch.setattr(upload, "delete_user_paper_full_text", lambda **kw: events.append(("delete_row", kw)))
    monkeypatch.setattr(upload, "upsert_user_paper_full_text", lambda **kw: events.append(("upsert_row", kw)))
    monkeypatch.setattr(upload.config, "LIBRARY_PDF_STORAGE_MAX_BYTES", 100)

    def paper_write(**kw):
        events.append(("paper_write", None))
        if failed_write == "upsert_user_paper_file":
            raise upload.UserPapersPersistenceError("failed")
        return {"paper_id": "p1"}

    def index_write(**kw):
        events.append(("index_write", None))
        raise upload.UserPapersPersistenceError("failed")

    monkeypatch.setattr(upload, "upsert_user_paper_file", paper_write)
    monkeypatch.setattr(upload, "update_user_paper_index_state", index_write)
    with pytest.raises(upload.LibraryIndexPersistenceError):
        upload.store_uploaded_paper(user_id="u", paper_id="p1", pdf_bytes=b"new",
                                    filename="new.pdf", metadata_snapshot=None)

    new_path = events[0][1]
    assert events[1][0] == "upsert_row"
    assert events[1][1]["storage_path"] == new_path
    if previous is None:
        assert [event[0] for event in events[-2:]] == ["delete_row", "delete_object"]
    else:
        assert [event[0] for event in events[-2:]] == ["upsert_row", "delete_object"]
        assert events[-2][1]["full_text"] == previous["full_text"]
        assert events[-2][1]["storage_path"] == previous["storage_path"]
    assert events[-1] == ("delete_object", new_path)


def test_grep_unsafe_regex_is_literal_and_long_pattern_is_rejected(monkeypatch):
    pattern = "(a+)+"
    _resolved(monkeypatch, Paper(metadata={"fullpaper_status": "found"}), f"literal {pattern}\naaaaa")
    kwargs = {"user_id": None, "project_id": None, "selected_paper_ids": ["p1"],
              "selected_paper_groups": None}
    result = fulltext.grep_paper_full_text(**kwargs, pattern=pattern, context_lines=0)
    assert result["match_count"] == 1
    assert result["matches"][0]["snippet"] == f"literal {pattern}"
    with pytest.raises(fulltext.LibraryFulltextError, match="too long"):
        fulltext.grep_paper_full_text(**kwargs, pattern="a" * 201)


def test_grep_backreference_is_literal(monkeypatch):
    pattern = r"(a)\1"
    _resolved(monkeypatch, Paper(metadata={"fullpaper_status": "found"}), f"literal {pattern}\naa")
    result = fulltext.grep_paper_full_text(
        user_id=None, project_id=None, selected_paper_ids=["p1"],
        selected_paper_groups=None, pattern=pattern, context_lines=0,
    )
    assert [match["snippet"] for match in result["matches"]] == [f"literal {pattern}"]


def test_grep_resolves_and_loads_uploads_in_batches(monkeypatch):
    calls = []
    papers = [
        Paper(paper_id="p1", metadata={"fullpaper_status": "found"}, library_paper={"user_id": "u"}),
        Paper(paper_id="p2", metadata={"fullpaper_status": "found"}),
    ]
    def resolve(**kwargs):
        calls.append(("resolve", kwargs["paper_ids"]))
        return papers
    def load(**kwargs):
        calls.append(("load", kwargs["paper_ids"]))
        return [{"paper_id": "p1", "full_text": "uploaded robust result"}]
    monkeypatch.setattr(fulltext, "resolve_selected_papers", resolve)
    monkeypatch.setattr(
        "repositories.supabase.user_paper_full_texts_repository.get_user_paper_full_texts_for_papers", load
    )
    monkeypatch.setattr("repositories.zilliz.paper_repository.get_corpus_full_texts_by_uids",
                        lambda uids: calls.append(("corpus", uids)) or {"p2": "second robust result"})
    result = fulltext.grep_paper_full_text(
        user_id="u", project_id=None, selected_paper_ids=["p1", "p2"],
        selected_paper_groups=None, pattern="robust",
    )
    assert calls == [("resolve", ["p1", "p2"]), ("load", ["p1"]), ("corpus", ["p2"])]
    assert [match["source"] for match in result["matches"]] == ["uploaded", "corpus"]


def test_read_past_end_and_outline_rejects_prose(monkeypatch):
    _resolved(monkeypatch, Paper(metadata={"fullpaper_status": "found"}), "## Page 1\nIntroduction\nA Short Sentence\n## Related Work\n1.2 Evaluation")
    kwargs = {"user_id": None, "project_id": None, "selected_paper_ids": ["p1"], "paper_id": "p1"}
    result = fulltext.read_paper_full_text(**kwargs, start_line=99)
    assert (result["text"], result["end_line"], result["has_more"], result["next_start_line"]) == ("", 5, False, None)
    headings = [section["heading"] for section in fulltext.get_paper_full_text_outline(**kwargs)["sections"]]
    assert headings == ["Introduction", "Related Work", "1.2 Evaluation"]


def test_corpus_markdown_page_numbers_in_sections_and_grep(monkeypatch):
    _resolved(monkeypatch, Paper(metadata={"fullpaper_status": "found"}),
              "## Page 1\nIntroduction\n## Page 2\nMethods\nrobust finding")
    kwargs = {"user_id": None, "project_id": None, "selected_paper_ids": ["p1"]}
    outline = fulltext.get_paper_full_text_outline(**kwargs, paper_id="p1")
    assert outline["page_count"] == 2
    assert [(section["heading"], section["page"]) for section in outline["sections"]] == [
        ("Introduction", 1), ("Methods", 2)]
    grep = fulltext.grep_paper_full_text(**kwargs, selected_paper_groups=None, pattern="robust")
    assert grep["matches"][0]["page"] == 2


def test_repository_reconstructs_sorted_chunks_and_skips_unavailable(monkeypatch):
    from repositories.zilliz import paper_repository as repository

    repository.clear_corpus_full_text_cache()
    calls = []
    class Client:
        def query(self, **kwargs):
            calls.append(kwargs)
            if kwargs["collection_name"] == "paper_prod":
                return [
                    {"paper_uid": "p1", "fullpaper_status": " Found ",
                     "fullpaper_chunks": {"2": "b", "1": "a"}, "fullpaper_chunk_count": 2},
                    {"paper_uid": "p2", "fullpaper_status": "FOUND",
                     "fullpaper_chunks": '{"2":"d","1":"c"}', "fullpaper_chunk_count": 2},
                    {"paper_uid": "p3", "fullpaper_status": "missing",
                     "fullpaper_chunks": {"1": "e"}, "fullpaper_chunk_count": 1},
                ]
            return [
                {"id": "b", "paper_uid": "p1", "chunk_index": 2, "text": "second"},
                {"id": "d", "paper_uid": "p2", "chunk_index": 2, "text": "fourth"},
                {"id": "a", "paper_uid": "p1", "chunk_index": 1, "text": "first"},
                {"id": "c", "paper_uid": "p2", "chunk_index": 1, "text": "third"},
            ]
    monkeypatch.setattr(repository, "_client", lambda: Client())
    monkeypatch.setattr(repository, "ensure_collection_loaded", lambda name: True)
    result = repository.get_corpus_full_texts_by_uids(["p1", "p2", "p3"])
    assert result == {"p1": "first\n\nsecond", "p2": "third\n\nfourth"}
    assert "e" not in calls[1]["filter"]
    assert repository.get_corpus_full_text("p1") == result["p1"]
    assert len(calls) == 2
    repository.clear_corpus_full_text_cache()


def test_selected_paper_availability_sources():
    from service.selected_paper_evidence import _title_record

    for metadata in ({"fullpaper_status": "found"}, {"fullTextAvailable": True}):
        record = _title_record(Paper(metadata=metadata), include_availability=True)
        assert record["full_text_available"] is True
        assert record["full_text_source"] == "corpus"
        uploaded = _title_record(Paper(metadata=metadata, library_paper={"vs_file_status": "completed"}),
                                 include_availability=True)
        assert uploaded["full_text_source"] == "uploaded"


def test_repository_batches_large_chunk_lookup(monkeypatch):
    from repositories.zilliz import paper_repository as repository

    repository.clear_corpus_full_text_cache()
    chunk_queries = []
    class Client:
        def query(self, **kwargs):
            if kwargs["collection_name"] == "paper_prod":
                return [{"paper_uid": "large", "fullpaper_status": "found",
                         "fullpaper_chunks": {str(i): f"chunk-{i}" for i in range(1, 102)}}]
            chunk_queries.append(kwargs)
            import re
            ids = re.findall(r'"(chunk-\d+)"', kwargs["filter"])
            return [{"id": chunk_id, "paper_uid": "large",
                     "chunk_index": int(chunk_id.split("-")[1]), "text": chunk_id}
                    for chunk_id in reversed(ids)]
    monkeypatch.setattr(repository, "_client", lambda: Client())
    monkeypatch.setattr(repository, "ensure_collection_loaded", lambda name: True)
    text = repository.get_corpus_full_text("large")
    assert text.split("\n\n") == [f"chunk-{i}" for i in range(1, 102)]
    assert [query["limit"] for query in chunk_queries] == [200, 101]
    repository.clear_corpus_full_text_cache()


def test_view_page_returns_image_and_caps_scale(monkeypatch):
    paper = Paper(metadata={}, library_paper={"user_id": "u"})
    _resolved(monkeypatch, paper)
    monkeypatch.setattr(fulltext, "resolve_paper_full_text", lambda **kwargs: {
        "full_text": "Figure 1. A chart", "source": "uploaded", "storage_path": "u/p.pdf", "page_count": 1,
    })
    monkeypatch.setattr("repositories.supabase.storage_repository.download_pdf_bytes", lambda path: b"pdf")
    observed = {}
    class Document:
        def __enter__(self): return self
        def __exit__(self, *_): return None
        def __len__(self): return 1
        def __getitem__(self, index):
            return SimpleNamespace(
                rect=SimpleNamespace(width=2000, height=1000),
                get_pixmap=lambda **kwargs: SimpleNamespace(tobytes=lambda kind: b"png"),
            )
    monkeypatch.setitem(sys.modules, "fitz", SimpleNamespace(
        open=lambda **kwargs: Document(),
        Matrix=lambda x, y: observed.update(scale=x) or (x, y),
    ))
    result = fulltext.view_paper_page(user_id="u", project_id=None, selected_paper_ids=[], paper_id="p1", page=1)
    assert observed["scale"] == 0.8
    assert result["contentItems"][1]["type"] == "inputImage"
    assert result["contentItems"][1]["imageUrl"].startswith("data:image/png;base64,")


def test_view_page_wraps_storage_failure(monkeypatch):
    _resolved(monkeypatch, Paper(metadata={}, library_paper={"user_id": "u"}))
    monkeypatch.setattr(fulltext, "resolve_paper_full_text", lambda **kwargs: {
        "full_text": "text", "source": "uploaded", "storage_path": "u/p.pdf", "page_count": 1,
    })
    monkeypatch.setattr("repositories.supabase.storage_repository.download_pdf_bytes", lambda path: (_ for _ in ()).throw(RuntimeError("down")))
    monkeypatch.setitem(sys.modules, "fitz", SimpleNamespace())
    with pytest.raises(fulltext.LibraryFulltextError, match="Could not render"):
        fulltext.view_paper_page(user_id="u", project_id=None, selected_paper_ids=["p1"], paper_id="p1", page=1)
