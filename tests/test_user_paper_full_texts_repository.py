"""PostgREST filter and Storage URL encoding for paper IDs."""

from types import SimpleNamespace

from repositories.supabase import storage_repository, user_paper_full_texts_repository as repo


def test_full_text_filters_quote_special_paper_ids(monkeypatch):
    calls = []
    def request(method, path, **kwargs):
        calls.append((method, kwargs))
        return SimpleNamespace(status_code=200, json=lambda: [], content=b"[]")
    monkeypatch.setattr(repo, "_request", request)
    paper_id = 'doi:10.1/a,b("x")'
    repo.get_user_paper_full_text(user_id="u", paper_id=paper_id)
    repo.get_user_paper_full_texts_for_papers(user_id="u", paper_ids=[paper_id, "user:abc/def"])
    repo.delete_user_paper_full_text(user_id="u", paper_id=paper_id)
    assert calls[0][1]["params"]["user_id"] == "eq.u"
    assert calls[0][1]["params"]["paper_id"] == f"eq.{paper_id}"
    assert calls[1][1]["params"]["user_id"] == "eq.u"
    assert calls[1][1]["params"]["paper_id"] == 'in.("doi:10.1/a,b(\\"x\\")","user:abc/def")'
    assert calls[-1][1]["params"]["paper_id"] == calls[0][1]["params"]["paper_id"]


def test_upsert_has_merge_and_return_headers(monkeypatch):
    observed = {}
    def request(method, path, **kwargs):
        observed.update(kwargs)
        return SimpleNamespace(status_code=201, json=lambda: [{"paper_id": "user:x"}])
    monkeypatch.setattr(repo, "_request", request)
    repo.upsert_user_paper_full_text(user_id="u", paper_id="user:x", full_text="text",
        page_count=1, char_count=4, filename="x.pdf", storage_path=None, pdf_size_bytes=10)
    assert observed["headers"]["Prefer"] == "resolution=merge-duplicates,return=representation"


def test_storage_url_encodes_each_path_segment(monkeypatch):
    monkeypatch.setattr(storage_repository, "get_supabase_settings", lambda: SimpleNamespace(url="https://example.test"))
    assert storage_repository._url("u/doi:10.1/a b.pdf", "bucket name") == (
        "https://example.test/storage/v1/object/bucket%20name/u/doi%3A10.1/a%20b.pdf"
    )
