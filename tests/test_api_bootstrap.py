"""Live smoke tests for the client bootstrap endpoints.

Run against an already-running API server:
    API_BASE_URL=http://127.0.0.1:3000 make test-live TESTS=tests/test_api_bootstrap.py
"""

from __future__ import annotations

import os
import gzip
from unittest.mock import Mock

import pytest
import requests

from app.api.public.corpus import corpus_bp
from app.wsgi import create_flask_app
from service.static_cache import CachedData


@pytest.fixture(scope="session")
def api_base_url() -> str:
    """Return the explicitly selected running API server, or skip this live check."""
    base_url = os.getenv("API_BASE_URL")
    if not base_url:
        pytest.skip("API_BASE_URL is not set; no running API server was selected")
    return base_url.rstrip("/")


def _get_json(api_base_url: str, path: str):
    try:
        response = requests.get(f"{api_base_url}{path}", timeout=30)
    except requests.RequestException as error:
        pytest.fail(f"Could not reach API_BASE_URL at {path}: {error}")

    assert response.status_code == 200, response.text
    assert response.headers.get("Content-Type", "").startswith("application/json")
    return response.json()


def _post_json(api_base_url: str, path: str, payload: dict):
    try:
        response = requests.post(f"{api_base_url}{path}", json=payload, timeout=30)
    except requests.RequestException as error:
        pytest.fail(f"Could not reach API_BASE_URL at {path}: {error}")

    assert response.status_code == 200, response.text
    assert response.headers.get("Content-Type", "").startswith("application/json")
    return response.json()


@pytest.mark.live
def test_get_umap_points(api_base_url):
    """The running API serves the unchanged UMAP endpoint as a JSON array."""
    assert isinstance(_get_json(api_base_url, "/getUmapPoints"), list)


@pytest.mark.live
def test_get_metadata(api_base_url):
    """The running API serves all filter facets at the unchanged metadata endpoint."""
    data = _get_json(api_base_url, "/getMetaData")

    assert isinstance(data, dict)
    assert {
        "authors_summary",
        "sources_summary",
        "keywords_summary",
        "years_summary",
        "citation_counts",
    } <= data.keys()


@pytest.mark.live
def test_get_papers_initial_load(api_base_url):
    """The frontend bootstrap can load its first page of 100 papers."""
    data = _post_json(api_base_url, "/getPapers", {"offset": 0, "limit": 100})

    assert isinstance(data, dict)
    assert isinstance(data.get("papers"), list)
    assert len(data["papers"]) == 100
    assert isinstance(data.get("total"), int)
    assert data["total"] >= len(data["papers"])


@pytest.fixture
def corpus_client(monkeypatch):
    cache = CachedData()
    cache._load_snapshot((
        {
            "authors_summary": [{"_id": "José", "count": 1}],
            "sources_summary": [], "keywords_summary": [],
            "years_summary": [], "citation_counts": [],
        },
        [{"ID": "one", "Title": "Café"}],
    ))
    monkeypatch.setattr("app.api.public.corpus.cached_data", cache)
    app = create_flask_app(serve_frontend=False)
    app.register_blueprint(corpus_bp)
    return app.test_client(), cache


@pytest.mark.parametrize("path", [
    "/getUmapPoints", "/getMetaData",
    "/getUmapPoints?format=compact", "/getMetaData?format=facets",
])
def test_corpus_cached_response_gzip_etag_and_conditional(corpus_client, path):
    client, _ = corpus_client
    plain = client.get(path)
    zipped = client.get(path, headers={"Accept-Encoding": "gzip"})

    assert plain.status_code == zipped.status_code == 200
    assert plain.content_type.startswith("application/json")
    assert plain.headers["Cache-Control"] == "public, max-age=300, stale-while-revalidate=86400"
    assert plain.headers["Vary"] == "Accept-Encoding"
    assert plain.headers["ETag"] == zipped.headers["ETag"]
    assert zipped.headers["Content-Encoding"] == "gzip"
    assert gzip.decompress(zipped.data) == plain.data

    conditional = client.get(path, headers={
        "Accept-Encoding": "gzip",
        "If-None-Match": zipped.headers["ETag"],
    })
    assert conditional.status_code == 304
    assert conditional.data == b""
    assert conditional.headers["ETag"] == zipped.headers["ETag"]
    assert conditional.headers["Cache-Control"] == plain.headers["Cache-Control"]
    assert conditional.headers["Vary"] == "Accept-Encoding"


def test_corpus_compact_formats_and_default_responses(corpus_client):
    client, _ = corpus_client
    assert client.get("/getUmapPoints").json == [{
        "ID": "one", "Title": "Café", "Year": None, "Source": "", "umap": None,
    }]
    assert client.get("/getUmapPoints?format=compact").json == {
        "format": "columnar", "sources": [], "ids": ["one"],
        "titles": ["Café"], "years": [None], "sourceIdx": [-1],
        "x": [None], "y": [None],
    }
    assert client.get("/getMetaData").json == {
        "authors_summary": [{"_id": "José", "count": 1}],
        "sources_summary": [], "keywords_summary": [],
        "years_summary": [], "citation_counts": [],
    }
    assert client.get("/getMetaData?format=facets").json == {
        "authors": ["José"], "keywords": [],
    }


def test_corpus_endpoints_follow_monkeypatched_getters(corpus_client, monkeypatch):
    client, cache = corpus_client
    monkeypatch.setattr(cache, "get_umap_points", lambda: [{"ID": "new"}])
    monkeypatch.setattr(cache, "get_aggregated_metadata", lambda: {
        "authors_summary": [{"_id": "New"}], "new": True,
    })

    assert client.get("/getUmapPoints").json == [{"ID": "new"}]
    assert client.get("/getUmapPoints?format=compact").json["ids"] == ["new"]
    assert client.get("/getMetaData").json == {
        "authors_summary": [{"_id": "New"}], "new": True,
    }
    assert client.get("/getMetaData?format=facets").json == {
        "authors": ["New"], "keywords": [],
    }


def test_metadata_empty_cache_uses_live_fallback(corpus_client, monkeypatch):
    client, cache = corpus_client
    cache.aggregated_metadata = {}
    for name in (
        "get_distinct_authors_with_counts", "get_distinct_sources_with_counts",
        "get_distinct_keywords_with_counts", "get_distinct_years_with_counts",
        "get_distinct_citation_counts",
    ):
        monkeypatch.setattr(f"app.api.public.corpus.zilliz.{name}", lambda: [])

    response = client.get("/getMetaData")
    assert response.status_code == 200
    assert response.json["authors_summary"] == []
    assert "Cache-Control" not in response.headers


def test_metadata_facets_empty_cache_queries_only_needed_summaries(corpus_client, monkeypatch):
    client, cache = corpus_client
    cache.aggregated_metadata = {}
    authors = Mock(return_value=[{"_id": " Alice ", "count": 2}])
    keywords = Mock(return_value=[{"_id": " viz ", "count": 3}])
    monkeypatch.setattr("app.api.public.corpus.zilliz.get_distinct_authors_with_counts", authors)
    monkeypatch.setattr("app.api.public.corpus.zilliz.get_distinct_keywords_with_counts", keywords)
    other_getters = []
    for name in (
        "get_distinct_sources_with_counts", "get_distinct_years_with_counts",
        "get_distinct_citation_counts",
    ):
        getter = Mock()
        monkeypatch.setattr(f"app.api.public.corpus.zilliz.{name}", getter)
        other_getters.append(getter)

    response = client.get("/getMetaData?format=facets")
    assert response.status_code == 200
    assert response.json == {"authors": ["Alice"], "keywords": ["viz"]}
    assert "Cache-Control" not in response.headers
    authors.assert_called_once_with()
    keywords.assert_called_once_with()
    for getter in other_getters:
        getter.assert_not_called()
