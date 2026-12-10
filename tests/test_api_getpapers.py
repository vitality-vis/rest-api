"""Live smoke tests for /getPapers, including filtered count(*) totals.

Run against an already-running API server:
    make test-live TESTS=tests/test_api_getpapers.py

With pytest print output (enabled by default via make test-live):
    API_BASE_URL=http://127.0.0.1:3000 pytest tests/test_api_getpapers.py -m live -s
"""

from __future__ import annotations

import os

import pytest
import requests

from app.api.public import papers as papers_module
from app.wsgi import create_flask_app
from model.paper import PaperFilters, SearchResult
from repositories.zilliz.query_expressions import build_paper_query_expr


@pytest.fixture(scope="session")
def api_base_url() -> str:
    """Return the explicitly selected running API server, or skip this live check."""
    base_url = os.getenv("API_BASE_URL")
    if not base_url:
        pytest.skip("API_BASE_URL is not set; no running API server was selected")
    return base_url.rstrip("/")


def _post_json(api_base_url: str, path: str, payload: dict):
    try:
        response = requests.post(f"{api_base_url}{path}", json=payload, timeout=60)
    except requests.RequestException as error:
        pytest.fail(f"Could not reach API_BASE_URL at {path}: {error}")

    assert response.status_code == 200, response.text
    assert response.headers.get("Content-Type", "").startswith("application/json")
    return response.json()


def _assert_papers_payload(data: dict) -> dict:
    assert isinstance(data, dict)
    assert isinstance(data.get("papers"), list)
    assert isinstance(data.get("total"), int)
    assert data["total"] >= len(data["papers"])
    assert isinstance(data.get("has_more"), bool)
    return data


def _assert_relevance_payload(data: dict) -> dict:
    """Assert the shared BM25/vector response contract."""
    assert isinstance(data, dict)
    assert isinstance(data.get("papers"), list)
    assert "total" not in data
    assert isinstance(data.get("has_more"), bool)

    scores = []
    for paper in data["papers"]:
        score = paper.get("score")
        assert isinstance(score, (int, float))
        scores.append(float(score))
    assert scores == sorted(scores, reverse=True)
    return data


@pytest.mark.live
def test_get_papers_corpus_total(api_base_url, capsys):
    """Unfiltered /getPapers should return the full corpus size via num_entities."""
    data = _assert_papers_payload(
        _post_json(api_base_url, "/getPapers", {"offset": 0, "limit": 100})
    )

    print(
        f"\n[getPapers] corpus total={data['total']:,} "
        f"(returned {len(data['papers'])} papers, has_more={data['has_more']})"
    )

    assert len(data["papers"]) > 0
    if data["total"] > len(data["papers"]):
        assert data["has_more"] is True


@pytest.mark.live
def test_get_papers_chi_source_total(api_base_url, capsys):
    """Source filter CHI should return an exact filtered total via count(*)."""
    payload = {"offset": 0, "limit": 100, "source": ["CHI"]}
    data = _assert_papers_payload(
        _post_json(api_base_url, "/getPapers", payload)
    )

    print(
        f"\n[getPapers] CHI source filter total={data['total']:,} "
        f"(returned {len(data['papers'])} papers, has_more={data['has_more']})"
    )

    for paper in data["papers"][:5]:
        source = paper.get("Source", "")
        print(f"  sample source: {source!r}")

    assert data["total"] >= len(data["papers"])
    if data["total"] > 100:
        assert data["has_more"] is True
        assert len(data["papers"]) == 100
        # A corpus this size should have far more than 101 CHI papers. If total
        # is exactly page_size + 1, the API is still using the old lower-bound
        # estimate instead of Zilliz count(*).
        assert data["total"] != len(data["papers"]) + 1, (
            "total looks like offset + page + has_more; restart the API to pick "
            "up count(*) for filtered queries"
        )
    else:
        assert data["has_more"] is False
        assert len(data["papers"]) == data["total"]


@pytest.mark.live
def test_get_papers_cross_field_search_query(api_base_url):
    """Exact search should accept Boolean terms across paper metadata."""
    payload = {
        "offset": 0,
        "limit": 100,
        "search_query": "visualization AND (LLM OR \"large language model\")",
        "search_mode": "bool",
    }
    data = _assert_papers_payload(_post_json(api_base_url, "/getPapers", payload))

    print(
        f"\n[getPapers] search_query={payload['search_query']!r} "
        f"total={data['total']:,} "
        f"(returned {len(data['papers'])} papers, has_more={data['has_more']})"
    )
    for paper in data["papers"][:5]:
        print(f"  sample title: {paper.get('Title', '')!r}")

    assert data["total"] > 0


@pytest.mark.live
def test_get_papers_bm25_with_year_filter(api_base_url):
    """Native sparse BM25 ranks a multi-word query within metadata filters."""
    payload = {
        "search_query": "visual analytics interactive",
        "search_mode": "bm25",
        "min_year": 2020,
        "limit": 10,
    }
    data = _assert_relevance_payload(_post_json(api_base_url, "/getPapers", payload))

    assert data["papers"], "Expected BM25 matches for the live production corpus"
    assert all(paper.get("Year") is not None and paper["Year"] >= 2020 for paper in data["papers"])


@pytest.mark.live
def test_get_papers_bm25_offset_page(api_base_url):
    """BM25 offset supports the frontend's Load more request."""
    # Match frontend fetchPapers default page size (limit=100).
    payload = {
        "search_query": "visual analytics interactive",
        "search_mode": "bm25",
        "limit": 100,
    }
    first_page = _assert_relevance_payload(
        _post_json(api_base_url, "/getPapers", payload)
    )
    print(
        f"\n[getPapers bm25 page 1] query={payload['search_query']!r} "
        f"offset=0 (returned {len(first_page['papers'])} papers, "
        f"has_more={first_page['has_more']})"
    )
    assert len(first_page["papers"]) == payload["limit"]
    assert first_page["has_more"] is True

    second_page = _assert_relevance_payload(
        _post_json(
            api_base_url,
            "/getPapers",
            {**payload, "offset": len(first_page["papers"])},
        )
    )
    print(
        f"[getPapers bm25 page 2] offset={len(first_page['papers'])} "
        f"(returned {len(second_page['papers'])} papers, "
        f"has_more={second_page['has_more']})"
    )
    first_ids = {paper["ID"] for paper in first_page["papers"]}
    second_ids = {paper["ID"] for paper in second_page["papers"]}
    assert second_ids
    assert first_ids.isdisjoint(second_ids)
    assert first_page["papers"][-1]["score"] >= second_page["papers"][0]["score"]


@pytest.mark.live
def test_get_papers_rejects_unknown_search_mode(api_base_url):
    """Invalid modes must not silently fall back to exact search."""
    try:
        response = requests.post(
            f"{api_base_url}/getPapers",
            json={"search_query": "visual analytics", "search_mode": "unknown"},
            timeout=60,
        )
    except requests.RequestException as error:
        pytest.fail(f"Could not reach API_BASE_URL at /getPapers: {error}")

    assert response.status_code == 400, response.text
    assert response.headers.get("Content-Type", "").startswith("application/json")


@pytest.mark.live
def test_get_papers_vector_with_year_filter(api_base_url):
    """Dense vector search ranks a multi-word query within metadata filters."""
    payload = {
        "search_query": "visual analytics interactive",
        "search_mode": "vector",
        "embedding_model": "text-embedding-3-small",
        "min_year": 2020,
        "limit": 10,
    }
    data = _assert_relevance_payload(_post_json(api_base_url, "/getPapers", payload))

    print(
        f"\n[getPapers vector] query={payload['search_query']!r} "
        f"model={payload['embedding_model']!r} min_year={payload['min_year']} "
        f"(returned {len(data['papers'])} papers, has_more={data['has_more']})"
    )
    for paper in data["papers"]:
        print(
            f"  score={paper['score']:.4f} year={paper.get('Year')} "
            f"title={paper.get('Title', '')!r}"
        )

    assert data["papers"], "Expected vector matches for the live production corpus"
    assert all(paper.get("Year") is not None and paper["Year"] >= 2020 for paper in data["papers"])


@pytest.mark.live
def test_get_papers_vector_offset_page(api_base_url):
    """Dense vector search supports the frontend's Load more request."""
    payload = {
        "search_query": "visual analytics interactive",
        "search_mode": "vector",
        "embedding_model": "text-embedding-3-small",
        "limit": 2,
    }
    first_page = _assert_relevance_payload(
        _post_json(api_base_url, "/getPapers", payload)
    )
    print(
        f"\n[getPapers vector page 1] query={payload['search_query']!r} "
        f"offset=0 (returned {len(first_page['papers'])} papers, "
        f"has_more={first_page['has_more']})"
    )
    for paper in first_page["papers"]:
        print(f"  id={paper.get('ID')!r} score={paper['score']:.4f}")
    assert len(first_page["papers"]) == payload["limit"]
    assert first_page["has_more"] is True

    second_page = _assert_relevance_payload(
        _post_json(
            api_base_url,
            "/getPapers",
            {**payload, "offset": len(first_page["papers"])},
        )
    )
    print(
        f"[getPapers vector page 2] offset={len(first_page['papers'])} "
        f"(returned {len(second_page['papers'])} papers, "
        f"has_more={second_page['has_more']})"
    )
    for paper in second_page["papers"]:
        print(f"  id={paper.get('ID')!r} score={paper['score']:.4f}")
    first_ids = {paper["ID"] for paper in first_page["papers"]}
    second_ids = {paper["ID"] for paper in second_page["papers"]}
    assert second_ids
    assert first_ids.isdisjoint(second_ids)
    assert first_page["papers"][-1]["score"] >= second_page["papers"][0]["score"]


@pytest.mark.live
def test_get_similar_papers_rrf(api_base_url):
    """Multiple seed papers should return non-seed papers ranked by RRF."""
    payload = {
        "seed_ids": [
            "doi:10.1109/iv.2008.22",
            "doi:10.1109/mcg.2009.56",
        ],
        "limit": 10,
    }
    data = _assert_relevance_payload(
        _post_json(api_base_url, "/getSimilarPapers", payload)
    )

    print(
        f"\n[getSimilarPapers] seed_ids={payload['seed_ids']!r} "
        f"(returned {len(data['papers'])} papers, has_more={data['has_more']})"
    )
    for paper in data["papers"]:
        print(
            f"  id={paper.get('ID')!r} rrf_score={paper['score']:.6f} "
            f"title={paper.get('Title', '')!r}"
        )

    assert data["papers"], "Expected similar papers for the known live seed IDs"
    seed_ids = set(payload["seed_ids"])
    assert all(paper.get("ID") not in seed_ids for paper in data["papers"])


@pytest.fixture
def papers_client(monkeypatch):
    papers_module.clear_default_papers_cache()
    app = create_flask_app(serve_frontend=False)
    app.register_blueprint(papers_module.papers_bp)
    yield app.test_client()
    papers_module.clear_default_papers_cache()


def test_default_first_page_cached_by_limit_and_cleared(papers_client, monkeypatch):
    calls = []

    def fake_search(query):
        calls.append(query.limit)
        return SearchResult(papers=[{"ID": str(len(calls))}], total=10, has_more=True)

    monkeypatch.setattr(papers_module, "search", fake_search)
    first = papers_client.post("/getPapers", json={"offset": 0, "limit": 10}).json
    second = papers_client.get("/getPapers?limit=10").json
    assert second == first
    assert calls == [10]

    papers_client.post("/getPapers", json={"limit": 20})
    assert calls == [10, 20]

    papers_module.clear_default_papers_cache()
    assert papers_client.post("/getPapers", json={"limit": 10}).json != first
    assert calls == [10, 20, 10]


def test_default_first_page_expires(papers_client, monkeypatch):
    now = [100.0]
    calls = []
    monkeypatch.setattr(papers_module.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(
        papers_module,
        "search",
        lambda query: (calls.append(query.limit) or SearchResult(papers=[], total=len(calls))),
    )
    assert papers_client.post("/getPapers", json={"limit": 10}).json["total"] == 1
    now[0] = 159.0
    assert papers_client.post("/getPapers", json={"limit": 10}).json["total"] == 1
    now[0] = 160.0
    assert papers_client.post("/getPapers", json={"limit": 10}).json["total"] == 2
    assert calls == [10, 10]


@pytest.mark.parametrize("extra", [
    {"offset": 1}, {"search_query": "visual"}, {"title": "visual"},
    {"abstract": "visual"}, {"author": ["A"]}, {"source": ["CHI"]},
    {"keyword": ["viz"]}, {"min_year": 2020}, {"max_year": 2024},
    {"min_citation_counts": 1}, {"max_citation_counts": 5},
    {"id_list": ["one"]}, {"search_mode": "exact"},
    {"full_paper": True}, {"full_paper": False},
])
def test_filtered_or_later_page_bypasses_cache(papers_client, monkeypatch, extra):
    calls = []
    monkeypatch.setattr(
        papers_module,
        "search",
        lambda query: (calls.append(query) or SearchResult(papers=[], total=len(calls))),
    )
    request_body = {"limit": 10, **extra}
    assert papers_client.post("/getPapers", json=request_body).json["total"] == 1
    assert papers_client.post("/getPapers", json=request_body).json["total"] == 2
    assert len(calls) == 2


@pytest.mark.parametrize(
    ("value", "expected"),
    [(True, "full_paper == true"), (False, "full_paper == false"), (None, 'paper_uid != ""')],
)
def test_full_paper_query_expression(value, expected):
    assert build_paper_query_expr(PaperFilters(full_paper=value)) == expected


@pytest.mark.parametrize(
    ("method", "value", "expected"),
    [("get", "true", True), ("get", "false", False), ("get", "", None),
     ("post", True, True), ("post", False, False)],
)
def test_get_papers_full_paper_input(papers_client, monkeypatch, method, value, expected):
    seen = []
    monkeypatch.setattr(
        papers_module,
        "search",
        lambda query: (seen.append(query.full_paper) or SearchResult(papers=[], total=0)),
    )
    if method == "get":
        response = papers_client.get("/getPapers", query_string={"full_paper": value})
    else:
        response = papers_client.post("/getPapers", json={"full_paper": value})
    assert response.status_code == 200
    assert seen == [expected]


@pytest.mark.parametrize("value", [True, False])
def test_full_paper_bypasses_warm_default_cache(papers_client, monkeypatch, value):
    seen = []
    monkeypatch.setattr(
        papers_module,
        "search",
        lambda query: (seen.append(query.full_paper) or SearchResult(papers=[], total=len(seen))),
    )
    assert papers_client.post("/getPapers", json={}).json["total"] == 1
    assert papers_client.get("/getPapers", query_string={"full_paper": str(value).lower()}).json["total"] == 2
    assert seen == [None, value]


@pytest.mark.parametrize("value", [True, False, ""])
def test_get_similar_papers_full_paper_input(papers_client, monkeypatch, value):
    seen = []
    monkeypatch.setattr(
        papers_module,
        "find_similar_by_papers",
        lambda query: (seen.append(query.full_paper) or SearchResult(papers=[])),
    )
    response = papers_client.post("/getSimilarPapers", json={"seed_ids": ["seed"], "full_paper": value})
    assert response.status_code == 200
    assert seen == [None if value == "" else value]
