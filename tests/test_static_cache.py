"""Tests for service.static_cache.

Unit tests mock Zilliz and never touch real data/*.json.
live tests are read-only (fingerprint only).

  pytest tests/test_static_cache.py -q
  pytest tests/test_static_cache.py -m live -q
"""

from __future__ import annotations

import json
import gzip
import hashlib
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from service.static_cache import (
    CachedData,
    build_cache_mismatch_warning,
    build_compact_umap_points,
    build_metadata_facets,
    classify_row_count_change,
    fingerprints_match,
    get_aggregated_metadata,
    read_collection_fingerprint,
    write_static_cache_from_zilliz,
    ZillizFingerprintError,
    ZillizNotConfiguredError,
)


def _empty_meta():
    return {
        "authors_summary": [],
        "sources_summary": [],
        "keywords_summary": [],
        "years_summary": [],
        "citation_counts": [],
    }


def _patch_cache_paths(monkeypatch, meta_path, umap_path, fingerprint_path):
    monkeypatch.setattr("service.static_cache.config.meta_data_file_path", str(meta_path))
    monkeypatch.setattr("service.static_cache.config.umap_data_file_path", str(umap_path))
    monkeypatch.setattr(
        "service.static_cache.config.cache_fingerprint_file_path",
        str(fingerprint_path),
    )


def test_build_compact_umap_points_preserves_order_and_nulls():
    points = [
        {"ID": "one", "Title": "Café", "Year": 2024, "Source": "CHI", "umap": {"x": 0.1, "y": -0.2}},
        {"ID": None, "Title": "", "Year": None, "Source": "", "umap": None},
        {"ID": "three", "Title": "Third", "Year": 2023, "Source": "CHI", "umap": {"x": 0.0, "y": 1.5}},
        {"ID": "four", "Source": None, "umap": {"x": None}},
        {"ID": "five", "Source": "VIS", "umap": "invalid"},
    ]

    assert build_compact_umap_points(points) == {
        "format": "columnar",
        "sources": ["CHI", "VIS"],
        "ids": ["one", None, "three", "four", "five"],
        "titles": ["Café", "", "Third", "", ""],
        "years": [2024, None, 2023, None, None],
        "sourceIdx": [0, -1, 0, -1, 1],
        "x": [0.1, None, 0.0, None, None],
        "y": [-0.2, None, 1.5, None, None],
    }


def test_build_metadata_facets_trims_nonempty_string_ids():
    metadata = {
        "authors_summary": [{"_id": " José "}, {"_id": "  "}, {"_id": 42}, {}],
        "keywords_summary": [{"_id": " visualization "}, {"_id": "AI"}],
    }
    assert build_metadata_facets(metadata) == {
        "authors": ["José"], "keywords": ["visualization", "AI"]
    }
    assert build_metadata_facets({}) == {"authors": [], "keywords": []}


def test_fingerprints_match_happy_and_mismatch():
    base = {
        "collection": "paper_prod",
        "update_timestamp": 100,
        "row_count": 10,
    }
    assert fingerprints_match(base, dict(base)) is True
    assert fingerprints_match(base, {**base, "row_count": 11}) is False
    assert fingerprints_match(base, {**base, "update_timestamp": 99}) is False
    assert fingerprints_match(base, {**base, "collection": "other"}) is False
    assert fingerprints_match(None, base) is False
    assert fingerprints_match(base, None) is False


def test_read_collection_fingerprint_uses_fallback_fields(monkeypatch):
    class FakeClient:
        def __init__(self, **_kwargs):
            pass

        def describe_collection(self, **_kwargs):
            return {"updated_timestamp": "42"}

        def get_collection_stats(self, **_kwargs):
            return {"rowCount": "3"}

    monkeypatch.setattr("service.static_cache.config.ZILLIZ_URI", "https://example")
    monkeypatch.setattr("service.static_cache.config.ZILLIZ_TOKEN", "token")
    monkeypatch.setitem(
        sys.modules,
        "pymilvus",
        SimpleNamespace(MilvusClient=FakeClient),
    )

    assert read_collection_fingerprint() == {
        "collection": "paper_prod",
        "update_timestamp": 42,
        "row_count": 3,
    }


def test_read_collection_fingerprint_raises_when_no_change_detector(monkeypatch):
    class FakeClient:
        def __init__(self, **_kwargs):
            pass

        def describe_collection(self, **_kwargs):
            return {}

        def get_collection_stats(self, **_kwargs):
            return {}

    monkeypatch.setattr("service.static_cache.config.ZILLIZ_URI", "https://example")
    monkeypatch.setattr("service.static_cache.config.ZILLIZ_TOKEN", "token")
    monkeypatch.setitem(
        sys.modules,
        "pymilvus",
        SimpleNamespace(MilvusClient=FakeClient),
    )

    with pytest.raises(ZillizFingerprintError, match="neither update_timestamp nor row_count"):
        read_collection_fingerprint()


def test_get_aggregated_metadata_counts_authors(monkeypatch):
    docs = [
        {
            "Title": "T1",
            "Authors": ["A", "B"],
            "Keywords": [],
            "Source": "CHI",
            "Year": 2020,
            "CitationCounts": 1,
        },
        {
            "Title": "T2",
            "Authors": ["A"],
            "Keywords": ["viz"],
            "Source": "CHI",
            "Year": 2021,
            "CitationCounts": 2,
        },
    ]
    monkeypatch.setattr(
        "service.static_cache.zilliz.get_all_metadatas",
        get_all_metadatas := Mock(return_value=docs),
    )
    meta = get_aggregated_metadata(sample_limit=None)
    authors = {row["_id"]: row["count"] for row in meta["authors_summary"]}
    assert authors["A"] == 2
    assert authors["B"] == 1
    assert meta["sources_summary"] == [{"_id": "CHI", "count": 2}]
    assert meta["keywords_summary"] == [{"_id": "viz", "count": 1}]
    assert meta["years_summary"] == [
        {"_id": "2020", "count": 1},
        {"_id": "2021", "count": 1},
    ]
    assert meta["citation_counts"] == [1, 2]
    assert meta["sample_size"] == 2
    get_all_metadatas.assert_called_once_with("text-embedding-3-small", limit=None)


def test_write_static_cache_from_zilliz_writes_normalized_snapshot(tmp_path, monkeypatch):
    meta_p = tmp_path / "meta_data.json"
    umap_p = tmp_path / "umap_data.json"
    fp_p = tmp_path / "cache_fingerprint.json"
    fingerprint = {
        "collection": "paper_prod",
        "update_timestamp": 42,
        "row_count": 1,
    }
    rows = [
        {
            "ID": "1",
            "Title": "T1",
            "Authors": ["A", "B"],
            "Keywords": ["viz"],
            "Source": "CHI",
            "Year": 2024,
            "CitationCounts": 1,
        }
    ]
    points = [{"ID": "1", "x": 0.1, "y": 0.2}]
    _patch_cache_paths(monkeypatch, meta_p, umap_p, fp_p)
    get_cache_rows = Mock(return_value=rows)
    format_umap_points = Mock(return_value=points)
    monkeypatch.setattr(
        "service.static_cache.zilliz.get_all_static_cache_rows", get_cache_rows
    )
    monkeypatch.setattr(
        "service.static_cache.zilliz.format_umap_points", format_umap_points
    )

    result = write_static_cache_from_zilliz(fingerprint=fingerprint)

    expected_metadata = {
        **_empty_meta(),
        "authors_summary": [{"_id": "A", "count": 1}, {"_id": "B", "count": 1}],
        "keywords_summary": [{"_id": "viz", "count": 1}],
        "sources_summary": [{"_id": "CHI", "count": 1}],
        "years_summary": [{"_id": "2024", "count": 1}],
        "citation_counts": [1],
        "sample_size": 1,
    }
    assert result == {
        "metadata": expected_metadata,
        "umap_points": points,
        "fingerprint": {**fingerprint, "queryable_row_count": 1},
    }
    assert json.loads(meta_p.read_text(encoding="utf-8")) == expected_metadata
    assert json.loads(umap_p.read_text(encoding="utf-8")) == points
    assert json.loads(fp_p.read_text(encoding="utf-8")) == {
        **fingerprint,
        "queryable_row_count": 1,
    }
    get_cache_rows.assert_called_once_with("text-embedding-3-small")
    format_umap_points.assert_called_once_with(rows)


def test_write_static_cache_allows_stats_row_count_mismatch(tmp_path, monkeypatch):
    """Stats row_count can exceed searchable query size; still write the pull."""
    meta_p = tmp_path / "meta_data.json"
    umap_p = tmp_path / "umap_data.json"
    fp_p = tmp_path / "cache_fingerprint.json"
    _patch_cache_paths(monkeypatch, meta_p, umap_p, fp_p)

    rows = [{"ID": "1", "Title": "T1", "Authors": [], "Keywords": [], "Source": "CHI", "Year": 2024}]
    monkeypatch.setattr(
        "service.static_cache.zilliz.get_all_static_cache_rows",
        Mock(return_value=rows),
    )
    monkeypatch.setattr(
        "service.static_cache.zilliz.format_umap_points",
        Mock(return_value=[{"ID": "1"}]),
    )

    result = write_static_cache_from_zilliz(
        fingerprint={
            "collection": "paper_prod",
            "update_timestamp": 42,
            "row_count": 2,
        }
    )

    assert result["fingerprint"]["row_count"] == 2
    assert result["fingerprint"]["queryable_row_count"] == 1
    assert meta_p.is_file()
    assert umap_p.is_file()


def test_write_static_cache_rejects_empty_zilliz_results(tmp_path, monkeypatch):
    meta_p = tmp_path / "meta_data.json"
    umap_p = tmp_path / "umap_data.json"
    fp_p = tmp_path / "cache_fingerprint.json"
    _patch_cache_paths(monkeypatch, meta_p, umap_p, fp_p)
    meta_p.write_text('{"existing": true}', encoding="utf-8")
    umap_p.write_text('[{"ID": "existing"}]', encoding="utf-8")
    fp_p.write_text('{"collection": "previous"}', encoding="utf-8")

    monkeypatch.setattr(
        "service.static_cache.zilliz.get_all_static_cache_rows",
        Mock(return_value=[]),
    )

    with pytest.raises(RuntimeError, match="empty Zilliz query results"):
        write_static_cache_from_zilliz(
            fingerprint={
                "collection": "paper_prod",
                "update_timestamp": 42,
                "row_count": 2,
            }
        )

    assert meta_p.read_text(encoding="utf-8") == '{"existing": true}'
    assert umap_p.read_text(encoding="utf-8") == '[{"ID": "existing"}]'
    assert fp_p.read_text(encoding="utf-8") == '{"collection": "previous"}'


def test_cached_data_init_uses_local_when_fingerprint_matches(tmp_path, monkeypatch):
    meta_p = tmp_path / "meta_data.json"
    umap_p = tmp_path / "umap_data.json"
    fp_p = tmp_path / "cache_fingerprint.json"
    fp = {"collection": "paper_prod", "update_timestamp": 42, "row_count": 3}

    meta_p.write_text(json.dumps(_empty_meta()), encoding="utf-8")
    umap_p.write_text(json.dumps([{"ID": "1", "Title": "x"}]), encoding="utf-8")
    fp_p.write_text(json.dumps(fp), encoding="utf-8")

    _patch_cache_paths(monkeypatch, meta_p, umap_p, fp_p)
    monkeypatch.setattr(
        "service.static_cache.get_collection_fingerprint",
        lambda *a, **k: fp,
    )

    with patch("service.static_cache.write_static_cache_from_zilliz") as refresh:
        cache = CachedData()
        cache.init()
        refresh.assert_not_called()
        assert len(cache.get_umap_points()) == 1
        assert cache.fingerprint == fp
        assert cache.zilliz_ready is True


def test_cached_data_prepares_compact_payloads_and_tracks_replacements():
    cache = CachedData()
    cache._load_snapshot((
        {**_empty_meta(), "authors_summary": [{"_id": "José", "count": 1}]},
        [{"ID": "one", "Title": "Café"}],
    ))

    for value, payload in (
        (cache.get_umap_points(), cache.get_umap_points_http_payload()),
        (cache.get_aggregated_metadata(), cache.get_aggregated_metadata_http_payload()),
        (build_compact_umap_points(cache.get_umap_points()), cache.get_compact_umap_points_http_payload()),
        (build_metadata_facets(cache.get_aggregated_metadata()), cache.get_metadata_facets_http_payload()),
    ):
        expected = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        assert payload.json_bytes == expected
        assert gzip.decompress(payload.gzip_bytes) == expected
        assert payload.etag == hashlib.sha256(expected).hexdigest()

    original = cache.get_umap_points_http_payload()
    assert cache.get_umap_points_http_payload() is original
    cache.umap_points = [{"ID": "replaced"}]
    assert json.loads(cache.get_umap_points_http_payload().json_bytes) == [{"ID": "replaced"}]
    assert cache.get_umap_points_http_payload().etag != original.etag
    assert json.loads(cache.get_compact_umap_points_http_payload().json_bytes)["ids"] == ["replaced"]
    cache.aggregated_metadata = {"authors_summary": [{"_id": "New"}]}
    assert json.loads(cache.get_metadata_facets_http_payload().json_bytes) == {
        "authors": ["New"], "keywords": []
    }


def test_cached_data_payload_helpers_follow_monkeypatched_getters(monkeypatch):
    cache = CachedData()
    cache._load_snapshot((_empty_meta(), []))
    monkeypatch.setattr(cache, "get_umap_points", lambda: [{"ID": "patched"}])
    monkeypatch.setattr(cache, "get_aggregated_metadata", lambda: {"patched": True})

    assert json.loads(cache.get_umap_points_http_payload().json_bytes) == [{"ID": "patched"}]
    assert json.loads(cache.get_aggregated_metadata_http_payload().json_bytes) == {"patched": True}
    assert json.loads(cache.get_compact_umap_points_http_payload().json_bytes)["ids"] == ["patched"]
    assert json.loads(cache.get_metadata_facets_http_payload().json_bytes) == {
        "authors": [], "keywords": []
    }


def test_cached_data_empty_defaults_have_prepared_payloads(tmp_path, monkeypatch):
    _patch_cache_paths(
        monkeypatch,
        tmp_path / "missing_meta.json",
        tmp_path / "missing_umap.json",
        tmp_path / "missing_fingerprint.json",
    )
    monkeypatch.setattr(
        "service.static_cache.get_collection_fingerprint", lambda *_args, **_kwargs: None
    )
    cache = CachedData()
    cache.init()

    assert cache.get_umap_points_http_payload().json_bytes == b"[]"
    assert cache.get_aggregated_metadata_http_payload().json_bytes == b"{}"
    assert cache.get_umap_points_http_payload() is cache._umap_http_payload
    assert cache.get_aggregated_metadata_http_payload() is cache._metadata_http_payload
    assert cache.get_compact_umap_points_http_payload() is cache._compact_umap_http_payload
    assert cache.get_metadata_facets_http_payload() is cache._metadata_facets_http_payload


def test_cached_data_init_uses_local_when_stale_without_refresh(tmp_path, monkeypatch):
    meta_p = tmp_path / "meta_data.json"
    umap_p = tmp_path / "umap_data.json"
    fp_p = tmp_path / "cache_fingerprint.json"
    local = {"collection": "paper_prod", "update_timestamp": 1, "row_count": 1}
    remote = {"collection": "paper_prod", "update_timestamp": 2, "row_count": 99}
    points = [{"ID": "local"}]

    meta_p.write_text(json.dumps(_empty_meta()), encoding="utf-8")
    umap_p.write_text(json.dumps(points), encoding="utf-8")
    fp_p.write_text(json.dumps(local), encoding="utf-8")
    _patch_cache_paths(monkeypatch, meta_p, umap_p, fp_p)
    monkeypatch.setattr(
        "service.static_cache.get_collection_fingerprint", lambda *a, **k: remote
    )
    refresh = Mock()
    monkeypatch.setattr("service.static_cache.write_static_cache_from_zilliz", refresh)

    cache = CachedData()
    cache.init()

    refresh.assert_not_called()
    assert cache.get_umap_points() == [
        {
            "ID": "local",
            "Title": "",
            "Year": None,
            "Source": "",
            "umap": None,
        }
    ]
    assert cache.fingerprint == local
    assert cache.zilliz_ready is True


def test_row_count_change_thresholds_and_invalid_values():
    assert classify_row_count_change(100_000, 100_999)[0] is False
    assert classify_row_count_change(100_000, 101_000)[0] is True
    assert classify_row_count_change(100, 100)[0] is False
    assert classify_row_count_change(100, 101)[0] is True
    assert classify_row_count_change(0, 999)[0] is False
    assert classify_row_count_change(0, 1000)[0] is True
    assert classify_row_count_change(None, 1000) == (False, None, None)
    assert classify_row_count_change("bad", 1000) == (False, None, None)


def test_large_cache_mismatch_warning_is_red_and_actionable():
    local = {"collection": "paper_prod", "update_timestamp": 1, "row_count": 1000}
    remote = {"collection": "paper_prod", "update_timestamp": 2, "row_count": 2000}

    warning = build_cache_mismatch_warning(local, remote)

    assert "\033[1;31m" in warning
    assert "STATIC CACHE MAY BE SIGNIFICANTLY OUT OF DATE" in warning
    assert "local fingerprint:" in warning and "remote fingerprint:" in warning
    assert "row delta: +1000" in warning
    assert "No automatic refresh was performed" in warning
    assert "continuing with local static cache" in warning
    assert "cd rest-api && venv/bin/python script/export_zilliz_static_data.py" in warning


def test_small_cache_mismatch_warning_is_yellow():
    local = {"collection": "paper_prod", "update_timestamp": 1, "row_count": 100_000}
    remote = {"collection": "paper_prod", "update_timestamp": 2, "row_count": 100_999}

    warning = build_cache_mismatch_warning(local, remote)

    assert "\033[1;33m" in warning
    assert "STATIC CACHE FINGERPRINT MISMATCH" in warning
    assert "small modification or normal Zilliz stats fluctuation" in warning
    assert "row delta: +999" in warning

def test_cached_data_init_uses_local_cache_when_remote_fingerprint_unavailable(
    tmp_path, monkeypatch
):
    meta_p = tmp_path / "meta_data.json"
    umap_p = tmp_path / "umap_data.json"
    fp_p = tmp_path / "cache_fingerprint.json"
    local_fp = {"collection": "paper_prod", "update_timestamp": 1, "row_count": 1}
    points = [{"ID": "local"}]
    meta_p.write_text(json.dumps(_empty_meta()), encoding="utf-8")
    umap_p.write_text(json.dumps(points), encoding="utf-8")
    fp_p.write_text(json.dumps(local_fp), encoding="utf-8")
    _patch_cache_paths(monkeypatch, meta_p, umap_p, fp_p)
    monkeypatch.setattr(
        "service.static_cache.get_collection_fingerprint", lambda *_args, **_kwargs: None
    )
    refresh = Mock()
    monkeypatch.setattr("service.static_cache.write_static_cache_from_zilliz", refresh)

    cache = CachedData()
    cache.init()

    assert cache.get_umap_points() == [
        {
            "ID": "local",
            "Title": "",
            "Year": None,
            "Source": "",
            "umap": None,
        }
    ]
    assert cache.fingerprint == local_fp
    assert cache.zilliz_ready is False
    refresh.assert_not_called()


@pytest.mark.parametrize(
    ("meta_content", "umap_content"),
    [
        ("not json", json.dumps([{"ID": "local"}])),
        (json.dumps(_empty_meta()), json.dumps({"ID": "wrong-type"})),
    ],
)
def test_cached_data_init_refreshes_unusable_local_snapshot_when_remote_available(
    tmp_path, monkeypatch, meta_content, umap_content
):
    meta_p = tmp_path / "meta_data.json"
    umap_p = tmp_path / "umap_data.json"
    fp_p = tmp_path / "cache_fingerprint.json"
    remote_fp = {"collection": "paper_prod", "update_timestamp": 2, "row_count": 2}
    meta_p.write_text(meta_content, encoding="utf-8")
    umap_p.write_text(umap_content, encoding="utf-8")
    fp_p.write_text(json.dumps(remote_fp), encoding="utf-8")
    _patch_cache_paths(monkeypatch, meta_p, umap_p, fp_p)
    monkeypatch.setattr(
        "service.static_cache.get_collection_fingerprint",
        lambda *_args, **_kwargs: remote_fp,
    )

    def fake_write(embedding_type, fingerprint=None):
        meta_p.write_text(json.dumps(_empty_meta()), encoding="utf-8")
        umap_p.write_text(json.dumps([{"ID": "downloaded"}]), encoding="utf-8")
        return {"fingerprint": fingerprint}

    refresh = Mock(side_effect=fake_write)
    monkeypatch.setattr("service.static_cache.write_static_cache_from_zilliz", refresh)

    cache = CachedData()
    cache.init()

    refresh.assert_called_once_with("text-embedding-3-small", fingerprint=remote_fp)
    assert cache.get_umap_points() == [
        {
            "ID": "downloaded",
            "Title": "",
            "Year": None,
            "Source": "",
            "umap": None,
        }
    ]
    assert cache.get_meta_datas() == _empty_meta()
    assert cache.fingerprint == remote_fp


@pytest.mark.parametrize(
    ("meta_content", "umap_content"),
    [
        (json.dumps([]), json.dumps([{"ID": "local"}])),
        (json.dumps(_empty_meta()), "not json"),
    ],
)
def test_cached_data_init_uses_empty_cache_for_unusable_snapshot_without_remote(
    tmp_path, monkeypatch, meta_content, umap_content
):
    meta_p = tmp_path / "meta_data.json"
    umap_p = tmp_path / "umap_data.json"
    fp_p = tmp_path / "cache_fingerprint.json"
    local_fp = {"collection": "paper_prod", "update_timestamp": 1, "row_count": 1}
    meta_p.write_text(meta_content, encoding="utf-8")
    umap_p.write_text(umap_content, encoding="utf-8")
    fp_p.write_text(json.dumps(local_fp), encoding="utf-8")
    _patch_cache_paths(monkeypatch, meta_p, umap_p, fp_p)
    monkeypatch.setattr(
        "service.static_cache.get_collection_fingerprint",
        lambda *_args, **_kwargs: None,
    )
    refresh = Mock()
    monkeypatch.setattr("service.static_cache.write_static_cache_from_zilliz", refresh)

    cache = CachedData()
    cache.init()

    refresh.assert_not_called()
    assert cache.get_umap_points() == []
    assert cache.get_meta_datas() == {}
    assert cache.get_aggregated_metadata() == {}
    assert cache.fingerprint == local_fp
    assert cache.zilliz_ready is False


def test_cached_data_init_refreshes_when_local_files_missing(tmp_path, monkeypatch):
    meta_p = tmp_path / "meta_data.json"
    umap_p = tmp_path / "umap_data.json"
    fp_p = tmp_path / "cache_fingerprint.json"
    remote_fp = {"collection": "paper_prod", "update_timestamp": 2, "row_count": 2}
    _patch_cache_paths(monkeypatch, meta_p, umap_p, fp_p)
    monkeypatch.setattr(
        "service.static_cache.get_collection_fingerprint",
        lambda *_args, **_kwargs: remote_fp,
    )

    def fake_write(embedding_type, fingerprint=None):
        meta_p.write_text(json.dumps(_empty_meta()), encoding="utf-8")
        umap_p.write_text(json.dumps([{"ID": "downloaded"}]), encoding="utf-8")
        return {"fingerprint": fingerprint}

    refresh = Mock(side_effect=fake_write)
    monkeypatch.setattr("service.static_cache.write_static_cache_from_zilliz", refresh)

    cache = CachedData()
    cache.init()

    refresh.assert_called_once_with("text-embedding-3-small", fingerprint=remote_fp)
    assert cache.get_umap_points() == [
        {
            "ID": "downloaded",
            "Title": "",
            "Year": None,
            "Source": "",
            "umap": None,
        }
    ]
    assert cache.fingerprint == remote_fp
    assert cache.zilliz_ready is True


def test_cached_data_init_is_empty_when_missing_local_refresh_fails(
    tmp_path, monkeypatch
):
    remote_fp = {"collection": "paper_prod", "update_timestamp": 2, "row_count": 2}
    _patch_cache_paths(
        monkeypatch,
        tmp_path / "meta_data.json",
        tmp_path / "umap_data.json",
        tmp_path / "cache_fingerprint.json",
    )
    monkeypatch.setattr(
        "service.static_cache.get_collection_fingerprint",
        lambda *_args, **_kwargs: remote_fp,
    )
    monkeypatch.setattr(
        "service.static_cache.write_static_cache_from_zilliz",
        Mock(side_effect=RuntimeError("download failed")),
    )

    cache = CachedData()
    cache.init()

    assert cache.get_umap_points() == []
    assert cache.get_meta_datas() == {}
    assert cache.get_aggregated_metadata() == {}
    assert cache.fingerprint == remote_fp
    assert cache.zilliz_ready is True


def test_cached_data_init_is_empty_when_no_local_cache_or_remote_fingerprint(
    tmp_path, monkeypatch
):
    _patch_cache_paths(
        monkeypatch,
        tmp_path / "meta_data.json",
        tmp_path / "umap_data.json",
        tmp_path / "cache_fingerprint.json",
    )
    monkeypatch.setattr(
        "service.static_cache.get_collection_fingerprint", lambda *_args, **_kwargs: None
    )

    cache = CachedData()
    cache.init()

    assert cache.get_umap_points() == []
    assert cache.get_meta_datas() == {}
    assert cache.get_aggregated_metadata() == {}
    assert cache.fingerprint is None
    assert cache.zilliz_ready is False


@pytest.mark.live
def test_zilliz_fingerprint_smoke_readonly():
    """Live read-only: describe/stats only. Does not write data/*.json."""
    try:
        fp = read_collection_fingerprint()
    except ZillizNotConfiguredError:
        pytest.skip("ZILLIZ_URI / ZILLIZ_TOKEN not set")

    print(f"Zilliz fingerprint: {json.dumps(fp, ensure_ascii=False)}")
    assert fp.get("collection") == "paper_prod"
    assert fp.get("update_timestamp") is not None or fp.get("row_count") is not None
