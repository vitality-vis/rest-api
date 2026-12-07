"""Lean /getUmapPoints snapshot shape."""

from __future__ import annotations

import json

from repositories.zilliz.mappers import row_to_umap_point, slim_umap_point, slim_umap_points


def test_row_to_umap_point_drops_legacy_aliases_and_null_embedding_model():
    point = row_to_umap_point(
        {
            "paper_uid": "dblp:conf/chi/Example25",
            "title": "Example Paper",
            "year": 2025,
            "source": "CHI",
            "umap": {
                "x": -0.48516544699668884,
                "y": 9.318831443786621,
                "embedding_model": None,
            },
            "ada_umap": None,
        }
    )

    assert point == {
        "ID": "dblp:conf/chi/Example25",
        "Title": "Example Paper",
        "Year": 2025,
        "Source": "CHI",
        "umap": {"x": -0.4852, "y": 9.3188},
    }
    assert "specter_umap" not in point
    assert "ada_umap" not in point


def test_slim_umap_point_normalizes_fat_cache_rows():
    fat = {
        "ID": "1",
        "Title": "T",
        "Year": 2024,
        "Source": "VIS",
        "ada_umap": None,
        "umap": {"x": 1.23456, "y": 2.34567, "embedding_model": None},
        "umap": {"x": 1.23456, "y": 2.34567, "embedding_model": None},
    }

    assert slim_umap_point(fat) == {
        "ID": "1",
        "Title": "T",
        "Year": 2024,
        "Source": "VIS",
        "umap": {"x": 1.2346, "y": 2.3457},
    }


def test_slim_umap_points_skips_non_dicts():
    assert slim_umap_points([{"ID": "ok"}, "skip", None]) == [  # type: ignore[list-item]
        {
            "ID": "ok",
            "Title": "",
            "Year": None,
            "Source": "",
            "umap": None,
        }
    ]


def test_slim_payload_is_much_smaller_than_legacy_shape():
    fat = {
        "ID": "dblp:conf/ACMdis/Petroski95",
        "Title": "The Evolution of Useful Things.",
        "Year": 1995,
        "Source": "DIS",
        "ada_umap": None,
        "umap": {
            "x": -0.48516544699668884,
            "y": 9.318831443786621,
            "embedding_model": None,
        },
        "umap": {
            "x": -0.48516544699668884,
            "y": 9.318831443786621,
            "embedding_model": None,
        },
    }
    slim = slim_umap_point(fat)
    fat_bytes = len(json.dumps(fat, ensure_ascii=False))
    slim_bytes = len(json.dumps(slim, ensure_ascii=False))
    assert slim_bytes < fat_bytes * 0.7
