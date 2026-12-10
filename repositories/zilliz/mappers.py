"""Conversions between Milvus results and the application's paper dictionaries."""
from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional, Tuple

from model.paper import PaperResponse
from service.metadata_normalizer import parse_string_list


SCALAR_FIELDS = [
    "paper_uid",
    "dblp_key",
    "doi",
    "umap",
    "title",
    "abstract",
    "authors",
    "keywords",
    "source",
    "dblp_source",
    "year",
    "citation_count",
    "full_paper",
    "fullpaper_status",
]


def corpus_full_text_available(doc: dict) -> bool:
    """Whether online/corpus full text is marked available for this paper."""
    status = doc.get("fullpaper_status")
    if isinstance(status, str) and status.strip().lower() == "found":
        return True
    if doc.get("fullTextAvailable") is True or doc.get("full_text_available") is True:
        return True
    return False


def entity_to_metadata(entity: Any) -> Optional[Dict[str, Any]]:
    """Convert a legacy PyMilvus hit entity into a scalar-field dictionary."""
    if entity is None:
        return None

    metadata: Dict[str, Any] = {}
    if isinstance(entity, dict):
        for key, value in entity.items():
            if key in SCALAR_FIELDS or key == "score":
                metadata[key] = value
            elif key.lower() in (field.lower() for field in SCALAR_FIELDS):
                canonical_key = next(field for field in SCALAR_FIELDS if field.lower() == key.lower())
                metadata[canonical_key] = value
    else:
        for key in SCALAR_FIELDS:
            if hasattr(entity, "get") and callable(entity.get):
                metadata[key] = entity.get(key) or entity.get(key.lower())
            else:
                metadata[key] = getattr(entity, key, None) or getattr(entity, key.lower(), None)
    if metadata.get("id") is not None and metadata.get("paper_uid") is None:
        metadata["paper_uid"] = metadata["id"]
    return metadata if metadata.get("paper_uid") is not None else None


def row_to_metadata(row: dict) -> dict:
    """Return a Milvus row in the internal metadata representation."""
    return row


def search_hit_to_id_and_distance(hit: Any) -> Tuple[Optional[str], Optional[float]]:
    """Extract the ID and distance from either MilvusClient or legacy ORM hits."""
    if isinstance(hit, dict):
        entity = hit.get("entity") or hit
        document_id = entity.get("paper_uid") or entity.get("id") or hit.get("id")
        distance = hit.get("distance")
    else:
        entity = getattr(hit, "entity", hit)
        if hasattr(entity, "get"):
            document_id = entity.get("paper_uid") or entity.get("id")
        else:
            document_id = getattr(entity, "paper_uid", None) or getattr(entity, "id", None)
        distance = getattr(hit, "distance", None)

    if document_id is None:
        return None, distance
    return str(document_id), distance


# Scatter plots do not need full float64 JSON; 4 decimals keeps map layout stable
# while cutting a large share of the /getUmapPoints payload.
_UMAP_COORD_DECIMALS = 4


def parse_coordinates(value: Any):
    """Decode current UMAP coordinate objects and normalize legacy arrays."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except Exception:
            return None
    if isinstance(value, dict):
        return value
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return {"x": value[0], "y": value[1]}
    return None


def slim_coordinates(value: Any) -> Optional[Dict[str, float]]:
    """Keep only finite x/y, rounded for a smaller static UMAP payload."""
    coords = parse_coordinates(value)
    if not isinstance(coords, dict):
        return None
    try:
        x = float(coords["x"])
        y = float(coords["y"])
    except (KeyError, TypeError, ValueError):
        return None
    if not math.isfinite(x) or not math.isfinite(y):
        return None
    return {
        "x": round(x, _UMAP_COORD_DECIMALS),
        "y": round(y, _UMAP_COORD_DECIMALS),
    }


def slim_umap_point(point: dict) -> dict:
    """Normalize one UMAP snapshot point to the lean public schema.

    Public key is ``umap``. Older snapshots may still carry ``specter_umap`` /
    ``ada_umap``; those are accepted on read and dropped from the output.
    Nested nulls such as ``embedding_model`` are also stripped.
    """
    paper_id = point.get("ID") or point.get("paper_uid")
    coordinates = slim_coordinates(
        point.get("umap")
        if point.get("umap") is not None
        else point.get("specter_umap", point.get("ada_umap"))
    )
    return {
        "ID": str(paper_id) if paper_id else None,
        "Title": point.get("Title", point.get("title", "")) or "",
        "Year": point.get("Year", point.get("year")),
        "Source": point.get("Source", point.get("source", "")) or "",
        "umap": coordinates,
    }


def slim_umap_points(points: List[dict]) -> List[dict]:
    """Normalize a UMAP snapshot list for cache storage and /getUmapPoints."""
    return [slim_umap_point(point) for point in points if isinstance(point, dict)]


def row_to_umap_point(row: dict) -> dict:
    """Convert a Zilliz row or API paper into the lean UMAP snapshot shape."""
    return slim_umap_point(row)


def rows_to_umap_points(rows: List[dict]) -> List[dict]:
    """Convert Zilliz rows into the UMAP snapshot format."""
    return [row_to_umap_point(row) for row in rows]


def paper_to_api_response(doc: dict) -> dict:
    """Format a paper dict into the REST API representation.

    TODO: Move this API-specific serializer to ``api/schemas`` or
    ``api/serializers`` when response schemas are introduced. It remains here
    during the repository migration to keep the existing frontend contract
    stable.
    """
    score = None
    try:
        raw_score = doc.get("score")
        if raw_score is not None:
            parsed_score = float(raw_score)
            if math.isfinite(parsed_score):
                score = parsed_score
    except Exception:
        pass

    paper = PaperResponse(
        ID=doc.get("paper_uid") or doc.get("id"),
        Title=doc.get("title") or "",
        Abstract=doc.get("abstract") or "",
        Authors=parse_string_list(doc.get("authors") or ""),
        Keywords=parse_string_list(doc.get("keywords") or ""),
        Source=doc.get("source") or "",
        Year=doc.get("year"),
        CitationCounts=doc.get("citation_count"),
        doi=doc.get("doi"),
        dblp_key=doc.get("dblp_key"),
        dblp_source=doc.get("dblp_source"),
        full_paper=doc.get("full_paper"),
        full_text_available=corpus_full_text_available(doc),
        umap=parse_coordinates(doc.get("umap")),
        score=score,
    )
    if hasattr(paper, "model_dump"):
        result = paper.model_dump(by_alias=True)
    else:
        result = paper.dict(by_alias=True)
    result["fullpaper_status"] = doc.get("fullpaper_status")
    return result
