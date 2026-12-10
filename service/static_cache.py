"""Local static cache for /getMetaData and /getUmapPoints.

Owns fingerprint comparison, facet aggregation, disk snapshots, and in-process
CachedData. Zilliz IO primitives stay in service.zilliz.
"""
from __future__ import annotations

import json
import math
import gzip
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import config
from logger_config import get_logger
from config import DEFAULT_EMBEDDING_MODEL
from repositories.zilliz.mappers import slim_umap_points
from service import zilliz
from service.metadata_normalizer import normalize_aggregated_metadata, parse_string_list

logging = get_logger()


@dataclass(frozen=True)
class HttpPayload:
    json_bytes: bytes
    gzip_bytes: bytes
    etag: str


def _encode_http_payload(value: Any) -> HttpPayload:
    json_bytes = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return HttpPayload(
        json_bytes=json_bytes,
        gzip_bytes=gzip.compress(json_bytes, compresslevel=6),
        etag=hashlib.sha256(json_bytes).hexdigest(),
    )


def build_compact_umap_points(points: List[dict]) -> dict:
    """Encode slim UMAP points as ordered, lossless columns."""
    columns = {
        "format": "columnar",
        "sources": [],
        "ids": [],
        "titles": [],
        "years": [],
        "sourceIdx": [],
        "x": [],
        "y": [],
    }
    source_indexes = {}
    for point in points:
        source = point.get("Source") or ""
        if source:
            if source not in source_indexes:
                source_indexes[source] = len(columns["sources"])
                columns["sources"].append(source)
            source_index = source_indexes[source]
        else:
            source_index = -1
        umap = point.get("umap")
        coordinates = umap if isinstance(umap, dict) else {}
        columns["ids"].append(point.get("ID"))
        columns["titles"].append(point.get("Title") or "")
        columns["years"].append(point.get("Year"))
        columns["sourceIdx"].append(source_index)
        columns["x"].append(coordinates.get("x"))
        columns["y"].append(coordinates.get("y"))
    return columns


def build_metadata_facets(metadata: dict) -> dict:
    """Return the author and keyword labels needed for filter startup."""
    def labels(summary):
        return [
            label
            for entry in summary
            if isinstance(entry, dict) and isinstance(entry.get("_id"), str)
            if (label := entry["_id"].strip())
        ]

    return {
        "authors": labels(metadata.get("authors_summary") or []),
        "keywords": labels(metadata.get("keywords_summary") or []),
    }


class ZillizFingerprintError(RuntimeError):
    """A collection fingerprint could not be read from Zilliz."""


class ZillizNotConfiguredError(ZillizFingerprintError):
    """Zilliz credentials are not configured for this process."""


def read_collection_fingerprint(
    embedding_type: str = DEFAULT_EMBEDDING_MODEL,
) -> Dict[str, Any]:
    """Read a collection change detector, raising a clear error on failure.

    Uses read-only collection metadata and statistics APIs. Callers that can
    safely fall back to local data should use get_collection_fingerprint().
    """
    collection_name = zilliz.COLLECTION_MAPPING.get(embedding_type, "paper_prod")
    if not config.ZILLIZ_URI or not config.ZILLIZ_TOKEN:
        raise ZillizNotConfiguredError("ZILLIZ_URI / ZILLIZ_TOKEN not set")
    try:
        from pymilvus import MilvusClient

        client = MilvusClient(uri=config.ZILLIZ_URI, token=config.ZILLIZ_TOKEN)
        info = client.describe_collection(collection_name=collection_name) or {}
        update_ts = info.get("update_timestamp")
        if update_ts is None:
            update_ts = info.get("updated_timestamp")

        row_count = None
        try:
            if hasattr(client, "get_collection_stats"):
                stats = client.get_collection_stats(collection_name=collection_name) or {}
            else:
                stats = {}
            if isinstance(stats, dict):
                row_count = stats.get("row_count")
                if row_count is None:
                    row_count = stats.get("rowCount")
        except Exception as e:
            logging.warning(
                "Could not read row count for Zilliz collection %s: %s",
                collection_name,
                e,
            )

        if update_ts is None and row_count is None:
            raise ZillizFingerprintError(
                "Zilliz returned neither update_timestamp nor row_count for "
                f"collection '{collection_name}'"
            )
        return {
            "collection": collection_name,
            "update_timestamp": int(update_ts) if update_ts is not None else None,
            "row_count": int(row_count) if row_count is not None else None,
        }
    except Exception as e:
        if isinstance(e, ZillizFingerprintError):
            raise
        raise ZillizFingerprintError(
            f"Failed to read Zilliz collection fingerprint for "
            f"'{collection_name}': {e}"
        ) from e


def get_collection_fingerprint(
    embedding_type: str = DEFAULT_EMBEDDING_MODEL,
) -> Optional[Dict[str, Any]]:
    """Return a fingerprint, or None when the caller can safely fall back."""
    try:
        return read_collection_fingerprint(embedding_type)
    except ZillizFingerprintError as e:
        logging.warning("%s", e)
        return None


def fingerprints_match(
    local: Optional[Dict[str, Any]],
    remote: Optional[Dict[str, Any]],
) -> bool:
    """Compare change-detection fields only.

    ``queryable_row_count`` is local pull metadata and is ignored here so a
    successful refresh still matches the next remote stats fingerprint.
    """
    if not local or not remote:
        return False
    if local.get("collection") != remote.get("collection"):
        return False
    if local.get("update_timestamp") != remote.get("update_timestamp"):
        return False
    if local.get("row_count") != remote.get("row_count"):
        return False
    return True


def classify_row_count_change(
    local_row_count: Any,
    remote_row_count: Any,
) -> tuple[bool, Optional[float], Optional[float]]:
    """Return ``(is_large, delta, relative_change)`` for usable row counts."""
    try:
        if isinstance(local_row_count, bool) or isinstance(remote_row_count, bool):
            raise ValueError
        local_count = float(local_row_count)
        remote_count = float(remote_row_count)
        if not math.isfinite(local_count) or not math.isfinite(remote_count):
            raise ValueError
    except (TypeError, ValueError):
        return False, None, None

    delta = remote_count - local_count
    relative_change = abs(delta) / abs(local_count) if local_count != 0 else None
    is_large = abs(delta) >= 1000 or (
        relative_change is not None and relative_change >= 0.01
    )
    return is_large, delta, relative_change


def build_cache_mismatch_warning(local_fp: dict, remote_fp: dict) -> str:
    """Build an ANSI-highlighted warning for a stale local static cache."""
    is_large, delta, relative_change = classify_row_count_change(
        local_fp.get("row_count"), remote_fp.get("row_count")
    )
    delta_text = "unavailable"
    if delta is not None:
        delta_text = f"{delta:+g}"
        if relative_change is not None:
            delta_text += f" ({relative_change:.2%} of local)"

    color = "\033[1;31m" if is_large else "\033[1;33m"
    reset = "\033[0m"
    title = (
        "STATIC CACHE MAY BE SIGNIFICANTLY OUT OF DATE"
        if is_large
        else "STATIC CACHE FINGERPRINT MISMATCH"
    )
    explanation = (
        "The row-count change exceeds the large-change threshold."
        if is_large
        else "This may be a small modification or normal Zilliz stats fluctuation."
    )
    separator = "=" * 72
    return (
        f"\n{color}{separator}\n{title}\n{explanation}\n"
        f"local fingerprint: {local_fp}\nremote fingerprint: {remote_fp}\n"
        f"row delta: {delta_text}\n"
        "No automatic refresh was performed; continuing with local static cache.\n"
        "To refresh manually: cd rest-api && "
        "venv/bin/python script/export_zilliz_static_data.py\n"
        f"{separator}{reset}"
    )


def get_aggregated_metadata(
    embedding_type: str = DEFAULT_EMBEDDING_MODEL,
    sample_limit: Optional[int] = None,
) -> Dict[str, Any]:
    """Aggregate filter facets from Zilliz rows.

    Default sample_limit=None fetches the full collection (needed for accurate
    filters / static cache export). Pass an int only for cheap approximate samples.
    """
    docs = zilliz.get_all_metadatas(embedding_type, limit=sample_limit)
    return aggregate_metadata(docs)


def aggregate_metadata(docs: List[dict]) -> Dict[str, Any]:
    """Aggregate filter facets from already-fetched Zilliz rows."""
    if not docs:
        return {
            "authors_summary": [],
            "sources_summary": [],
            "keywords_summary": [],
            "years_summary": [],
            "citation_counts": [],
            "sample_size": 0,
        }

    def aggregate_count(field: str) -> List[Dict[str, Any]]:
        counter = {}
        for doc in docs:
            values = doc.get(field)
            if values is None:
                continue
            if field in ("Authors", "Keywords"):
                values = parse_string_list(values)
            elif not isinstance(values, list):
                values = [values]
            for v in values:
                if v:
                    key_str = str(v).strip()
                    if key_str:
                        counter[key_str] = counter.get(key_str, 0) + 1
        return sorted(
            [{"_id": k, "count": v} for k, v in counter.items()],
            key=lambda x: -x["count"],
        )

    citation_counts = sorted(
        set(
            doc.get("CitationCounts")
            for doc in docs
            if doc.get("CitationCounts") is not None
        )
    )

    return {
        "authors_summary": aggregate_count("Authors"),
        "sources_summary": aggregate_count("Source"),
        "keywords_summary": aggregate_count("Keywords"),
        "years_summary": sorted(aggregate_count("Year"), key=lambda x: x["_id"]),
        "citation_counts": citation_counts,
        "sample_size": len(docs),
    }


def write_static_cache_from_zilliz(
    embedding_type: str = DEFAULT_EMBEDDING_MODEL,
    fingerprint: Optional[dict] = None,
) -> Dict[str, Any]:
    """Pull meta + UMAP from Zilliz and write local snapshot files + fingerprint.

    ``fingerprint["row_count"]`` from ``get_collection_stats`` is treated only as a
    change-detection signal. It can exceed the number of entities scalar ``query``
    can see (Zilliz UI / searchable count), so it must not gate whether a pull is
    complete.
    """
    if fingerprint is None:
        logging.info("Reading Zilliz collection fingerprint...")
        fingerprint = get_collection_fingerprint(embedding_type)
    if not fingerprint:
        raise RuntimeError("Could not read Zilliz collection fingerprint")
    logging.info("Fingerprint: %s", fingerprint)

    logging.info("Fetching metadata and UMAP points from Zilliz in one pass...")
    rows = zilliz.get_all_static_cache_rows(embedding_type)
    pulled_row_count = len(rows)
    if pulled_row_count == 0:
        raise RuntimeError(
            "Refusing to replace static cache with empty Zilliz query results"
        )

    stats_row_count = fingerprint.get("row_count")
    if stats_row_count is not None and int(stats_row_count) != pulled_row_count:
        logging.warning(
            "Zilliz get_collection_stats row_count=%s differs from searchable/"
            "queryable pull size=%s; writing cache from query results "
            "(stats are not used as a completeness gate)",
            stats_row_count,
            pulled_row_count,
        )

    # Persist both signals: stats for change detection, pull size for ops/debug.
    fingerprint = {
        **fingerprint,
        "queryable_row_count": pulled_row_count,
    }

    logging.info("Building metadata and UMAP snapshots from %s rows...", pulled_row_count)
    metadata = normalize_aggregated_metadata(aggregate_metadata(rows))
    umap_points = zilliz.format_umap_points(rows)

    meta_path = Path(config.meta_data_file_path)
    umap_path = Path(config.umap_data_file_path)
    fp_path = Path(config.cache_fingerprint_file_path)
    meta_path.parent.mkdir(parents=True, exist_ok=True)

    meta_path.write_text(json.dumps(metadata, ensure_ascii=False), encoding="utf-8")
    umap_path.write_text(json.dumps(umap_points, ensure_ascii=False), encoding="utf-8")
    fp_path.write_text(
        json.dumps(fingerprint, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    logging.info(
        "Static cache written: meta=%s umap_points=%s fingerprint=%s",
        meta_path,
        len(umap_points),
        fingerprint,
    )
    return {
        "metadata": metadata,
        "umap_points": umap_points,
        "fingerprint": fingerprint,
    }


def load_json_file(path: str, default):
    try:
        with open(path, "r") as f:
            return json.load(f)
    except Exception as e:
        logging.warning("Could not load JSON file %s: %s", path, e)
        return default


class CachedData:
    umap_points = None
    meta_datas = None
    aggregated_metadata = None
    fingerprint = None
    zilliz_ready = False

    def init(self, embedding_type: str = DEFAULT_EMBEDDING_MODEL):
        logging.info("Initializing cached data...")
        # This is a startup readiness snapshot. Reset it on every init so a
        # second app construction cannot inherit stale state from this singleton.
        self.zilliz_ready = False
        meta_path = Path(config.meta_data_file_path)
        umap_path = Path(config.umap_data_file_path)
        fp_path = Path(config.cache_fingerprint_file_path)

        local_fp = load_json_file(str(fp_path), None)
        remote_fp = get_collection_fingerprint(embedding_type)
        self.zilliz_ready = remote_fp is not None
        local_snapshot = self._read_local_snapshot(meta_path, umap_path)

        if local_snapshot is not None:
            if remote_fp and fingerprints_match(local_fp, remote_fp):
                logging.info(
                    "Static cache fingerprint matches Zilliz (%s row_count=%s); loading local files",
                    remote_fp.get("collection"),
                    remote_fp.get("row_count"),
                )
            elif remote_fp:
                logging.warning(build_cache_mismatch_warning(local_fp or {}, remote_fp))
            else:
                logging.warning(
                    "Zilliz fingerprint unavailable; continuing with local static cache "
                    "without automatic refresh"
                )
            self._load_snapshot(local_snapshot)
            self.fingerprint = local_fp
            return

        if remote_fp:
            logging.info(
                "Static cache files missing or unreadable (remote=%s); refreshing from Zilliz",
                remote_fp,
            )
            try:
                written = write_static_cache_from_zilliz(
                    embedding_type, fingerprint=remote_fp
                )
                self._load_from_disk()
                self.fingerprint = written.get("fingerprint") or remote_fp
                return
            except Exception as e:
                logging.error(
                    "Failed to refresh static cache from Zilliz: %s",
                    e,
                    exc_info=True,
                )

        logging.warning(
            "No static cache available; /getMetaData and /getUmapPoints may be empty/slow"
        )
        self.umap_points = []
        self.meta_datas = {}
        self.aggregated_metadata = {}
        self.fingerprint = remote_fp or local_fp
        self._prepare_http_payloads()

    def _read_local_snapshot(
        self, meta_path: Path, umap_path: Path
    ) -> Optional[tuple[dict, list]]:
        if not meta_path.is_file() or not umap_path.is_file():
            return None
        metadata = load_json_file(str(meta_path), None)
        umap_points = load_json_file(str(umap_path), None)
        if not isinstance(metadata, dict) or not isinstance(umap_points, list):
            logging.warning(
                "Static cache snapshot is unusable: metadata must be an object and "
                "UMAP data must be an array"
            )
            return None
        return metadata, umap_points

    def _load_snapshot(self, snapshot: tuple[dict, list]):
        self.meta_datas, raw_umap_points = snapshot
        # Older snapshots still include legacy aliases (umap / ada_umap) and
        # nested nulls; normalize once on load so /getUmapPoints stays lean
        # without requiring an immediate cache rebuild.
        self.umap_points = slim_umap_points(raw_umap_points)
        logging.info("Loaded %s UMAP points from file", len(self.umap_points))
        self.aggregated_metadata = normalize_aggregated_metadata(self.meta_datas)
        logging.info("Loaded aggregated metadata from file")
        self._prepare_http_payloads()

    def _prepare_http_payloads(self):
        self._serialized_umap_ref = self.umap_points
        self._umap_http_payload = _encode_http_payload(self.umap_points)
        self._compact_umap_http_payload = _encode_http_payload(
            build_compact_umap_points(self.umap_points)
        )
        self._serialized_metadata_ref = self.aggregated_metadata
        self._metadata_http_payload = _encode_http_payload(self.aggregated_metadata)
        self._metadata_facets_http_payload = _encode_http_payload(
            build_metadata_facets(self.aggregated_metadata)
        )

    def get_umap_points_http_payload(self) -> HttpPayload:
        current = self.get_umap_points()
        if current is self.__dict__.get("_serialized_umap_ref") and "_umap_http_payload" in self.__dict__:
            return self._umap_http_payload
        return _encode_http_payload(current)

    def get_aggregated_metadata_http_payload(self) -> HttpPayload:
        current = self.get_aggregated_metadata()
        if current is self.__dict__.get("_serialized_metadata_ref") and "_metadata_http_payload" in self.__dict__:
            return self._metadata_http_payload
        return _encode_http_payload(current)

    def get_compact_umap_points_http_payload(self) -> HttpPayload:
        current = self.get_umap_points()
        if current is self.__dict__.get("_serialized_umap_ref") and "_compact_umap_http_payload" in self.__dict__:
            return self._compact_umap_http_payload
        return _encode_http_payload(build_compact_umap_points(current))

    def get_metadata_facets_http_payload(self) -> HttpPayload:
        current = self.get_aggregated_metadata()
        if current is self.__dict__.get("_serialized_metadata_ref") and "_metadata_facets_http_payload" in self.__dict__:
            return self._metadata_facets_http_payload
        return _encode_http_payload(build_metadata_facets(current))

    def _load_from_disk(self):
        snapshot = self._read_local_snapshot(
            Path(config.meta_data_file_path), Path(config.umap_data_file_path)
        )
        if snapshot is None:
            raise RuntimeError("Newly written static cache snapshot is unusable")
        self._load_snapshot(snapshot)

    def get_umap_points(self):
        return self.umap_points

    def get_meta_datas(self):
        return self.meta_datas

    def get_aggregated_metadata(self):
        """Return cached aggregated metadata."""
        return self.aggregated_metadata


cached_data = CachedData()
