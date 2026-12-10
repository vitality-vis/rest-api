"""Public corpus bootstrap endpoints (UMAP + filter metadata)."""

from flask import Blueprint, Response, current_app, jsonify, request
from flask_cors import cross_origin

from service import zilliz
from service.static_cache import build_metadata_facets, cached_data


corpus_bp = Blueprint("corpus", __name__)
CORPUS_CACHE_CONTROL = "public, max-age=300, stale-while-revalidate=86400"


def _cached_response(payload):
    headers = {
        "Cache-Control": CORPUS_CACHE_CONTROL,
        "Vary": "Accept-Encoding",
    }
    # Both encodings represent the same JSON value, so use a weak validator.
    etag = f'W/"{payload.etag}"'
    headers["ETag"] = etag
    if request.if_none_match.contains_weak(payload.etag):
        return Response(status=304, headers=headers)
    if request.accept_encodings["gzip"] > 0:
        headers["Content-Encoding"] = "gzip"
        body = payload.gzip_bytes
    else:
        body = payload.json_bytes
    return Response(body, content_type="application/json", headers=headers)


@corpus_bp.route("/getUmapPoints", methods=["GET"])
@cross_origin()
def get_umap_points():
    """Return cached UMAP projection points used to initialise the visualization."""
    if request.args.get("format") == "compact":
        return _cached_response(cached_data.get_compact_umap_points_http_payload())
    return _cached_response(cached_data.get_umap_points_http_payload())


@corpus_bp.route("/getMetaData", methods=["GET"])
@cross_origin()
def get_metadata():
    """Return cached filter facets, falling back to a live aggregation if needed."""
    cached_metadata = cached_data.get_aggregated_metadata()
    if request.args.get("format") == "facets":
        if cached_metadata:
            return _cached_response(cached_data.get_metadata_facets_http_payload())
        current_app.logger.warning(
            "Metadata cache not available; computing filter facets in real time"
        )
        return jsonify(build_metadata_facets({
            "authors_summary": zilliz.get_distinct_authors_with_counts(),
            "keywords_summary": zilliz.get_distinct_keywords_with_counts(),
        }))
    if cached_metadata:
        return _cached_response(cached_data.get_aggregated_metadata_http_payload())

    current_app.logger.warning(
        "Metadata cache not available; computing filter facets in real time"
    )
    return jsonify({
        "authors_summary": zilliz.get_distinct_authors_with_counts(),
        "sources_summary": zilliz.get_distinct_sources_with_counts(),
        "keywords_summary": zilliz.get_distinct_keywords_with_counts(),
        "years_summary": zilliz.get_distinct_years_with_counts(),
        "citation_counts": zilliz.get_distinct_citation_counts(),
    })
