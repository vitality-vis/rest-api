"""Corpus full-text availability is derived from Zilliz fullpaper_status."""

from repositories.zilliz.mappers import corpus_full_text_available, paper_to_api_response


def test_found_status_means_full_text_available():
    assert corpus_full_text_available({"fullpaper_status": "found"}) is True
    assert corpus_full_text_available({"fullpaper_status": "Found"}) is True


def test_other_statuses_are_unavailable():
    for status in ("not_found", "failed", "not_applicable", "", None):
        assert corpus_full_text_available({"fullpaper_status": status}) is False


def test_api_response_exposes_full_text_available():
    available = paper_to_api_response(
        {
            "paper_uid": "doi:10.1007/11551201_21",
            "title": "Found paper",
            "fullpaper_status": "found",
            "full_paper": True,
        }
    )
    missing = paper_to_api_response(
        {
            "paper_uid": "dblp:conf/ACMdis/Petroski95",
            "title": "Missing paper",
            "fullpaper_status": "not_applicable",
            "full_paper": False,
        }
    )
    assert available["fullTextAvailable"] is True
    assert available["full_paper"] is True
    assert missing["fullTextAvailable"] is False
    assert missing["full_paper"] is False
