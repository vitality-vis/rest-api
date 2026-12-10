from __future__ import annotations

import json

from app.codex.tools import execute_tool
from service.paper_registry import ResolvedLibraryPaper


def _payload(result: dict[str, object]) -> dict[str, object]:
    items = result.get("contentItems")
    assert isinstance(items, list) and items and isinstance(items[0], dict)
    text = items[0].get("text")
    assert isinstance(text, str)
    return json.loads(text)


def test_list_project_library_papers_scope_saved_returns_project_saved_only(monkeypatch):
    monkeypatch.setattr(
        "repositories.supabase.project_papers_repository.list_project_papers",
        lambda **_kwargs: [
            {"paper_id": "p1", "origin": "corpus", "tags": ["Viz"], "azure_file_id": None},
            {"paper_id": "p2", "origin": "user", "tags": ["HCI"], "azure_file_id": "file-2"},
        ],
    )
    monkeypatch.setattr(
        "service.paper_registry.resolve_library_rows",
        lambda **_kwargs: [
            ResolvedLibraryPaper(
                paper_id="p1",
                origin="corpus",
                metadata={
                    "Title": "Paper One",
                    "Abstract": "A" * 1200,
                    "Authors": ["A1"],
                    "Year": 2023,
                    "Source": "CHI",
                    "doi": "10.1/p1",
                },
                library_paper={"tags": ["Viz"], "azure_file_id": None},
            ),
            ResolvedLibraryPaper(
                paper_id="p2",
                origin="user",
                metadata={
                    "Title": "Paper Two",
                    "Abstract": "Short abstract",
                    "Authors": ["A2"],
                    "Year": 2022,
                    "Source": "UIST",
                    "doi": None,
                },
                library_paper={"tags": ["HCI"], "azure_file_id": "file-2"},
            ),
        ],
    )
    monkeypatch.setattr(
        "repositories.supabase.user_paper_full_texts_repository.get_user_paper_full_texts_for_papers",
        lambda **_kwargs: [],
    )

    result = execute_tool(
        user_id="user-1",
        project_id="project-1",
        selected_paper_ids=[],
        effort="low",
        call_id="call-1",
        tool="list_project_library_papers",
        arguments={"scope": "saved"},
        emit=lambda _event: None,
    )

    payload = _payload(result)
    assert result["success"] is True
    assert payload["scope"] == "saved"
    assert payload["total_count"] == 2
    assert payload["returned_count"] == 2
    assert all(item["saved_in_project"] is True for item in payload["papers"])
    assert len(payload["papers"][0]["abstract"]) == 800


def test_list_project_library_papers_scope_full_text_with_tag_filter(monkeypatch):
    monkeypatch.setattr(
        "repositories.supabase.project_papers_repository.list_project_papers",
        lambda **_kwargs: [{"paper_id": "p1"}, {"paper_id": "p2"}, {"paper_id": "p3"}],
    )
    monkeypatch.setattr(
        "service.paper_registry.resolve_library_rows",
        lambda **_kwargs: [
            ResolvedLibraryPaper(
                paper_id="p1",
                origin="corpus",
                metadata={"Title": "One", "Abstract": "A1", "Authors": [], "Source": "CHI"},
                library_paper={"tags": ["ML"]},
            ),
            ResolvedLibraryPaper(
                paper_id="p2",
                origin="corpus",
                metadata={"Title": "Two", "Abstract": "A2", "Authors": [], "Source": "CHI"},
                library_paper={"tags": ["ml"]},
            ),
            ResolvedLibraryPaper(
                paper_id="p3",
                origin="user",
                metadata={"Title": "Three", "Abstract": "A3", "Authors": [], "Source": "UIST"},
                library_paper={"tags": ["Viz"]},
            ),
        ],
    )
    monkeypatch.setattr(
        "repositories.supabase.user_paper_full_texts_repository.get_user_paper_full_texts_for_papers",
        lambda **_kwargs: [{"paper_id": "p2"}],
    )

    result = execute_tool(
        user_id="user-1",
        project_id="project-1",
        selected_paper_ids=[],
        effort="low",
        call_id="call-2",
        tool="list_project_library_papers",
        arguments={"scope": "full_text", "tag": "ML", "include_abstracts": False},
        emit=lambda _event: None,
    )

    payload = _payload(result)
    assert result["success"] is True
    assert payload["total_count"] == 1
    assert payload["returned_count"] == 1
    assert payload["papers"][0]["paper_id"] == "p2"
    assert payload["papers"][0]["full_text_available"] is True
    assert "abstract" not in payload["papers"][0]


def test_list_project_library_papers_missing_auth_or_project_returns_failure():
    unauthenticated = execute_tool(
        user_id=None,
        project_id="project-1",
        selected_paper_ids=[],
        effort="low",
        call_id="call-3",
        tool="list_project_library_papers",
        arguments={},
        emit=lambda _event: None,
    )
    assert unauthenticated["success"] is False

    missing_project = execute_tool(
        user_id="user-1",
        project_id=None,
        selected_paper_ids=[],
        effort="low",
        call_id="call-4",
        tool="list_project_library_papers",
        arguments={},
        emit=lambda _event: None,
    )
    assert missing_project["success"] is False
