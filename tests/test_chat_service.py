"""Flask-free Chat application service tests."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from typing import Any

import pytest

from app.chat.events import ChatEvent, PapersResult, RunCompleted, RunFailed, TextDelta, TokenUsage
from app.chat.sse import SSEEncoder
from app.chat.models import (
    ChatConflictError,
    ChatTurnRequest,
    ChatUnauthorizedError,
    ChatValidationError,
    PreparedChatTurn,
)
from app.chat.request_service import (
    MAX_MESSAGE_CONTEXT_CHARS,
    build_chat_turn_request,
    normalise_context,
    prepare_chat_turn,
)
from app.chat.runner_adapter import build_agent_request
from app.codex.custom_provider import CustomApiConfig
from app.chat.service import FALLBACK_TEXT, iter_chat_turn_events


@pytest.fixture(autouse=True)
def project_scope(monkeypatch):
    project_id = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
    monkeypatch.setattr(
        "app.chat.request_service.verify_access_token",
        lambda _token: "33333333-3333-3333-3333-333333333333",
    )
    monkeypatch.setattr(
        "app.chat.request_service.get_project",
        lambda **_kwargs: {"id": project_id},
    )


async def _fake_runner(_request: Any) -> AsyncIterator[str]:
    yield "Hello"
    yield ", world"


async def _failing_runner(_request: Any) -> AsyncIterator[str]:
    yield "partial "
    raise RuntimeError("boom")
    if False:  # pragma: no cover
        yield ""


async def _collect_events(prepared: PreparedChatTurn, run_agent) -> list[ChatEvent]:
    return [
        event
        async for event in iter_chat_turn_events(
            prepared,
            run_agent=run_agent,
            logger=logging.getLogger("test-chat-service"),
        )
    ]


def test_normalise_context_preserves_paper_selection_during_compaction():
    paper_selection = {"source": "map", "group": "saved"}
    context = normalise_context(
        {
            "selectedPapers": [
                {"id": "paper-1", "title": "Paper 1", "abstract": "a" * 7_000}
            ],
            "paperSelection": paper_selection,
        }
    )

    assert context["paperSelection"] == paper_selection
    assert context["selectedPapers"] == [
        {"id": "paper-1", "title": "Paper 1", "abstract": "a" * 1_000}
    ]


def test_normalise_context_oversized_paper_selection_cannot_bypass_size_bound():
    context = normalise_context(
        {
            "selectedPapers": [
                {"id": f"paper-{index}", "title": f"Paper {index}"}
                for index in range(500)
            ],
            "paperSelection": {"label": "x" * MAX_MESSAGE_CONTEXT_CHARS},
        }
    )

    encoded = json.dumps(context, ensure_ascii=False, separators=(",", ":"))
    assert len(encoded) <= MAX_MESSAGE_CONTEXT_CHARS
    assert "paperSelection" not in context
    assert context["selectedPapers"]


def test_build_chat_turn_request_requires_project_id():
    with pytest.raises(ChatValidationError, match="project_id is required"):
        build_chat_turn_request({"text": "Hi"})


def test_chat_effort_defaults_to_medium():
    data = {"text": "Hi", "project_id": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"}

    assert ChatTurnRequest(**data).effort == "medium"
    assert build_chat_turn_request(data).effort == "medium"
    assert build_chat_turn_request({**data, "effort": "invalid"}).effort == "medium"


def test_byok_request_skips_builtin_model_validation(monkeypatch):
    monkeypatch.setattr("app.codex.custom_provider.socket.getaddrinfo", lambda *_a, **_k: [
        (2, 1, 0, "", ("8.8.8.8", 443))
    ])
    request = build_chat_turn_request({
        "text": "Hi", "project_id": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
        "model": "custom-model", "custom_api": {
            "base_url": "https://example.com/v1", "api_key": "secret", "model": "custom-model"
        },
        "context": {"selectedPapers": [], "custom_api": {"api_key": "secret"}},
    })
    assert request.custom_api.model == "custom-model"
    assert request.message_context == {"selectedPapers": []}
    prepared = PreparedChatTurn(request=request, user_id="user", history=[])
    assert build_agent_request(prepared).custom_api == request.custom_api


def test_byok_preparation_loads_history_with_existing_thread(monkeypatch):
    request = ChatTurnRequest(
        text="Hi", project_id="aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
        chat_id="chat-1", authorization_header="Bearer token",
        custom_api=CustomApiConfig("https://example.com/v1", "secret", "m"),
    )
    seen = {}
    monkeypatch.setattr("app.chat.request_service.get_thread_id", lambda *_a: "existing")

    def fake_prepare(**kwargs):
        seen.update(kwargs)
        return ("33333333-3333-3333-3333-333333333333", request.project_id,
                [{"role": "user", "content": "Earlier"}], False)

    monkeypatch.setattr("app.chat.request_service.prepare_persisted_chat_turn", fake_prepare)
    prepared = prepare_chat_turn(request)
    assert seen["include_history"] is True
    assert seen["context"] == {}
    assert prepared.has_codex_thread is False
    assert prepared.history == [{"role": "user", "content": "Earlier"}]


def test_build_chat_turn_request_rejects_empty_text():
    with pytest.raises(ChatValidationError, match="Please Input Your Text"):
        build_chat_turn_request({"text": "   ", "project_id": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"})


def test_build_chat_turn_request_rejects_malformed_client_request_id():
    with pytest.raises(ChatValidationError, match="client_request_id must be a UUID"):
        build_chat_turn_request({"text": "Hi", "project_id": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa", "client_request_id": "req-1"})


def test_build_chat_turn_request_normalises_client_request_uuid():
    request = build_chat_turn_request(
        {
            "text": "Hi",
            "project_id": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
            "client_request_id": "CCCCCCCC-CCCC-4CCC-8CCC-CCCCCCCCCCCC",
        }
    )
    assert request.client_request_id == "cccccccc-cccc-4ccc-8ccc-cccccccccccc"


def test_build_chat_turn_request_guest_history():
    request = build_chat_turn_request(
        {
            "text": "Hi",
            "project_id": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
            "chat_id": "c1",
            "history": [
                {"role": "user", "content": "earlier"},
                {"role": "assistant", "content": "reply"},
            ],
        }
    )
    assert request.text == "Hi"
    assert request.chat_id == "c1"
    assert request.guest_history == [
        {"role": "user", "content": "earlier"},
        {"role": "assistant", "content": "reply"},
    ]



def test_build_chat_turn_request_derives_union_from_groups():
    request = build_chat_turn_request({
        "text": "Compare them",
        "project_id": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
        "paper_groups": {
            "library": ["paper-1", "paper-2"],
            "map": ["paper-2", "paper-3"],
        },
    })

    assert request.paper_ids == ["paper-1", "paper-2", "paper-3"]
    assert request.paper_groups == {
        "library": ["paper-1", "paper-2"],
        "map": ["paper-2", "paper-3"],
    }


def test_build_chat_turn_request_rejects_too_many_selected_papers():
    with pytest.raises(ChatValidationError, match="maximum of 10,000"):
        build_chat_turn_request({
            "text": "Summarize",
            "project_id": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
            "paper_groups": {"map": [f"paper-{index}" for index in range(10_001)]},
        })

def test_prepare_chat_turn_requires_authentication():
    request = ChatTurnRequest(
        project_id="aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
        text="Hi",
        chat_id="guest-1",
        guest_history=[{"role": "user", "content": "before"}],
    )
    with pytest.raises(ChatUnauthorizedError, match="Unauthorized"):
        prepare_chat_turn(request)


def test_prepare_authenticated_turn_uses_one_atomic_repository_call(monkeypatch):
    request = ChatTurnRequest(
        project_id="aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
        text="Hi",
        chat_id="11111111-1111-1111-1111-111111111111",
        user_message_id="22222222-2222-2222-2222-222222222222",
        authorization_header="Bearer signed-token",
    )
    seen: dict[str, Any] = {}

    monkeypatch.setattr(
        "app.chat.request_service._jwt_subject_hint",
        lambda _token: "33333333-3333-3333-3333-333333333333",
    )
    monkeypatch.setattr(
        "app.chat.request_service.get_thread_id",
        lambda user_id, chat_id: "thread-1",
    )

    def fake_prepare(**kwargs):
        seen.update(kwargs)
        return ("33333333-3333-3333-3333-333333333333", "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa", [], False)

    monkeypatch.setattr(
        "app.chat.request_service.prepare_persisted_chat_turn", fake_prepare
    )

    prepared = prepare_chat_turn(request)

    assert prepared.user_id == "33333333-3333-3333-3333-333333333333"
    assert prepared.has_codex_thread is True
    assert prepared.history == []
    assert seen["access_token"] == "signed-token"
    assert seen["project_id"] == "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
    assert seen["include_history"] is False


def test_prepare_v2_turn_includes_history_despite_codex_mapping(monkeypatch):
    request = ChatTurnRequest(
        project_id="aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
        text="Hi",
        chat_id="11111111-1111-1111-1111-111111111111",
        user_message_id="22222222-2222-2222-2222-222222222222",
        authorization_header="Bearer signed-token",
    )
    seen: dict[str, Any] = {}
    monkeypatch.setattr("app.chat.request_service.config.CHAT_RUNTIME", "v2")
    monkeypatch.setattr(
        "app.chat.request_service._jwt_subject_hint",
        lambda _token: "33333333-3333-3333-3333-333333333333",
    )
    monkeypatch.setattr(
        "app.chat.request_service.get_thread_id", lambda _user_id, _chat_id: "thread-1"
    )

    def fake_prepare(**kwargs):
        seen.update(kwargs)
        return (
            "33333333-3333-3333-3333-333333333333",
            "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
            [{"role": "user", "content": "Earlier"}],
            False,
        )

    monkeypatch.setattr(
        "app.chat.request_service.prepare_persisted_chat_turn", fake_prepare
    )

    prepared = prepare_chat_turn(request)

    assert seen["include_history"] is True
    assert prepared.has_codex_thread is False
    assert prepared.history == [{"role": "user", "content": "Earlier"}]


def test_build_agent_request_v2():
    prepared = PreparedChatTurn(
        request=ChatTurnRequest(
            project_id="aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
            text="Find papers",
            chat_id="c1",
            effort="medium",
            pipeline="v2",
            requested_mode="search",
            paper_ids=["p1"],
        ),
        user_id=None,
        history=[{"role": "user", "content": "prev"}],
    )
    agent_request = build_agent_request(prepared)
    assert agent_request.text == "Find papers"
    assert agent_request.chat_id == "c1"
    assert agent_request.history == [{"role": "user", "content": "prev"}]
    assert agent_request.effort == "medium"
    assert agent_request.selected_paper_ids == ["p1"]
    assert agent_request.requested_mode == "search"


def test_iter_chat_turn_events_without_flask_context():
    prepared = PreparedChatTurn(
        request=ChatTurnRequest(project_id="aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa", text="Hello", chat_id="t1"),
        user_id=None,
        history=[],
    )
    events = asyncio.run(_collect_events(prepared, _fake_runner))
    assert [e for e in events if isinstance(e, TextDelta)] == [
        TextDelta(text="Hello"),
        TextDelta(text=", world"),
    ]
    assert isinstance(events[-1], RunCompleted)
    assert events[-1].duration_ms >= 0


def test_iter_chat_turn_events_fallback_on_runner_error():
    prepared = PreparedChatTurn(
        request=ChatTurnRequest(project_id="aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa", text="Hello", chat_id="t2"),
        user_id=None,
        history=[],
    )
    events = asyncio.run(_collect_events(prepared, _failing_runner))
    deltas = [e.text for e in events if isinstance(e, TextDelta)]
    assert deltas == ["partial ", FALLBACK_TEXT]
    assert isinstance(events[-1], RunFailed)
    assert events[-1].message == FALLBACK_TEXT
    assert "boom" not in events[-1].message


def test_authenticated_turn_persists_assistant_on_completion(monkeypatch):
    saved: dict[str, Any] = {}

    def fake_save_assistant_result(**kwargs):
        saved.update(kwargs)
        return True

    monkeypatch.setattr(
        "app.chat.service.save_assistant_result", fake_save_assistant_result
    )
    prepared = PreparedChatTurn(
        request=ChatTurnRequest(
            project_id="aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
            text="Hello",
            chat_id="auth-1",
            assistant_message_id="asst-1",
        ),
        user_id="user-1",
        history=[],
    )
    events = asyncio.run(_collect_events(prepared, _fake_runner))
    assert isinstance(events[-1], RunCompleted)
    assert saved["conversation_id"] == "auth-1"
    assert saved["text"] == "Hello, world"
    assert saved["status"] == "completed"
    assert saved["message_id"] == "asst-1"
    assert saved["error_message"] is None


def test_token_usage_is_persisted_and_reported_in_completion(monkeypatch):
    saved: dict[str, Any] = {}
    monkeypatch.setattr(
        "app.chat.service.save_assistant_result",
        lambda **kwargs: saved.update(kwargs) or True,
    )
    usage = TokenUsage(
        input_tokens=12, cached_input_tokens=3, output_tokens=5,
        reasoning_output_tokens=2, total_tokens=17,
        model="test-model", provider="custom", model_context_window=128000,
    )

    async def runner(_request):
        yield TextDelta(text="Answer")
        yield PapersResult(ids=["paper-1"], ranked_ids=["paper-1"], policy="test", effort="low")
        yield usage

    prepared = PreparedChatTurn(
        request=ChatTurnRequest(
            project_id="aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
            text="Hello", chat_id="usage-chat",
        ),
        user_id="usage-user", history=[],
    )
    events = asyncio.run(_collect_events(prepared, runner))
    assert not any(isinstance(event, TokenUsage) for event in events)
    assert saved["context"] == {
        "papersResult": {
            "ids": ["paper-1"], "rankedIds": ["paper-1"],
            "policy": "test", "effort": "low", "countKnown": False,
        },
        "tokenUsage": usage.to_dict(),
    }
    assert saved["text"] == "Answer"
    assert isinstance(events[-1], RunCompleted)
    assert events[-1].usage == usage
    frame = SSEEncoder().encode(events[-1])
    payload = json.loads(frame.split("data: ", 1)[1].split("\n", 1)[0])
    assert payload["data"]["usage"] == usage.to_dict()
    assert "usage" not in json.loads(
        SSEEncoder().encode(RunCompleted(duration_ms=1)).split("data: ", 1)[1].split("\n", 1)[0]
    )["data"]


def test_authenticated_turn_persists_failed_on_client_disconnect(monkeypatch):
    """aclose mid-stream must still save assistant as failed (old finally behavior)."""
    saved: dict[str, Any] = {}

    def fake_save_assistant_result(**kwargs):
        saved.update(kwargs)
        return True

    monkeypatch.setattr(
        "app.chat.service.save_assistant_result", fake_save_assistant_result
    )
    prepared = PreparedChatTurn(
        request=ChatTurnRequest(
            project_id="aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
            text="Hello",
            chat_id="auth-disconnect",
            assistant_message_id="asst-disconnect",
        ),
        user_id="user-1",
        history=[],
    )

    async def _disconnect_after_first_delta() -> None:
        agen = iter_chat_turn_events(
            prepared,
            run_agent=_fake_runner,
            logger=logging.getLogger("test-chat-service"),
        ).__aiter__()
        first = await agen.__anext__()
        assert isinstance(first, TextDelta)
        assert first.text == "Hello"
        await agen.aclose()

    asyncio.run(_disconnect_after_first_delta())
    assert saved["conversation_id"] == "auth-disconnect"
    assert saved["text"] == "Hello"
    assert saved["status"] == "failed"
    assert saved["message_id"] == "asst-disconnect"
    assert saved["error_message"] is None


def test_prepare_duplicate_request_returns_conflict(monkeypatch):
    request = ChatTurnRequest(
        project_id="aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
        text="Hi",
        chat_id="11111111-1111-1111-1111-111111111111",
        user_message_id="22222222-2222-2222-2222-222222222222",
        client_request_id="44444444-4444-4444-4444-444444444444",
        authorization_header="Bearer signed-token",
    )
    monkeypatch.setattr(
        "app.chat.request_service.prepare_persisted_chat_turn",
        lambda **_kwargs: (
            "33333333-3333-3333-3333-333333333333", "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa", [], True
        ),
    )
    monkeypatch.setattr(
        "app.chat.request_service._jwt_subject_hint", lambda _token: None
    )

    with pytest.raises(ChatConflictError, match="already been submitted"):
        prepare_chat_turn(request)


def test_codex_persistence_failure_drops_thread_mapping(monkeypatch):
    dropped: list[tuple[str | None, str]] = []
    monkeypatch.setattr("app.chat.service.config.CHAT_RUNTIME", "codex")
    monkeypatch.setattr(
        "app.chat.service.save_assistant_result", lambda **_kwargs: False
    )
    monkeypatch.setattr(
        "app.codex.threads.drop_thread_id",
        lambda user_id, chat_id: dropped.append((user_id, chat_id)),
    )
    prepared = PreparedChatTurn(
        request=ChatTurnRequest(
            project_id="aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
            text="Hello", chat_id="auth-codex", assistant_message_id="asst-codex"
        ),
        user_id="user-codex",
        history=[],
        has_codex_thread=True,
    )

    events = asyncio.run(_collect_events(prepared, _fake_runner))

    assert dropped == [("user-codex", "auth-codex")]
    assert isinstance(events[-1], RunFailed)
    assert events[-1].error_code == "persistence_failed"


def test_completion_waits_for_assistant_persistence(monkeypatch):
    monkeypatch.setattr("app.chat.service.config.CHAT_RUNTIME", "deterministic")
    monkeypatch.setattr(
        "app.chat.service.save_assistant_result", lambda **_kwargs: False
    )
    prepared = PreparedChatTurn(
        request=ChatTurnRequest(
            project_id="aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
            text="Hello", chat_id="auth-2", assistant_message_id="asst-2"
        ),
        user_id="user-1",
        history=[],
    )
    events = asyncio.run(_collect_events(prepared, _fake_runner))
    assert not any(isinstance(event, RunCompleted) for event in events)
    assert isinstance(events[-1], RunFailed)
    assert events[-1].error_code == "persistence_failed"
