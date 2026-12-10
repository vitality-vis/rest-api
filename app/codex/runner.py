"""Chat runner backed by a local Codex app-server process."""

from __future__ import annotations

import asyncio
import logging
import os
import re
import tempfile
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import config
from app.chat.events import AgentAction, PapersResult, TextDelta, TokenUsage
from app.chat.run_control import RunControl
from app.codex.client import CodexClient, get_shared_client
from app.codex.custom_provider import CustomApiConfig, custom_subprocess_env, write_custom_codex_config
from app.codex.resources import install_managed_skills
from app.codex.threads import drop_thread_id, get_thread_id, put_thread_id
from app.codex.tools import (
    DYNAMIC_TOOLS,
    _PRESENT_PAPERS_TOTAL_CAP,
    execute_tool,
)

logger = logging.getLogger(__name__)

_CITATION_RE = re.compile(r"\[\[ID:([^\]\s]+)\]\]")


@dataclass
class _ConversationLock:
    lock: threading.Lock = field(default_factory=threading.Lock)
    users: int = 0


_conversation_locks_guard = threading.Lock()
_conversation_locks: dict[tuple[str, str], _ConversationLock] = {}


@asynccontextmanager
async def _serialize_conversation(
    user_id: object, chat_id: object, control: RunControl | None
):
    """Serialize one conversation across worker loops with abortable waiting."""
    key = (str(user_id or ""), str(chat_id or ""))
    with _conversation_locks_guard:
        entry = _conversation_locks.setdefault(key, _ConversationLock())
        entry.users += 1

    acquired = False
    try:
        while not acquired:
            if control is not None:
                control.raise_if_aborted()
            # A bounded acquire lets cancellation/deadlines release the executor
            # worker promptly and can never acquire later as an orphaned waiter.
            attempt = asyncio.get_running_loop().run_in_executor(
                None, entry.lock.acquire, True, 0.05
            )
            try:
                acquired = await asyncio.shield(attempt)
            except BaseException:
                # Shield keeps the bounded attempt observable. If it won the
                # race, release the lock before propagating task cancellation.
                if await attempt:
                    entry.lock.release()
                raise
        if control is not None:
            control.raise_if_aborted()
        yield
    finally:
        if acquired:
            entry.lock.release()
        _release_conversation_entry(key, entry)


def _release_conversation_entry(
    key: tuple[str, str], entry: _ConversationLock
) -> None:
    with _conversation_locks_guard:
        entry.users -= 1
        if entry.users == 0 and _conversation_locks.get(key) is entry:
            del _conversation_locks[key]

from app.codex.resources import load_developer_instructions

DEVELOPER_INSTRUCTIONS = load_developer_instructions()


async def run(request: Any, *, client: CodexClient | None = None) -> AsyncIterator[object]:
    """Run one serialized Codex turn on the conversation's thread."""
    control = request.control if isinstance(request.control, RunControl) else None
    async with _serialize_conversation(
        getattr(request, "user_id", None),
        getattr(request, "chat_id", None),
        control,
    ):
        async for event in _run_locked(request, client=client):
            yield event


async def _run_locked(
    request: Any, *, client: CodexClient | None = None
) -> AsyncIterator[object]:
    custom_api = getattr(request, "custom_api", None)
    if client is None and isinstance(custom_api, CustomApiConfig):
        chat_id = str(getattr(request, "chat_id", "") or "")
        if chat_id:
            drop_thread_id(getattr(request, "user_id", None), chat_id)
        with tempfile.TemporaryDirectory(prefix="vitality-codex-byok-") as directory:
            from pathlib import Path

            home = Path(directory)
            write_custom_codex_config(home, custom_api)
            install_managed_skills(home)
            active = CodexClient(
                codex_home=directory,
                env_override=custom_subprocess_env(os.environ.copy(), home, custom_api.api_key),
                skip_azure_config=True,
            )
            try:
                await active.start()
                async for event in _run_with_active(request, active, custom_api=custom_api):
                    yield event
            finally:
                await active.close()
        return
    active = client or await get_shared_client()
    async for event in _run_with_active(
        request,
        active,
        custom_api=custom_api if isinstance(custom_api, CustomApiConfig) else None,
    ):
        yield event


async def _run_with_active(
    request: Any, active: CodexClient, *, custom_api: CustomApiConfig | None = None
) -> AsyncIterator[object]:
    control = request.control if isinstance(request.control, RunControl) else None
    requested_effort = getattr(request, "effort", None)
    normalized_effort = (
        requested_effort
        if requested_effort in {"low", "medium", "high"}
        else "medium"
    )
    output: asyncio.Queue[object] = asyncio.Queue()
    candidates: dict[str, dict[str, object]] = {}
    presented_paper_ids: list[str] = []
    if custom_api is None:
        thread_id, resumed = await _open_thread(active, request)
    else:
        started = await active.request(
            "thread/start",
            {
                **_thread_params(active.workspace_path, persist=False),
                "ephemeral": True,
                "model": custom_api.model,
                "modelProvider": "custom",
            },
            timeout=30,
        )
        thread_id, resumed = str(started["thread"]["id"]), False
    history = list(request.history or [])
    if not resumed and not history and getattr(request, "has_codex_thread", False):
        # A stale mapping caused request preparation to omit history. Recover it
        # before starting (and committing) the replacement thread.
        history = await asyncio.to_thread(_load_history_for_recovery, request)

    loop = asyncio.get_running_loop()

    def emit(event: object) -> None:
        loop.call_soon_threadsafe(output.put_nowait, event)

    async def handle_tool(params: dict[str, Any]) -> dict[str, object]:
        return await asyncio.to_thread(
            execute_tool,
            user_id=request.user_id,
            project_id=getattr(request, "project_id", None),
            selected_paper_ids=list(request.selected_paper_ids or []),
            selected_paper_groups=dict(
                getattr(request, "selected_paper_groups", None) or {}
            ),
            effort=normalized_effort,
            call_id=str(params.get("callId") or params.get("itemId") or "tool"),
            tool=str(params.get("tool") or ""),
            arguments=params.get("arguments"),
            emit=emit,
            candidates=candidates,
            presented_paper_ids=presented_paper_ids,
        )

    active.listen(thread_id, output.put_nowait)
    active.handle_tool(thread_id, handle_tool)
    completed = False
    try:
        if control is not None:
            control.raise_if_aborted()
        # Preload may hit Supabase/catalog I/O; keep it off the event loop
        # (same pattern as execute_tool / history recovery).
        turn_text = await asyncio.to_thread(
            _turn_text,
            request,
            history=history if not resumed else [],
        )
        turn = await active.request(
            "turn/start",
            {
                "threadId": thread_id,
                "input": [
                    {
                        "type": "text",
                        "text": turn_text,
                    }
                ],
                "approvalPolicy": "never",
                "effort": normalized_effort,
                # thread/start uses kebab-case; turn/start sandboxPolicy uses camelCase.
                # networkAccess stays on so Codex can offer hosted web search.
                # The filesystem remains read-only.
                "sandboxPolicy": {"type": "readOnly", "networkAccess": True},
            },
            timeout=30,
        )
        turn_id = str(turn["turn"]["id"])
        answer_chunks: list[str] = []
        if custom_api is not None:
            usage_model = custom_api.model
            usage_provider: Literal["built-in", "custom"] = "custom"
        else:
            from app.codex.azure_config import resolve_codex_model

            usage_model = (
                config.CODEX_MODEL
                or config.AZURE_OPENAI_DEFAULT_MODEL
                or resolve_codex_model()
                or None
            )
            usage_provider = "built-in"
        async for event in _iter_turn_events(
            active,
            output,
            thread_id=thread_id,
            turn_id=turn_id,
            control=control,
            usage_model=usage_model,
            usage_provider=usage_provider,
        ):
            if isinstance(event, TextDelta) and event.text:
                answer_chunks.append(event.text)
            yield event
        backfill = _papers_result_for_citation_backfill(
            "".join(answer_chunks),
            candidates=candidates,
            presented_paper_ids=presented_paper_ids,
            effort=normalized_effort,
        )
        if backfill is not None:
            yield backfill
        completed = True
        # Publish a fresh mapping only after the turn stream completed normally.
        # Failures, cancellation, or generator close leave no empty mapping.
        if not resumed and custom_api is None:
            chat_id = str(getattr(request, "chat_id", "") or "")
            if chat_id:
                put_thread_id(getattr(request, "user_id", None), chat_id, thread_id)
                logger.info(
                    "Codex thread committed conversation=%s thread=%s",
                    chat_id,
                    thread_id,
                )
    finally:
        if resumed and not completed:
            chat_id = str(getattr(request, "chat_id", "") or "")
            if chat_id:
                drop_thread_id(
                    getattr(request, "user_id", None), chat_id, thread_id
                )
                logger.info(
                    "Codex thread dropped after incomplete turn conversation=%s thread=%s",
                    chat_id,
                    thread_id,
                )
        active.clear_thread(thread_id)


async def _open_thread(client: CodexClient, request: Any) -> tuple[str, bool]:
    """Resume this conversation's thread, or start one and remember it.

    A resumed thread already contains earlier turns, so the caller must not
    replay history. A brand-new thread gets history once.
    """
    chat_id = str(getattr(request, "chat_id", "") or "")
    user_id = getattr(request, "user_id", None)
    if chat_id:
        existing = get_thread_id(user_id, chat_id)
        if existing:
            try:
                await client.request(
                    "thread/resume", {"threadId": existing}, timeout=30
                )
                logger.info(
                    "Codex thread resumed conversation=%s thread=%s",
                    chat_id,
                    existing,
                )
                return existing, True
            except Exception:
                logger.warning(
                    "Codex thread resume failed conversation=%s thread=%s",
                    chat_id,
                    existing,
                    exc_info=True,
                )
                drop_thread_id(user_id, chat_id, existing)
    started = await client.request(
        "thread/start",
        _thread_params(client.workspace_path, persist=bool(chat_id)),
        timeout=30,
    )
    thread_id = str(started["thread"]["id"])
    logger.info("Codex thread started conversation=%s thread=%s", chat_id, thread_id)
    return thread_id, False


def _thread_params(workspace: str, *, persist: bool) -> dict[str, Any]:
    from app.codex.azure_config import azure_codex_ready, resolve_codex_model

    params: dict[str, Any] = {
        "ephemeral": not persist,
        "cwd": workspace,
        "approvalPolicy": "never",
        "sandbox": "read-only",
        "developerInstructions": DEVELOPER_INSTRUCTIONS,
        "dynamicTools": DYNAMIC_TOOLS,
    }
    model = resolve_codex_model()
    if model:
        params["model"] = model
    if azure_codex_ready():
        params["modelProvider"] = "azure"
    return params


def _load_history_for_recovery(request: Any) -> list[dict[str, str]]:
    from app.chat.request_service import normalise_history
    from repositories.supabase.chat_repository import load_completed_history

    return normalise_history(
        load_completed_history(
            conversation_id=str(request.chat_id),
            user_id=str(request.user_id),
            project_id=str(request.project_id),
            exclude_message_id=getattr(request, "user_message_id", None),
            ownership_verified=True,
        )
    )


# Small selections get abstracts in the turn so summarize/compare can answer
# without a tool round-trip. Larger selections stay tool-driven.
_PRELOAD_SELECTED_PAPER_LIMIT = 20


def _turn_text(request: Any, *, history: list[dict[str, str]]) -> str:
    sections: list[str] = []
    selected_ids = list(
        dict.fromkeys(
            str(item).strip()
            for item in (request.selected_paper_ids or [])
            if str(item).strip()
        )
    )
    selected_count = len(selected_ids)
    if selected_count:
        groups = dict(getattr(request, "selected_paper_groups", None) or {})
        group_summary = ", ".join(
            f"{name}={len(ids)}" for name, ids in groups.items()
        )
        selection_line = (
            f"Current paper selection: {selected_count} unique papers"
            f"{f' across named groups ({group_summary})' if group_summary else ''}."
        )
        preloaded = (
            _preload_selected_paper_evidence(request, selected_ids)
            if selected_count <= _PRELOAD_SELECTED_PAPER_LIMIT
            else None
        )
        if preloaded is not None:
            sections.append(
                f"{selection_line} Preloaded selected-paper evidence follows. "
                "If it is enough for the user request, answer directly from it and "
                "do not call inspect_selected_papers or get_selected_paper_evidence. "
                "Call those tools only for a different subset/group, more detail, or "
                "when the preload is insufficient. Use full-text tools only when "
                "abstracts are clearly not enough and full text is available."
            )
            sections.append(preloaded)
        elif selected_count <= _PRELOAD_SELECTED_PAPER_LIMIT:
            sections.append(
                f"{selection_line} "
                "Use get_selected_paper_evidence to retrieve bounded abstracts, "
                "then answer. Skip inspect_selected_papers unless the scope is unclear."
            )
        else:
            sections.append(
                f"{selection_line} "
                "The selection is large: call inspect_selected_papers first if needed, "
                "then get_selected_paper_evidence for a bounded sample."
            )
    if history:
        rendered = [
            f"{item.get('role', 'user')}: {item.get('content', '')}"
            for item in history
            if isinstance(item, dict)
        ]
        if rendered:
            sections.append("Recent conversation:\n" + "\n".join(rendered))
    sections.append(str(request.text or ""))
    return "\n\n".join(sections)


def _preload_selected_paper_evidence(
    request: Any, selected_ids: list[str]
) -> str | None:
    """Return compact JSON evidence for small selections, or None on failure."""
    import json

    from service.selected_paper_tool import (
        EvidenceRequest,
        SelectedPaperToolError,
        get_selected_paper_evidence,
    )

    try:
        evidence = get_selected_paper_evidence(
            user_id=getattr(request, "user_id", None),
            project_id=getattr(request, "project_id", None),
            selected_paper_ids=selected_ids,
            selected_paper_groups=dict(
                getattr(request, "selected_paper_groups", None) or {}
            ),
            request=EvidenceRequest(
                detail_level="abstracts",
                limit=min(len(selected_ids), _PRELOAD_SELECTED_PAPER_LIMIT),
                group="all",
            ),
        )
    except SelectedPaperToolError:
        return None
    except Exception:
        logger.exception("Selected-paper evidence preload failed")
        return None
    return (
        "Preloaded selected-paper evidence (JSON). "
        "Cite factual claims as [[ID:paper_id]] using only these IDs:\n"
        f"{json.dumps(evidence, ensure_ascii=False)}"
    )


def citation_ids_from_text(text: str) -> list[str]:
    """Return unique [[ID:…]] paper IDs in first-seen order."""
    ids: list[str] = []
    seen: set[str] = set()
    for match in _CITATION_RE.finditer(text or ""):
        paper_id = match.group(1).strip()
        if not paper_id or paper_id in seen:
            continue
        seen.add(paper_id)
        ids.append(paper_id)
    return ids


def _papers_result_for_citation_backfill(
    text: str,
    *,
    candidates: dict[str, dict[str, object]],
    presented_paper_ids: list[str],
    effort: str,
) -> PapersResult | None:
    """Append cited candidate IDs the agent forgot to present_papers.

    Keeps agent present order first, then appends missing cited IDs in citation
    order, capped at _PRESENT_PAPERS_TOTAL_CAP. Only IDs from this-turn candidates
    are accepted (same gate as present_papers).
    """
    cited = citation_ids_from_text(text)
    if not cited:
        return None
    cumulative = list(presented_paper_ids)
    added = False
    for paper_id in cited:
        if paper_id in cumulative or paper_id not in candidates:
            continue
        if len(cumulative) >= _PRESENT_PAPERS_TOTAL_CAP:
            break
        cumulative.append(paper_id)
        added = True
    if not added:
        return None
    presented_paper_ids[:] = cumulative
    return PapersResult(
        ids=list(cumulative),
        ranked_ids=list(cumulative),
        policy="agent_curated",
        effort=effort if effort in {"low", "medium", "high"} else "medium",
        count_known=True,
    )


async def _iter_turn_events(
    client: CodexClient,
    output: asyncio.Queue[object],
    *,
    thread_id: str,
    turn_id: str,
    control: RunControl | None,
    usage_model: str | None,
    usage_provider: Literal["built-in", "custom"],
) -> AsyncIterator[object]:
    saw_text = False
    latest_usage: TokenUsage | None = None
    while True:
        if control is not None:
            try:
                control.raise_if_aborted()
            except Exception as aborted:
                try:
                    await client.request(
                        "turn/interrupt",
                        {"threadId": thread_id, "turnId": turn_id},
                        timeout=10,
                    )
                except Exception:
                    pass
                raise aborted
        try:
            item = await asyncio.wait_for(output.get(), timeout=0.25)
        except asyncio.TimeoutError:
            continue
        if isinstance(item, (TextDelta, AgentAction, PapersResult)):
            if isinstance(item, TextDelta):
                saw_text = True
            yield item
            continue
        event = _event_from_notification(item)
        if event is None:
            continue
        if isinstance(event, TokenUsage):
            latest_usage = event
            continue
        if isinstance(event, TextDelta):
            saw_text = True
            yield event
            continue
        if event == "completed":
            if not saw_text:
                yield TextDelta(text="I couldn't produce a response. Please try again.")
            if latest_usage is not None:
                yield replace(latest_usage, model=usage_model, provider=usage_provider)
            return
        if event == "failed":
            logger.warning("Codex turn failed notification: %s", item)
            detail = _failed_turn_error_message(item)
            raise RuntimeError(detail or "Codex could not complete this response.")
        yield event


def _failed_turn_error_message(item: object) -> str:
    """Extract a concise, user-visible error message from a failed turn notification."""
    if not isinstance(item, dict):
        return ""
    params = item.get("params") if isinstance(item.get("params"), dict) else {}
    turn = params.get("turn") if isinstance(params.get("turn"), dict) else {}
    for container in (turn.get("error"), params.get("error"), item.get("error")):
        if isinstance(container, dict):
            msg = container.get("message")
            if isinstance(msg, str) and msg.strip():
                return msg.strip()[:300]
        elif isinstance(container, str) and container.strip():
            return container.strip()[:300]
    return ""


def _web_search_query(item: dict[str, Any]) -> str:
    """Return a short user-visible query, never search result payloads."""
    query = item.get("query")
    if isinstance(query, str) and query.strip():
        return query.strip()[:200]
    action = item.get("action")
    if not isinstance(action, dict):
        return ""
    action_query = action.get("query")
    if isinstance(action_query, str) and action_query.strip():
        return action_query.strip()[:200]
    queries = action.get("queries")
    if not isinstance(queries, list):
        return ""
    parts = [str(value).strip() for value in queries if str(value).strip()]
    return "; ".join(parts)[:200]


def _web_search_action(method: str, item: dict[str, Any]) -> AgentAction | None:
    item_id = item.get("id")
    if not isinstance(item_id, str) or not item_id:
        return None
    status: Literal["started", "completed", "failed"] = (
        "started" if method == "item/started" else "completed"
    )
    if item.get("status") == "failed" or item.get("error"):
        status = "failed"
    query = _web_search_query(item)
    return AgentAction(
        action_id=f"web-search-{item_id}",
        action="web.search",
        status=status,
        data={"query": query} if query else {},
    )


def _event_from_notification(message: object) -> object | None:
    if not isinstance(message, dict):
        return None
    method = message.get("method")
    params = message.get("params") if isinstance(message.get("params"), dict) else {}
    if method == "thread/tokenUsage/updated":
        token_usage = params.get("tokenUsage")
        if not isinstance(token_usage, dict):
            return None
        last = token_usage.get("last")
        if not isinstance(last, dict):
            return None
        names = (
            "inputTokens", "cachedInputTokens", "outputTokens",
            "reasoningOutputTokens", "totalTokens",
        )
        values = [last.get(name) for name in names]
        if any(type(value) is not int or value < 0 for value in values):
            return None
        window = token_usage.get("modelContextWindow")
        if window is not None and (type(window) is not int or window < 0):
            return None
        return TokenUsage(*values, model_context_window=window)
    if method in {"item/started", "item/completed"}:
        item = params.get("item")
        if isinstance(item, dict) and item.get("type") == "reasoning":
            item_id = item.get("id")
            if isinstance(item_id, str) and item_id:
                # Expose lifecycle only, never reasoning text or summaries.
                return AgentAction(
                    action_id=f"thinking-{item_id}",
                    action="thinking",
                    status="started" if method == "item/started" else "completed",
                )
        if isinstance(item, dict) and item.get("type") == "webSearch":
            return _web_search_action(method, item)
        return None
    if method == "item/agentMessage/delta":
        delta = params.get("delta")
        return TextDelta(text=str(delta)) if isinstance(delta, str) and delta else None
    if method != "turn/completed":
        return None
    turn = params.get("turn") if isinstance(params.get("turn"), dict) else {}
    status = turn.get("status")
    if status == "failed":
        return "failed"
    return "completed"
