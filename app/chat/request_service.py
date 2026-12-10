"""Validate Chat turn payloads; auth, history, and user-message persistence."""

from __future__ import annotations

import json
import logging
from dataclasses import replace
from typing import Any
from uuid import UUID

import config

from app.chat.models import (
    ChatConflictError,
    ChatForbiddenError,
    ChatPipeline,
    ChatTurnRequest,
    ChatUnauthorizedError,
    ChatUnavailableError,
    ChatValidationError,
    PreparedChatTurn,
)
from repositories.supabase.auth import (
    SupabaseAuthenticationError, SupabaseConfigurationError, verify_access_token,
)
from repositories.supabase.projects_repository import (
    ProjectNotFoundError,
    ProjectsPersistenceError,
    get_project,
)
from repositories.supabase.chat_repository import (
    ChatAuthenticationError,
    ChatMessageConflictError,
    ChatPersistenceError,
    ConversationOwnershipError,
    prepare_chat_turn as prepare_persisted_chat_turn,
)
from app.codex.threads import get_thread_id
from app.codex.custom_provider import validate_custom_api_config

# TODO: Replace these fixed client-history limits with recent turns plus a
# compact summary and on-demand retrieval of relevant older history.
MAX_HISTORY_MESSAGES = 12
MAX_HISTORY_MESSAGE_CHARS = 8_000
MAX_HISTORY_TOTAL_CHARS = 24_000
MAX_MESSAGE_CONTEXT_CHARS = 6_000
MAX_SELECTED_PAPER_IDS = 10_000

# Keep in sync with agents.agent_v1_legacy.rag_core markers. Defined locally so
# the Chat application layer does not import the Agent/search stack.
PAPERS_PAYLOAD_START = "[[VITALITY_PAPERS_JSON]]"
PAPERS_PAYLOAD_END = "[[/VITALITY_PAPERS_JSON]]"
CONTEXT_START = "<CONTEXT>"
CONTEXT_END = "</CONTEXT>"

logger = logging.getLogger(__name__)


def strip_machine_markers(content: str) -> str:
    """Remove frontend-only markers before feeding history to the agent."""
    cleaned = content
    while True:
        start = cleaned.find(PAPERS_PAYLOAD_START)
        if start < 0:
            break
        end = cleaned.find(PAPERS_PAYLOAD_END, start)
        if end < 0:
            cleaned = cleaned[:start]
            break
        cleaned = cleaned[:start] + cleaned[end + len(PAPERS_PAYLOAD_END) :]
    return cleaned.replace("[SIGNAL:SHOW_LOAD_MORE]", "").strip()


def normalise_context(value: object) -> dict[str, object]:
    """Return bounded JSON-object context attached to one chat message."""
    if not isinstance(value, dict):
        return {}
    try:
        encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        if len(encoded) > MAX_MESSAGE_CONTEXT_CHARS:
            # Keep a useful, valid paper reference rather than persisting a
            # partial JSON payload when many/full abstracts were selected.
            papers = value.get("selectedPapers")
            if not isinstance(papers, list):
                return {}
            compact_papers: list[dict[str, object]] = []
            paper_selection = value.get("paperSelection")
            compact_selection = (
                paper_selection if isinstance(paper_selection, dict) else None
            )
            if compact_selection is not None and len(
                json.dumps(
                    {
                        "selectedPapers": [],
                        "paperSelection": compact_selection,
                    },
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            ) > MAX_MESSAGE_CONTEXT_CHARS:
                compact_selection = None
            for paper in papers:
                if not isinstance(paper, dict):
                    continue
                paper_id = paper.get("id")
                title = paper.get("title")
                if not isinstance(paper_id, str) or not isinstance(title, str):
                    continue
                compact: dict[str, object] = {"id": paper_id, "title": title}
                if isinstance(paper.get("abstract"), str):
                    compact["abstract"] = paper["abstract"][:1_000]
                candidate: dict[str, object] = {
                    "selectedPapers": [*compact_papers, compact]
                }
                if compact_selection is not None:
                    candidate["paperSelection"] = compact_selection
                if (
                    len(
                        json.dumps(
                            candidate, ensure_ascii=False, separators=(",", ":")
                        )
                    )
                    > MAX_MESSAGE_CONTEXT_CHARS
                ):
                    break
                compact_papers.append(compact)
            value = {"selectedPapers": compact_papers}
            if compact_selection is not None:
                value["paperSelection"] = compact_selection
            encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        decoded = json.loads(encoded)
    except (TypeError, ValueError):
        return {}
    return decoded if isinstance(decoded, dict) else {}


def context_marker(context: dict[str, object]) -> str:
    if not context:
        return ""
    return (
        f"\n{CONTEXT_START}\n"
        f"{json.dumps(context, ensure_ascii=False, separators=(',', ':'))}\n"
        f"{CONTEXT_END}"
    )


def normalise_history(value: object) -> list[dict[str, str]]:
    """Return bounded, user/assistant text turns from an untrusted request body."""
    if not isinstance(value, list):
        return []

    turns: list[dict[str, str]] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        content = item.get("content")
        if role not in {"user", "assistant"} or not isinstance(content, str):
            continue
        content = strip_machine_markers(content)
        if content:
            # Assistant attachments belong to rendering, not future prompts.
            context = normalise_context(item.get("context")) if role == "user" else {}
            turns.append(
                {
                    "role": role,
                    "content": f"{content}{context_marker(context)}"[
                        :MAX_HISTORY_MESSAGE_CHARS
                    ],
                }
            )

    bounded: list[dict[str, str]] = []
    remaining = MAX_HISTORY_TOTAL_CHARS
    for turn in reversed(turns[-MAX_HISTORY_MESSAGES:]):
        if remaining <= 0:
            break
        content = turn["content"][:remaining]
        bounded.append({"role": turn["role"], "content": content})
        remaining -= len(content)
    return list(reversed(bounded))


def parse_access_token(authorization_header: str | None) -> str | None:
    """Return a bearer token, None for guest, or raise on malformed headers."""
    if not authorization_header:
        return None
    scheme, _, access_token = authorization_header.partition(" ")
    if scheme.lower() != "bearer" or not access_token.strip():
        raise ChatUnauthorizedError("Unauthorized")
    return access_token.strip()


def build_chat_turn_request(
    data: dict[str, Any],
    *,
    pipeline: ChatPipeline = "v2",
    max_text_length: int | None = None,
    authorization_header: str | None = None,
    trace_id: str | None = None,
) -> ChatTurnRequest:
    """Parse and validate an untrusted Chat turn body into a domain request."""
    text = data.get("text", "")
    text = text.strip() if isinstance(text, str) else ""
    chat_id = str(data.get("chat_id", "default"))
    raw_project_id = data.get("project_id")
    if raw_project_id is None:
        raise ChatValidationError("project_id is required")
    try:
        project_id = str(UUID(str(raw_project_id)))
    except (TypeError, ValueError, AttributeError) as error:
        raise ChatValidationError("project_id must be a UUID") from error
    raw_title = data.get("title", "New chat")
    title = (
        raw_title.strip()[:200]
        if isinstance(raw_title, str) and raw_title.strip()
        else "New chat"
    )
    user_message_id = data.get("user_message_id")
    assistant_message_id = data.get("assistant_message_id")
    client_request_id = data.get("client_request_id")
    agent_run_id = data.get("agent_run_id")
    message_created_at = data.get("message_created_at")
    effort = data.get("effort", "medium")
    effort = effort if effort in {"low", "medium", "high"} else "medium"
    raw_model = data.get("model")
    custom_api = validate_custom_api_config(data.get("custom_api"))
    if raw_model is None or raw_model == "":
        model = None
    elif isinstance(raw_model, str) and raw_model.strip():
        model = raw_model.strip()
    else:
        raise ChatValidationError("model must be a non-empty string")
    if model is not None and custom_api is None:
        import config as app_config

        try:
            model = app_config.resolve_chat_model(model)
        except ValueError as error:
            raise ChatValidationError(str(error)) from error

    user_message_id = str(user_message_id) if user_message_id is not None else None
    assistant_message_id = (
        str(assistant_message_id) if assistant_message_id is not None else None
    )
    if client_request_id is None:
        client_request_id = None
    elif not isinstance(client_request_id, str) or not client_request_id.strip():
        raise ChatValidationError("client_request_id must be a UUID")
    else:
        try:
            client_request_id = str(UUID(client_request_id.strip()))
        except ValueError as error:
            raise ChatValidationError("client_request_id must be a UUID") from error
    agent_run_id = str(agent_run_id) if agent_run_id is not None else None
    message_created_at = (
        str(message_created_at) if message_created_at is not None else None
    )
    message_context = normalise_context(data.get("context"))
    message_context.pop("custom_api", None)
    guest_history = normalise_history(data.get("history"))

    if not text:
        raise ChatValidationError("Please Input Your Text")
    if max_text_length is not None and len(text) > max_text_length:
        raise ChatValidationError(
            f"Your message is too long. Please keep it within {max_text_length:,} characters."
        )

    requested_mode: Any = "auto"
    paper_ids: list[str] = []
    paper_groups: dict[str, list[str]] = {}
    advanced = None
    if pipeline == "v2":
        from agents.agent_v2.models import AdvancedSearchConfig

        try:
            advanced = AdvancedSearchConfig.model_validate(data.get("advanced") or {})
        except Exception as error:
            raise ChatValidationError(
                f"advanced configuration is invalid: {error}"
            ) from error
        requested_mode = data.get("mode", "auto")
        if requested_mode not in {"auto", "chat", "search", "synthesis"}:
            raise ChatValidationError(
                "mode must be one of: auto, chat, search, synthesis"
            )
        paper_ids_value = data.get("paper_ids")
        if paper_ids_value is not None and (
            not isinstance(paper_ids_value, list)
            or not all(isinstance(item, str) and item for item in paper_ids_value)
        ):
            raise ChatValidationError("paper_ids must be an array of strings")
        paper_ids = list(dict.fromkeys(paper_ids_value or []))
        paper_groups_value = data.get("paper_groups", {})
        if not isinstance(paper_groups_value, dict):
            raise ChatValidationError("paper_groups must be an object of string arrays")
        for raw_name, raw_ids in paper_groups_value.items():
            if (
                not isinstance(raw_name, str)
                or not raw_name.strip()
                or not isinstance(raw_ids, list)
                or not all(isinstance(item, str) and item for item in raw_ids)
            ):
                raise ChatValidationError("paper_groups must be an object of string arrays")
            name = raw_name.strip()
            paper_groups[name] = list(dict.fromkeys(raw_ids))
        grouped_ids = {item for ids in paper_groups.values() for item in ids}
        if paper_ids_value is None:
            paper_ids = list(dict.fromkeys(
                item for ids in paper_groups.values() for item in ids
            ))
        elif not grouped_ids.issubset(set(paper_ids)):
            raise ChatValidationError("paper_groups must be subsets of paper_ids")
        if len(set(paper_ids)) > MAX_SELECTED_PAPER_IDS:
            raise ChatValidationError(
                f"A maximum of {MAX_SELECTED_PAPER_IDS:,} selected papers is supported"
            )

    return ChatTurnRequest(
        text=text,
        chat_id=chat_id,
        project_id=project_id,
        title=title,
        user_message_id=user_message_id,
        assistant_message_id=assistant_message_id,
        message_created_at=message_created_at,
        effort=effort,
        model=model,
        custom_api=custom_api,
        message_context=message_context,
        guest_history=guest_history,
        authorization_header=authorization_header,
        pipeline=pipeline,
        max_text_length=max_text_length,
        trace_id=trace_id,
        client_request_id=client_request_id,
        agent_run_id=agent_run_id,
        requested_mode=requested_mode,
        paper_ids=paper_ids,
        paper_groups=paper_groups,
        advanced=advanced,
    )


def prepare_chat_turn(request: ChatTurnRequest) -> PreparedChatTurn:
    """Authenticate and atomically prepare persistence for one Chat turn."""
    try:
        access_token = parse_access_token(request.authorization_header)
    except ChatUnauthorizedError:
        raise

    if not access_token:
        raise ChatUnauthorizedError("Unauthorized")

    if access_token:
        try:
            # The RPC validates the bearer token via Supabase, then creates or
            # verifies the conversation and saves the message transactionally.
            # History is skipped when Codex is expected to resume its thread.
            candidate_user_id = _jwt_subject_hint(access_token)
            user_id_for_project = verify_access_token(access_token)
            try:
                project = get_project(
                    user_id=user_id_for_project, project_id=request.project_id
                )
            except ProjectNotFoundError as error:
                raise ChatForbiddenError("Forbidden") from error
            project_id = str(project["id"])
            has_codex_thread = bool(
                config.CHAT_RUNTIME == "codex"
                and request.custom_api is None
                and candidate_user_id
                and get_thread_id(candidate_user_id, request.chat_id)
            )
            user_id, returned_project_id, raw_history, duplicate = prepare_persisted_chat_turn(
                conversation_id=request.chat_id,
                project_id=project_id,
                access_token=access_token,
                title=request.title,
                text=request.text,
                message_id=request.user_message_id,
                created_at=request.message_created_at,
                context=request.message_context,
                include_history=not has_codex_thread,
                client_request_id=request.client_request_id,
            )
            if returned_project_id != project_id:
                raise ChatPersistenceError("Chat turn project scope changed")
            if duplicate:
                raise ChatConflictError(
                    "This chat request has already been submitted"
                )
            # An unverified JWT subject is used only as a performance hint; the
            # RPC's verified identity is authoritative.
            if config.CHAT_RUNTIME == "codex" and request.custom_api is None and candidate_user_id != user_id:
                has_codex_thread = bool(get_thread_id(user_id, request.chat_id))
            history = normalise_history(raw_history)
        except ChatConflictError:
            raise
        except ChatMessageConflictError as error:
            raise ChatConflictError(str(error)) from error
        except (ChatAuthenticationError, SupabaseAuthenticationError) as error:
            raise ChatUnauthorizedError("Unauthorized") from error
        except ProjectsPersistenceError as error:
            logger.error("Could not resolve chat project: %s", error)
            raise ChatUnavailableError("Authenticated chat is unavailable") from error
        except SupabaseConfigurationError as error:
            logger.error("Supabase is not configured for authenticated chat")
            raise ChatUnavailableError("Authenticated chat is unavailable") from error
        except ConversationOwnershipError as error:
            raise ChatForbiddenError("Forbidden") from error
        except ChatPersistenceError as error:
            logger.error("Could not initialise authenticated chat: %s", error)
            raise ChatUnavailableError("Authenticated chat is unavailable") from error
    return PreparedChatTurn(
        request=replace(request, project_id=project_id),
        user_id=user_id,
        history=history,
        has_codex_thread=has_codex_thread,
    )


def _jwt_subject_hint(access_token: str) -> str | None:
    """Read an unverified JWT subject only to decide whether history is needed."""
    try:
        import jwt

        payload = jwt.decode(
            access_token,
            options={"verify_signature": False, "verify_exp": False},
            algorithms=["HS256", "ES256"],
        )
        return str(payload["sub"]) if payload.get("sub") else None
    except Exception:
        return None
