"""Framework-independent Chat turn orchestration."""

from __future__ import annotations

import logging

import config
from collections.abc import AsyncIterator
from time import monotonic

from app.chat.events import (
    AgentAction,
    ChatEvent,
    PapersResult,
    RunCompleted,
    RunFailed,
    TextDelta,
    TokenUsage,
)
from app.chat.models import PreparedChatTurn
from app.chat.persistence import save_assistant_result
from app.chat.run_control import RunAborted, RunControl
from app.chat.runner_adapter import ChatRunner, adapt_runner_output

FALLBACK_TEXT = "I'm sorry, something went wrong on our side. Please try again."


async def iter_chat_turn_events(
    prepared: PreparedChatTurn,
    *,
    run_agent: ChatRunner,
    logger: logging.Logger | None = None,
    control: RunControl | None = None,
) -> AsyncIterator[ChatEvent]:
    """Run one prepared Chat turn and yield internal typed events.

    Callable without Flask ``request`` / ``current_app``. Text and activity
    stream immediately, but terminal success is emitted only after assistant
    persistence succeeds. Client disconnect still best-effort saves a failed
    message.
    """
    active_logger = logger or logging.getLogger(__name__)
    started_at = monotonic()
    assistant_chunks: list[str] = []
    stream_completed = False
    stream_error: str | None = None
    papers_result: PapersResult | None = None
    token_usage: TokenUsage | None = None
    degraded = False
    aborted: RunAborted | None = None

    try:
        try:
            async for event in adapt_runner_output(
                run_agent, prepared, control=control
            ):
                if control is not None:
                    control.raise_if_aborted()
                if isinstance(event, TextDelta):
                    assistant_chunks.append(event.text)
                elif isinstance(event, PapersResult):
                    papers_result = event
                elif isinstance(event, TokenUsage):
                    token_usage = event
                    continue
                elif isinstance(event, AgentAction) and event.status == "failed":
                    degraded = True
                yield event
            stream_completed = True
        except RunAborted as error:
            aborted = error
            stream_error = error.error_code
            active_logger.info(
                "Chat run aborted kind=%s conversation=%s",
                error.error_code,
                prepared.request.chat_id,
            )
        except Exception as error:  # pylint: disable=broad-except
            # Status 200 and earlier chunks are already conceptually "sent", so
            # no failure may escape: every error degrades into fallback text.
            # GeneratorExit is not caught here; finally still persists.
            active_logger.warning("Chat stream error: %s", error, exc_info=True)
            stream_error = str(error)[:500]
            assistant_chunks.append(FALLBACK_TEXT)
            yield TextDelta(text=FALLBACK_TEXT)

        duration_ms = round((monotonic() - started_at) * 1000)
        context: dict[str, object] = {}
        if papers_result is not None:
            context["papersResult"] = {
                "ids": papers_result.ids,
                "rankedIds": papers_result.ranked_ids,
                "policy": papers_result.policy,
                "effort": papers_result.effort,
                "countKnown": papers_result.count_known,
            }
        if token_usage is not None:
            context["tokenUsage"] = token_usage.to_dict()
        if prepared.user_id:
            persisted = save_assistant_result(
                conversation_id=prepared.request.chat_id,
                text="".join(assistant_chunks),
                status="completed" if stream_completed else "failed",
                duration_ms=duration_ms,
                error_message=stream_error,
                message_id=prepared.request.assistant_message_id,
                context=context or None,
                log=active_logger,
            )
            if not persisted:
                if config.CHAT_RUNTIME == "codex":
                    # Keep DB history authoritative: the completed Codex turn is
                    # unusable when its assistant message could not be saved.
                    from app.codex.threads import drop_thread_id

                    drop_thread_id(prepared.user_id, prepared.request.chat_id)
                yield RunFailed(
                    message="The response could not be saved. Please retry.",
                    duration_ms=duration_ms,
                    error_code="persistence_failed",
                    retryable=True,
                )
                return

        if aborted is not None:
            yield RunFailed(
                message=aborted.public_message,
                duration_ms=duration_ms,
                error_code=aborted.error_code,
                retryable=aborted.retryable,
            )
        elif stream_completed:
            yield RunCompleted(duration_ms=duration_ms, degraded=degraded, usage=token_usage)
        else:
            yield RunFailed(
                message=FALLBACK_TEXT,
                duration_ms=duration_ms,
            )
    finally:
        if (
            prepared.user_id
            and not stream_completed
            and aborted is None
            and stream_error is None
        ):
            # Generator close/client disconnect bypasses the normal terminal path.
            save_assistant_result(
                conversation_id=prepared.request.chat_id,
                text="".join(assistant_chunks),
                status="failed",
                duration_ms=round((monotonic() - started_at) * 1000),
                error_message=None,
                message_id=prepared.request.assistant_message_id,
                log=active_logger,
            )
