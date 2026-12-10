"""Native ASGI Chat v2 route with typed SSE transport."""

from __future__ import annotations

import asyncio
import json
import time
from typing import TYPE_CHECKING
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from app.chat.event_bridge import bridge_agent_events
from app.chat.events import RunCompleted, RunFailed, RunStarted
from app.chat.models import ChatDomainError, ChatUnauthorizedError
from app.chat.request_service import build_chat_turn_request, parse_access_token, prepare_chat_turn
from app.codex.custom_provider import validate_custom_api_config, validate_custom_api_credentials
from repositories.supabase.auth import (
    SupabaseAuthenticationError, SupabaseConfigurationError, verify_access_token,
)
from app.chat.sse import SSEEncoder, encode_keepalive_comment

if TYPE_CHECKING:
    from app.profiles import ApplicationBundle


def _error_response(error: ChatDomainError) -> JSONResponse:
    return JSONResponse(
        status_code=error.status_code,
        content={"detail": error.message},
    )


def register_chat_routes(app: FastAPI, bundle: ApplicationBundle) -> None:
    """Register full-only routes before the catch-all Flask mount."""

    @app.post("/chat/list-models")
    async def list_models(request: Request):
        try:
            token = parse_access_token(request.headers.get("Authorization"))
            if not token:
                raise ChatUnauthorizedError("Unauthorized")
            await asyncio.to_thread(verify_access_token, token)
        except (ChatUnauthorizedError, SupabaseAuthenticationError, SupabaseConfigurationError):
            return JSONResponse(status_code=401, content={"detail": "Unauthorized"})
        try:
            raw = await request.json()
            base_url, api_key = validate_custom_api_credentials(raw)
        except (json.JSONDecodeError, ValueError):
            return JSONResponse(status_code=400, content={"detail": "Invalid JSON body"})
        except ChatDomainError as error:
            return _error_response(error)

        import requests

        failure = {"ok": False, "models": []}
        try:
            response = await asyncio.to_thread(
                requests.get,
                f"{base_url}/models",
                headers={"Authorization": f"Bearer {api_key}"},
                allow_redirects=False,
                timeout=10,
            )
        except requests.RequestException:
            return JSONResponse(content={**failure, "error": "Could not connect to the API provider."})

        if response.status_code in (401, 403):
            return JSONResponse(content={**failure, "error": "Invalid API key."})
        if response.status_code == 404:
            return JSONResponse(content={**failure, "error": "The Models endpoint was not found at this base URL."})
        if not 200 <= response.status_code < 300:
            return JSONResponse(content={**failure, "error": "The API provider could not list models."})
        try:
            payload = response.json()
            if not isinstance(payload, dict) or not isinstance(payload.get("data", []), list):
                raise ValueError("Invalid models payload")
            models = sorted({
                item["id"] for item in payload.get("data", [])
                if isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"]
            })
        except ValueError:
            return JSONResponse(content={**failure, "error": "The API provider returned an invalid model list."})
        return JSONResponse(content={"ok": True, "models": models})

    @app.post("/chat/test-connection")
    async def test_connection(request: Request):
        try:
            token = parse_access_token(request.headers.get("Authorization"))
            if not token:
                raise ChatUnauthorizedError("Unauthorized")
            await asyncio.to_thread(verify_access_token, token)
        except (ChatUnauthorizedError, SupabaseAuthenticationError, SupabaseConfigurationError):
            return JSONResponse(status_code=401, content={"detail": "Unauthorized"})
        try:
            raw = await request.json()
            custom_api = validate_custom_api_config(raw)
            if custom_api is None:
                return JSONResponse(status_code=400, content={"detail": "custom_api is required"})
        except (json.JSONDecodeError, ValueError):
            return JSONResponse(status_code=400, content={"detail": "Invalid JSON body"})
        except ChatDomainError as error:
            return _error_response(error)

        import requests

        started = time.monotonic()
        try:
            response = await asyncio.to_thread(
                requests.post,
                f"{custom_api.base_url}/responses",
                headers={"Authorization": f"Bearer {custom_api.api_key}"},
                json={"model": custom_api.model, "input": "ping", "max_output_tokens": 16},
                timeout=15,
                allow_redirects=False,
            )
        except requests.RequestException:
            return JSONResponse(content={"ok": False, "error": "Could not connect to the API provider."})
        if 200 <= response.status_code < 300:
            return JSONResponse(content={
                "ok": True,
                "model": custom_api.model,
                "latencyMs": round((time.monotonic() - started) * 1000),
            })
        if response.status_code in (401, 403):
            message = "The API key was rejected by the provider."
        elif response.status_code == 404:
            message = "The Responses endpoint was not found at this base URL."
        elif response.status_code == 400:
            message = "The provider rejected the model or request."
        elif 300 <= response.status_code < 400:
            message = "The provider redirected the request. Check the base URL."
        else:
            message = "The API provider could not complete the request."
        upstream_detail = ""
        try:
            error_payload = response.json()
            if isinstance(error_payload, dict):
                err = error_payload.get("error")
                raw_detail = err.get("message") if isinstance(err, dict) else error_payload.get("detail")
                if isinstance(raw_detail, str) and raw_detail.strip():
                    upstream_detail = raw_detail.strip().replace(custom_api.api_key, "[redacted]")[:200]
        except Exception:
            pass
        if upstream_detail:
            message = f"{message} ({upstream_detail})"
        return JSONResponse(content={"ok": False, "error": message})

    @app.post("/chat/v2")
    async def chat_v2(request: Request):
        runtime = bundle.agent_runtime
        if runtime is None:
            return JSONResponse(
                status_code=503,
                content={"detail": "Chat execution is unavailable"},
            )

        # Admission before any SSE frame (including run.started).
        reservation = runtime.try_reserve()
        if reservation is None:
            return JSONResponse(
                status_code=503,
                content={"detail": "Chat is at capacity. Please try again shortly."},
            )

        try:
            try:
                raw = await request.json()
            except json.JSONDecodeError:
                reservation.release()
                return JSONResponse(
                    status_code=400, content={"detail": "Invalid JSON body"}
                )
            if not isinstance(raw, dict):
                reservation.release()
                return JSONResponse(
                    status_code=400, content={"detail": "JSON body must be an object"}
                )

            client_request_id = raw.get("client_request_id")
            if not isinstance(client_request_id, str) or not client_request_id.strip():
                reservation.release()
                return JSONResponse(
                    status_code=400,
                    content={"detail": "client_request_id is required"},
                )

            # Allocate all mutation IDs once, before any persistence retry.
            user_message_id = raw.get("user_message_id") or str(uuid4())
            agent_run_id = str(uuid4())
            assistant_message_id = str(uuid4())
            payload = {
                **raw,
                "client_request_id": client_request_id.strip(),
                "user_message_id": user_message_id,
                "agent_run_id": agent_run_id,
                "assistant_message_id": assistant_message_id,
            }
            try:
                turn_request = build_chat_turn_request(
                    payload,
                    pipeline="v2",
                    max_text_length=10_000,
                    authorization_header=request.headers.get("Authorization"),
                    trace_id=agent_run_id,
                )
                # One Supabase RPC authenticates and prepares persistence off-loop.
                prepared = await asyncio.to_thread(prepare_chat_turn, turn_request)
            except ChatDomainError as error:
                reservation.release()
                return _error_response(error)
        except Exception:
            reservation.release()
            raise

        from app.chat.runtime import resolve_chat_runner

        run_agent = resolve_chat_runner()

        async def event_stream():
            encoder = SSEEncoder()
            terminal_sent = False
            keepalive = runtime.sse_keepalive_seconds
            events = bridge_agent_events(
                prepared,
                run_agent=run_agent,
                runtime=runtime,
                reservation=reservation,
                logger=bundle.logger,
                is_disconnected=request.is_disconnected,
            )
            # Start/queue the job before exposing run.started so an immediate
            # disconnect always has a Future whose persistence owner is known.
            event_task = asyncio.create_task(events.__anext__())
            try:
                yield encoder.encode(
                    RunStarted(
                        client_request_id=client_request_id.strip(),
                        agent_run_id=agent_run_id,
                        conversation_id=turn_request.chat_id,
                        assistant_message_id=assistant_message_id,
                        effort=turn_request.effort,
                    )
                )

                while True:
                    if await request.is_disconnected():
                        return

                    done, _pending = await asyncio.wait(
                        {event_task},
                        timeout=keepalive,
                    )
                    if not done:
                        # Keep the same __anext__ task; do not wait_for-cancel it.
                        yield encode_keepalive_comment()
                        continue

                    try:
                        event = event_task.result()
                    except StopAsyncIteration:
                        event = None

                    if event is None:
                        break

                    yield encoder.encode(event)
                    if isinstance(event, (RunCompleted, RunFailed)):
                        terminal_sent = True
                        break

                    event_task = asyncio.create_task(events.__anext__())

                if not terminal_sent and not await request.is_disconnected():
                    yield encoder.encode(
                        RunFailed(
                            message="The Agent stream ended unexpectedly.",
                            duration_ms=0,
                            error_code="stream_ended",
                        )
                    )
            finally:
                if not event_task.done():
                    event_task.cancel()
                await asyncio.gather(event_task, return_exceptions=True)
                await events.aclose()
                reservation.ensure_closed()

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "X-Agent-Run-Id": agent_run_id,
            },
        )
