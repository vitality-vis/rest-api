from __future__ import annotations

import socket
import tomllib
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from starlette.testclient import TestClient

from app.asgi.chat_routes import register_chat_routes
from app.chat.models import ChatValidationError
from app.codex.custom_provider import (
    custom_subprocess_env,
    validate_custom_api_config,
    write_custom_codex_config,
)


@pytest.fixture(autouse=True)
def public_dns(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", lambda *_args, **_kwargs: [
        (socket.AF_INET, socket.SOCK_STREAM, 0, "", ("8.8.8.8", 443))
    ])


@pytest.mark.parametrize("url", [
    "https://localhost/v1", "https://foo.localhost/v1", "https://api.local/v1",
    "https://127.0.0.1/v1", "https://10.1.2.3/v1",
    "https://169.254.169.254/latest", "http://api.example.com/v1",
    "https://user:password@api.example.com/v1",
])
def test_rejects_unsafe_urls(url, monkeypatch):
    monkeypatch.delenv("ALLOW_INSECURE_CUSTOM_API_URL", raising=False)
    with pytest.raises(ChatValidationError):
        validate_custom_api_config({"base_url": url, "api_key": "secret", "model": "model"})


def test_rejects_private_dns_result(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", lambda *_args, **_kwargs: [
        (socket.AF_INET, socket.SOCK_STREAM, 0, "", ("192.168.1.5", 443))
    ])
    with pytest.raises(ChatValidationError, match="public IP"):
        validate_custom_api_config({"base_url": "https://api.example.com/v1", "api_key": "secret", "model": "model"})


def test_public_url_config_and_env(tmp_path):
    value = validate_custom_api_config({"base_url": "https://api.example.com/v1/", "api_key": "secret", "model": "m"})
    assert value.base_url == "https://api.example.com/v1"
    assert "secret" not in repr(value)
    path = write_custom_codex_config(tmp_path, value)
    data = tomllib.loads(path.read_text())
    assert data["model"] == "m"
    assert data["model_provider"] == "custom"
    assert data["model_providers"]["custom"]["wire_api"] == "responses"
    assert "secret" not in path.read_text()
    env = custom_subprocess_env({"OPENAI_API_KEY": "server", "AZURE_OPENAI_API_KEY": "azure", "AZURE_OPENAI_ENDPOINT": "url"}, tmp_path, value.api_key)
    assert env["CUSTOM_OPENAI_API_KEY"] == "secret"
    assert env["CODEX_HOME"] == str(tmp_path)
    assert "OPENAI_API_KEY" not in env
    assert "AZURE_OPENAI_API_KEY" not in env
    assert "AZURE_OPENAI_ENDPOINT" not in env


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr("app.asgi.chat_routes.verify_access_token", lambda _token: "user")
    app = FastAPI()
    register_chat_routes(app, SimpleNamespace(agent_runtime=None))
    return TestClient(app)


def test_connection_requires_auth(client):
    assert client.post("/chat/test-connection", json={}).status_code == 401


def test_connection_blocks_ssrf(client):
    response = client.post("/chat/test-connection", headers={"Authorization": "Bearer token"}, json={
        "base_url": "https://169.254.169.254", "api_key": "secret", "model": "m"
    })
    assert response.status_code == 400


@pytest.mark.parametrize(("status", "ok", "fragment"), [
    (200, True, None), (401, False, "API key"), (404, False, "Responses endpoint"),
])
def test_connection_provider_results(client, monkeypatch, status, ok, fragment):
    seen = {}

    def fake_post(url, **kwargs):
        seen.update(url=url, **kwargs)
        return SimpleNamespace(status_code=status)

    monkeypatch.setattr("requests.post", fake_post)
    response = client.post("/chat/test-connection", headers={"Authorization": "Bearer token"}, json={
        "base_url": "https://api.example.com/v1", "api_key": "secret", "model": "m"
    })
    assert response.status_code == 200
    assert response.json()["ok"] is ok
    assert seen["url"] == "https://api.example.com/v1/responses"
    assert seen["allow_redirects"] is False
    if fragment:
        assert fragment in response.json()["error"]
    else:
        assert response.json()["model"] == "m"


def test_list_models_requires_auth(client):
    assert client.post("/chat/list-models", json={}).status_code == 401


def test_list_models_blocks_ssrf(client):
    response = client.post("/chat/list-models", headers={"Authorization": "Bearer token"}, json={
        "base_url": "https://169.254.169.254", "api_key": "secret"
    })
    assert response.status_code == 400


def test_list_models_returns_sorted_unique_ids(client, monkeypatch):
    seen = {}

    def fake_get(url, **kwargs):
        seen.update(url=url, **kwargs)
        return SimpleNamespace(status_code=200, json=lambda: {"data": [
            {"id": "z"}, {"id": "a"}, {"id": "z"}, {"id": ""}, {"id": 3}, {},
        ]})

    monkeypatch.setattr("requests.get", fake_get)
    response = client.post("/chat/list-models", headers={"Authorization": "Bearer token"}, json={
        "base_url": "https://api.example.com/v1/", "api_key": "secret"
    })
    assert response.status_code == 200
    assert response.json() == {"ok": True, "models": ["a", "z"]}
    assert seen == {
        "url": "https://api.example.com/v1/models",
        "headers": {"Authorization": "Bearer secret"},
        "allow_redirects": False,
        "timeout": 10,
    }


@pytest.mark.parametrize(("status", "message"), [
    (401, "Invalid API key."),
    (404, "The Models endpoint was not found at this base URL."),
])
def test_list_models_provider_errors(client, monkeypatch, status, message):
    monkeypatch.setattr("requests.get", lambda *_args, **_kwargs: SimpleNamespace(status_code=status))
    response = client.post("/chat/list-models", headers={"Authorization": "Bearer token"}, json={
        "base_url": "https://api.example.com/v1", "api_key": "secret"
    })
    assert response.status_code == 200
    assert response.json() == {"ok": False, "models": [], "error": message}
