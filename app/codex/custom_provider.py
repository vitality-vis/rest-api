"""Validation and process configuration for user-supplied Responses providers."""

from __future__ import annotations

import ipaddress
import json
import os
import socket
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from app.chat.models import ChatValidationError


@dataclass(frozen=True)
class CustomApiConfig:
    base_url: str
    api_key: str = field(repr=False)
    model: str


def _public_ip(value: str) -> bool:
    try:
        address = ipaddress.ip_address(value)
    except ValueError:
        return False
    return not any(
        (address.is_private, address.is_loopback, address.is_link_local,
         address.is_multicast, address.is_reserved, address.is_unspecified)
    )


def validate_custom_api_credentials(raw: Any) -> tuple[str, str]:
    if not isinstance(raw, dict):
        raise ChatValidationError("custom_api must be an object")
    api_key = raw.get("api_key")
    if not isinstance(api_key, str) or not api_key.strip() or len(api_key) > 512:
        raise ChatValidationError("custom_api.api_key must be a non-empty string of at most 512 characters")
    base_url = raw.get("base_url", "https://api.openai.com/v1")
    if not isinstance(base_url, str) or not base_url.strip():
        raise ChatValidationError("custom_api.base_url must be a valid URL")
    base_url = base_url.strip().rstrip("/")
    try:
        parsed = urlsplit(base_url)
        hostname = parsed.hostname
        port = parsed.port
    except ValueError as error:
        raise ChatValidationError("custom_api.base_url must be a valid URL") from error
    allowed_schemes = {"https"}
    if os.environ.get("ALLOW_INSECURE_CUSTOM_API_URL") == "1":
        allowed_schemes.add("http")
    if parsed.scheme not in allowed_schemes:
        raise ChatValidationError("custom_api.base_url must use HTTPS")
    if (not hostname or parsed.username is not None or parsed.password is not None
            or parsed.query or parsed.fragment or port == 0 or "\\" in base_url
            or any(c.isspace() for c in base_url)):
        raise ChatValidationError("custom_api.base_url must be a valid URL without credentials, query, or fragment")
    hostname = hostname.rstrip(".").lower()
    allow_private = os.environ.get("ALLOW_PRIVATE_CUSTOM_API_URL") == "1"
    if not allow_private:
        if hostname == "localhost" or hostname.endswith((".localhost", ".local")):
            raise ChatValidationError("custom_api.base_url must use a public host")
        try:
            literal = ipaddress.ip_address(hostname)
        except ValueError:
            literal = None
        if literal is not None and not _public_ip(hostname):
            raise ChatValidationError("custom_api.base_url must use a public IP address")
        try:
            addresses = socket.getaddrinfo(hostname, port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
        except (OSError, ValueError) as error:
            raise ChatValidationError("custom_api.base_url host could not be resolved") from error
        if not addresses or any(not _public_ip(item[4][0]) for item in addresses):
            raise ChatValidationError("custom_api.base_url must resolve only to public IP addresses")
    return base_url, api_key


def validate_custom_api_config(raw: Any) -> CustomApiConfig | None:
    if raw is None:
        return None
    base_url, api_key = validate_custom_api_credentials(raw)
    model = raw.get("model")
    if not isinstance(model, str) or not model.strip() or len(model) > 200:
        raise ChatValidationError("custom_api.model must be a non-empty string of at most 200 characters")
    return CustomApiConfig(base_url=base_url, api_key=api_key, model=model.strip())


def write_custom_codex_config(home: Path, custom_api: CustomApiConfig) -> Path:
    home.mkdir(parents=True, exist_ok=True)
    path = home / "config.toml"
    path.write_text(
        f"model = {json.dumps(custom_api.model)}\n"
        'model_provider = "custom"\n'
        'web_search = "cached"\n\n'
        '[model_providers.custom]\n'
        'name = "Custom"\n'
        f"base_url = {json.dumps(custom_api.base_url)}\n"
        'env_key = "CUSTOM_OPENAI_API_KEY"\n'
        'wire_api = "responses"\n',
        encoding="utf-8",
    )
    return path


def custom_subprocess_env(base: dict[str, str], home: Path, api_key: str) -> dict[str, str]:
    env = dict(base)
    for name in ("AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT", "OPENAI_API_KEY"):
        env.pop(name, None)
    env["CODEX_HOME"] = str(home)
    env["CUSTOM_OPENAI_API_KEY"] = api_key
    return env
