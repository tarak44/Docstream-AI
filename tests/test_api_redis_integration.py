"""Redis-backed integration tests for API rate limiting."""

from __future__ import annotations

import importlib
import os
import sys
import uuid

import pytest
from fastapi.testclient import TestClient

redis_module = pytest.importorskip("redis")
Redis = redis_module.Redis
RedisError = redis_module.exceptions.RedisError


pytestmark = pytest.mark.integration


def _redis_test_url() -> str:
    return os.getenv("REDIS_TEST_URL", "redis://localhost:6379/15")


def _ensure_redis(url: str) -> Redis:
    client = Redis.from_url(url, decode_responses=True)
    try:
        client.ping()
    except RedisError as exc:
        pytest.skip(f"Redis integration backend unavailable at {url}: {exc}")
    return client


def _reset_api_module() -> None:
    sys.modules.pop("app.api", None)


def _load_test_client(monkeypatch, *, api_key: str, redis_url: str, max_requests: int = 2) -> tuple[TestClient, object]:
    monkeypatch.setenv("DOCSTREAM_API_KEY", api_key)
    monkeypatch.setenv("DOCSTREAM_RATE_LIMIT_REQUESTS", str(max_requests))
    monkeypatch.setenv("DOCSTREAM_RATE_LIMIT_WINDOW_SECONDS", "60")
    monkeypatch.setenv("DOCSTREAM_RATE_LIMIT_REDIS_URL", redis_url)
    monkeypatch.setenv("DOCSTREAM_RATE_LIMIT_LEGACY_KEY_READ", "false")
    monkeypatch.setenv("DOCSTREAM_ENV", "test")

    _reset_api_module()
    api_module = importlib.import_module("app.api")
    return TestClient(api_module.app), api_module


def _sample_payload(document_id: str) -> dict[str, str]:
    return {
        "document_id": document_id,
        "ocr_text": (
            "Vendor: Store Redis\n"
            "Invoice Number: INV-REDIS-1\n"
            "Date: 2026-02-15\n"
            "Subtotal: USD 100.00\n"
            "Tax: USD 8.00\n"
            "Total: USD 108.00\n"
            "Currency: USD\n"
        ),
    }


def test_redis_rate_limiter_backend_connects(monkeypatch) -> None:
    redis_url = _redis_test_url()
    redis_client = _ensure_redis(redis_url)
    redis_client.flushdb()

    _, api_module = _load_test_client(
        monkeypatch,
        api_key=f"test-api-key-{uuid.uuid4().hex}",
        redis_url=redis_url,
        max_requests=2,
    )
    api_module.rate_limiter.ping()


def test_redis_rate_limiting_applies_across_requests(monkeypatch) -> None:
    redis_url = _redis_test_url()
    redis_client = _ensure_redis(redis_url)
    redis_client.flushdb()

    api_key = f"test-api-key-{uuid.uuid4().hex}"
    client, _ = _load_test_client(
        monkeypatch,
        api_key=api_key,
        redis_url=redis_url,
        max_requests=2,
    )
    headers = {"X-API-Key": api_key}

    assert client.post("/process", headers=headers, json=_sample_payload("redis-doc-1")).status_code == 200
    assert client.post("/process", headers=headers, json=_sample_payload("redis-doc-2")).status_code == 200

    limited = client.post("/process", headers=headers, json=_sample_payload("redis-doc-3"))
    assert limited.status_code == 429
    assert limited.json()["error"]["code"] == 429
