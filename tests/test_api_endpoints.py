"""Integration tests for FastAPI endpoints."""

from __future__ import annotations

import importlib
import sys

import pytest
from fastapi.testclient import TestClient


class _AllowAllRateLimiter:
    """Test limiter that always allows requests."""

    def allow(self, _: str) -> bool:
        return True

    def is_limited(self, _: str) -> bool:
        return False


class _FixedWindowRateLimiter:
    """Deterministic per-key limiter used by endpoint tests."""

    def __init__(self, max_requests: int) -> None:
        if max_requests <= 0:
            raise ValueError("max_requests must be > 0")
        self.max_requests = max_requests
        self._counts: dict[str, int] = {}

    def allow(self, key: str) -> bool:
        count = self._counts.get(key, 0) + 1
        self._counts[key] = count
        return count <= self.max_requests

    def is_limited(self, key: str) -> bool:
        return self._counts.get(key, 0) >= self.max_requests


class _CapturingRateLimiter(_AllowAllRateLimiter):
    """Test limiter that records keys used for rate limiting."""

    def __init__(self) -> None:
        self.seen_keys: list[str] = []
        self.seen_legacy_keys: list[str] = []

    def allow(self, key: str) -> bool:
        self.seen_keys.append(key)
        return True

    def is_limited(self, key: str) -> bool:
        self.seen_legacy_keys.append(key)
        return False


def _reset_api_module() -> None:
    """Ensure app.api is re-imported with fresh env-backed settings."""

    sys.modules.pop("app.api", None)


def _load_test_client(*, rate_limiter: object | None = None) -> tuple[TestClient, object]:
    """Create a test client with a reloaded API module and test limiter."""

    _reset_api_module()
    api_module = importlib.import_module("app.api")
    api_module.rate_limiter = rate_limiter or _AllowAllRateLimiter()
    return TestClient(api_module.app), api_module


def _assert_error_envelope(
    response,
    expected_status: int,
    expected_message_substring: str | None = None,
    *,
    expect_details: bool = False,
) -> None:
    """Assert API error responses follow the standard error envelope schema."""

    assert response.status_code == expected_status
    body = response.json()
    assert set(body.keys()) == {"error"}
    error = body["error"]
    assert error["code"] == expected_status
    assert isinstance(error["message"], str)
    assert error["message"]
    if expected_message_substring:
        assert expected_message_substring in error["message"]
    if expect_details:
        assert isinstance(error.get("details"), list)
    else:
        assert "details" not in error


def test_startup_fails_fast_without_api_key_in_non_dev(monkeypatch) -> None:
    monkeypatch.setenv("DOCSTREAM_ENV", "prod")
    monkeypatch.delenv("DOCSTREAM_API_KEY", raising=False)
    _reset_api_module()

    with pytest.raises(RuntimeError, match="DOCSTREAM_API_KEY must be set"):
        importlib.import_module("app.api")

    _reset_api_module()


def test_health_endpoint_is_public(monkeypatch) -> None:
    monkeypatch.setenv("DOCSTREAM_API_KEY", "test-api-key")
    client, _ = _load_test_client()

    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_process_endpoint_requires_api_key(monkeypatch) -> None:
    monkeypatch.setenv("DOCSTREAM_API_KEY", "test-api-key")
    client, _ = _load_test_client()

    response = client.post(
        "/process",
        json={"document_id": "doc-1", "ocr_text": "Vendor: A\nTotal: 10"},
    )
    _assert_error_envelope(response, 401, "Invalid or missing API key")


def test_process_v2_endpoint_requires_api_key(monkeypatch) -> None:
    monkeypatch.setenv("DOCSTREAM_API_KEY", "test-api-key")
    client, _ = _load_test_client()

    response = client.post(
        "/process/v2",
        json={"document_id": "doc-1", "ocr_text": "Vendor: A\nTotal: 10"},
    )
    _assert_error_envelope(response, 401, "Invalid or missing API key")


def test_process_endpoint_requires_server_auth_configuration(monkeypatch) -> None:
    monkeypatch.delenv("DOCSTREAM_API_KEY", raising=False)
    client, _ = _load_test_client()

    response = client.post(
        "/process",
        json={"document_id": "doc-1", "ocr_text": "Vendor: A\nTotal: 10"},
    )
    _assert_error_envelope(response, 503, "Server authentication is not configured")


def test_process_endpoint_rejects_wrong_api_key(monkeypatch) -> None:
    monkeypatch.setenv("DOCSTREAM_API_KEY", "test-api-key")
    client, _ = _load_test_client()

    response = client.post(
        "/process",
        headers={"X-API-Key": "wrong-key"},
        json={"document_id": "doc-1", "ocr_text": "Vendor: A\nTotal: 10"},
    )
    _assert_error_envelope(response, 401, "Invalid or missing API key")


def test_process_v2_endpoint_rejects_wrong_api_key(monkeypatch) -> None:
    monkeypatch.setenv("DOCSTREAM_API_KEY", "test-api-key")
    client, _ = _load_test_client()

    response = client.post(
        "/process/v2",
        headers={"X-API-Key": "wrong-key"},
        json={"document_id": "doc-1", "ocr_text": "Vendor: A\nTotal: 10"},
    )
    _assert_error_envelope(response, 401, "Invalid or missing API key")


def test_process_endpoint_accepts_valid_api_key(monkeypatch) -> None:
    monkeypatch.setenv("DOCSTREAM_API_KEY", "test-api-key")
    client, _ = _load_test_client()

    response = client.post(
        "/process",
        headers={"X-API-Key": "test-api-key"},
        json={
            "document_id": "doc-1",
            "ocr_text": (
                "Vendor: Store A\n"
                "Invoice Number: INV-100\n"
                "Date: 2025-01-10\n"
                "Subtotal: USD 100.00\n"
                "Tax: USD 8.00\n"
                "Total: USD 108.00\n"
            ),
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["document_id"] == "doc-1"
    assert "extracted" in body
    assert "validation" in body
    assert "processing_ms" in body


def test_process_endpoint_rejects_empty_ocr_text(monkeypatch) -> None:
    monkeypatch.setenv("DOCSTREAM_API_KEY", "test-api-key")
    client, _ = _load_test_client()

    response = client.post(
        "/process",
        headers={"X-API-Key": "test-api-key"},
        json={"document_id": "doc-empty", "ocr_text": "  \n\t"},
    )
    _assert_error_envelope(response, 400, "ocr_text cannot be empty")


def test_process_v2_endpoint_rejects_empty_ocr_text(monkeypatch) -> None:
    monkeypatch.setenv("DOCSTREAM_API_KEY", "test-api-key")
    client, _ = _load_test_client()

    response = client.post(
        "/process/v2",
        headers={"X-API-Key": "test-api-key"},
        json={"document_id": "doc-empty-v2", "ocr_text": "  "},
    )
    _assert_error_envelope(response, 400, "ocr_text cannot be empty")


def test_process_v2_endpoint_returns_structured_contract(monkeypatch) -> None:
    monkeypatch.setenv("DOCSTREAM_API_KEY", "test-api-key")
    client, _ = _load_test_client()

    response = client.post(
        "/process/v2",
        headers={"X-API-Key": "test-api-key"},
        json={
            "document_id": "doc-v2",
            "ocr_text": (
                "Vendor: Store B\n"
                "Invoice Number: INV-200\n"
                "Date: 2025-01-10\n"
                "Subtotal: EUR 100.00\n"
                "Tax: EUR 8.00\n"
                "Total: EUR 108.00\n"
                "Currency: EUR\n"
            ),
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert "document" in body
    assert "amounts" in body
    assert "payment" in body
    assert "line_items" in body
    assert "extraction_meta" in body
    assert "validation" in body
    assert "processing_ms" in body


def test_processing_endpoints_apply_rate_limit(monkeypatch) -> None:
    monkeypatch.setenv("DOCSTREAM_API_KEY", "test-api-key")
    monkeypatch.setenv("DOCSTREAM_RATE_LIMIT_REQUESTS", "2")
    monkeypatch.setenv("DOCSTREAM_RATE_LIMIT_WINDOW_SECONDS", "60")
    client, _ = _load_test_client(rate_limiter=_FixedWindowRateLimiter(max_requests=2))

    payload = {
        "document_id": "doc-rate",
        "ocr_text": (
            "Vendor: Store C\n"
            "Invoice Number: INV-300\n"
            "Date: 2025-01-10\n"
            "Subtotal: USD 100.00\n"
            "Tax: USD 8.00\n"
            "Total: USD 108.00\n"
        ),
    }
    headers = {"X-API-Key": "test-api-key"}

    assert client.post("/process", headers=headers, json=payload).status_code == 200
    assert client.post("/process", headers=headers, json=payload).status_code == 200
    rate_limited = client.post("/process", headers=headers, json=payload)
    _assert_error_envelope(rate_limited, 429, "Rate limit exceeded")


def test_rate_limiter_uses_hashed_api_key(monkeypatch) -> None:
    monkeypatch.setenv("DOCSTREAM_API_KEY", "test-api-key")
    monkeypatch.setenv("DOCSTREAM_RATE_LIMIT_LEGACY_KEY_READ", "false")
    capturing_limiter = _CapturingRateLimiter()
    client, _ = _load_test_client(rate_limiter=capturing_limiter)

    response = client.post(
        "/process",
        headers={"X-API-Key": "test-api-key"},
        json={
            "document_id": "doc-hash",
            "ocr_text": (
                "Vendor: Store D\n"
                "Invoice Number: INV-301\n"
                "Date: 2025-01-10\n"
                "Subtotal: USD 100.00\n"
                "Tax: USD 8.00\n"
                "Total: USD 108.00\n"
            ),
        },
    )
    assert response.status_code == 200
    assert capturing_limiter.seen_keys
    assert all("test-api-key" not in key for key in capturing_limiter.seen_keys)
    assert all(key.startswith("sha256:") for key in capturing_limiter.seen_keys)
    assert capturing_limiter.seen_legacy_keys == []


def test_process_v2_rejects_missing_required_mapped_fields(monkeypatch) -> None:
    monkeypatch.setenv("DOCSTREAM_API_KEY", "test-api-key")
    client, _ = _load_test_client()

    response = client.post(
        "/process/v2",
        headers={"X-API-Key": "test-api-key"},
        json={"document_id": "doc-v2-missing", "ocr_text": "Total: USD 10.00"},
    )
    _assert_error_envelope(response, 422, "Cannot map document result to API v2")


def test_response_schema_endpoint_is_public(monkeypatch) -> None:
    monkeypatch.setenv("DOCSTREAM_API_KEY", "test-api-key")
    client, _ = _load_test_client()

    response = client.get("/schemas/response-v2")
    assert response.status_code == 200
    body = response.json()
    assert body["$schema"].startswith("https://json-schema.org")
    assert "properties" in body


def test_cors_preflight_allows_configured_origin(monkeypatch) -> None:
    monkeypatch.setenv("DOCSTREAM_API_KEY", "test-api-key")
    monkeypatch.setenv("DOCSTREAM_ALLOWED_ORIGINS", "https://app.example.com")
    client, _ = _load_test_client()

    response = client.options(
        "/process",
        headers={
            "Origin": "https://app.example.com",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type,x-api-key",
        },
    )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "https://app.example.com"
    assert "POST" in response.headers["access-control-allow-methods"]


def test_cors_preflight_blocks_disallowed_origin(monkeypatch) -> None:
    monkeypatch.setenv("DOCSTREAM_API_KEY", "test-api-key")
    monkeypatch.setenv("DOCSTREAM_ALLOWED_ORIGINS", "https://app.example.com")
    client, _ = _load_test_client()

    response = client.options(
        "/process",
        headers={
            "Origin": "https://malicious.example.com",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type,x-api-key",
        },
    )
    assert response.status_code == 400
    assert "access-control-allow-origin" not in response.headers


def test_error_envelope_schema_consistency_for_auth_failures(monkeypatch) -> None:
    monkeypatch.setenv("DOCSTREAM_API_KEY", "test-api-key")
    client, _ = _load_test_client()

    for path in ("/process", "/process/v2"):
        response = client.post(
            path,
            json={"document_id": "doc-auth", "ocr_text": "Vendor: A\nTotal: 10"},
        )
        _assert_error_envelope(response, 401, "Invalid or missing API key")


def test_error_envelope_schema_consistency_for_empty_ocr(monkeypatch) -> None:
    monkeypatch.setenv("DOCSTREAM_API_KEY", "test-api-key")
    client, _ = _load_test_client()

    for path in ("/process", "/process/v2"):
        response = client.post(
            path,
            headers={"X-API-Key": "test-api-key"},
            json={"document_id": "doc-empty-schema", "ocr_text": "   "},
        )
        _assert_error_envelope(response, 400, "ocr_text cannot be empty")


def test_error_envelope_schema_consistency_for_422_validation(monkeypatch) -> None:
    monkeypatch.setenv("DOCSTREAM_API_KEY", "test-api-key")
    client, _ = _load_test_client()

    for path in ("/process", "/process/v2"):
        response = client.post(
            path,
            headers={"X-API-Key": "test-api-key"},
            json={"document_id": "doc-invalid-shape"},
        )
        _assert_error_envelope(
            response,
            422,
            "Invalid request payload",
            expect_details=True,
        )
