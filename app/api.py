"""FastAPI service exposing document processing endpoints."""

from __future__ import annotations

import json
import os
import secrets
import hashlib
from pathlib import Path
import time

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
try:
    from redis import Redis
    from redis.exceptions import RedisError
except ModuleNotFoundError:  # pragma: no cover - exercised via runtime behavior
    Redis = None

    class RedisError(Exception):
        """Fallback redis exception type when redis package is unavailable."""

from app.api_v2_models import ProcessResponseV2
from app.v2_mapper import V2MappingError, map_document_result_to_v2
from src.main_pipeline import DocumentPipeline
from src.utils.logging import get_logger


class ProcessRequest(BaseModel):
    """Request payload for OCR document processing."""

    document_id: str = Field(..., description="Stable identifier for input document")
    ocr_text: str = Field(..., description="Raw OCR text content")


class ProcessResponse(BaseModel):
    """Response payload for OCR processing results."""

    document_id: str
    extracted: dict
    validation: dict
    processing_ms: float
    error_category: str | None


class RateLimiterUnavailableError(RuntimeError):
    """Raised when Redis rate limiter backend is unavailable."""


class RedisRateLimiter:
    """Redis-backed fixed-window limiter shared across processes/instances."""

    def __init__(
        self,
        *,
        redis_url: str,
        max_requests: int,
        window_seconds: int,
        key_prefix: str = "docstream:ratelimit",
    ) -> None:
        if max_requests <= 0:
            raise ValueError("max_requests must be > 0")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be > 0")
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.key_prefix = key_prefix
        self._client = (
            Redis.from_url(redis_url, decode_responses=True)
            if Redis is not None
            else None
        )

    def ping(self) -> None:
        """Validate backend availability."""

        if self._client is None:
            raise RateLimiterUnavailableError("redis package is not installed")
        try:
            self._client.ping()
        except RedisError as exc:
            raise RateLimiterUnavailableError("Rate limiter backend unavailable") from exc

    def allow(self, key: str) -> bool:
        """Return true if request is within configured rate limit."""

        if self._client is None:
            raise RateLimiterUnavailableError("redis package is not installed")
        now_ms = int(time.time() * 1000)
        window_start_ms = now_ms - (self.window_seconds * 1000)
        redis_key = f"{self.key_prefix}:{key}"
        member = f"{now_ms}:{time.monotonic_ns()}"

        try:
            pipeline = self._client.pipeline()
            pipeline.zremrangebyscore(redis_key, 0, window_start_ms)
            pipeline.zadd(redis_key, {member: now_ms})
            pipeline.zcard(redis_key)
            pipeline.expire(redis_key, self.window_seconds)
            _, _, count, _ = pipeline.execute()
        except RedisError as exc:
            raise RateLimiterUnavailableError("Rate limiter backend unavailable") from exc

        return int(count) <= self.max_requests

    def is_limited(self, key: str) -> bool:
        """Check whether an existing key is already rate-limited without writing."""

        if self._client is None:
            raise RateLimiterUnavailableError("redis package is not installed")
        now_ms = int(time.time() * 1000)
        window_start_ms = now_ms - (self.window_seconds * 1000)
        redis_key = f"{self.key_prefix}:{key}"
        try:
            pipeline = self._client.pipeline()
            pipeline.zremrangebyscore(redis_key, 0, window_start_ms)
            pipeline.zcard(redis_key)
            _, count = pipeline.execute()
        except RedisError as exc:
            raise RateLimiterUnavailableError("Rate limiter backend unavailable") from exc
        return int(count) >= self.max_requests


app = FastAPI(title="DocStream AI API", version="1.0.0")
BASE_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = BASE_DIR / "configs" / "config.yaml"
V2_SCHEMA_PATH = BASE_DIR / "schemas" / "document_intelligence_api_v2_response.schema.json"
API_KEY_HEADER = "X-API-Key"
api_logger = get_logger("docstream.api")


def _get_int_env(name: str, default: int) -> int:
    """Parse positive integer env var with safe fallback."""

    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = int(raw)
        if value <= 0:
            return default
        return value
    except ValueError:
        return default


def _get_bool_env(name: str, default: bool) -> bool:
    """Parse bool env var with safe fallback."""

    raw = os.getenv(name)
    if raw is None:
        return default
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    return default


APP_ENV = os.getenv("DOCSTREAM_ENV", "dev").strip().lower()
if APP_ENV not in {"dev", "local", "test"} and not os.getenv("DOCSTREAM_API_KEY"):
    raise RuntimeError("DOCSTREAM_API_KEY must be set when DOCSTREAM_ENV is not dev/local/test")

RATE_LIMIT_REQUESTS = _get_int_env("DOCSTREAM_RATE_LIMIT_REQUESTS", 60)
RATE_LIMIT_WINDOW_SECONDS = _get_int_env("DOCSTREAM_RATE_LIMIT_WINDOW_SECONDS", 60)
RATE_LIMIT_REDIS_URL = os.getenv("DOCSTREAM_RATE_LIMIT_REDIS_URL", "redis://localhost:6379/0")
RATE_LIMIT_LEGACY_KEY_READ = _get_bool_env("DOCSTREAM_RATE_LIMIT_LEGACY_KEY_READ", True)
rate_limiter = RedisRateLimiter(
    redis_url=RATE_LIMIT_REDIS_URL,
    max_requests=RATE_LIMIT_REQUESTS,
    window_seconds=RATE_LIMIT_WINDOW_SECONDS,
)
if APP_ENV not in {"dev", "local", "test"}:
    rate_limiter.ping()

allowed_origins_raw = os.getenv(
    "DOCSTREAM_ALLOWED_ORIGINS",
    "http://localhost,http://127.0.0.1",
)
allowed_origins = [origin.strip() for origin in allowed_origins_raw.split(",") if origin.strip()]
allow_all_origins = "*" in allowed_origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if allow_all_origins else allowed_origins,
    allow_credentials=not allow_all_origins,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

pipeline = DocumentPipeline(config_path=CONFIG_PATH)


def _hash_api_key(value: str) -> str:
    """Hash API key material before deriving storage keys."""

    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def protect_processing_endpoint(
    request: Request,
    x_api_key: str | None = Header(default=None, alias=API_KEY_HEADER),
) -> None:
    """Validate API key and apply shared Redis rate limiting."""

    expected_api_key = os.getenv("DOCSTREAM_API_KEY")
    if not expected_api_key:
        raise HTTPException(status_code=503, detail="Server authentication is not configured")
    if x_api_key is None or not secrets.compare_digest(x_api_key, expected_api_key):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")

    client_host = request.client.host if request.client else "unknown"
    hashed_key = _hash_api_key(x_api_key)
    limiter_key = f"sha256:{hashed_key}:{client_host}"
    legacy_key = f"{x_api_key}:{client_host}"
    try:
        if RATE_LIMIT_LEGACY_KEY_READ and rate_limiter.is_limited(legacy_key):
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit exceeded. Retry in {RATE_LIMIT_WINDOW_SECONDS} seconds.",
            )
        allowed = rate_limiter.allow(limiter_key)
    except RateLimiterUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded. Retry in {RATE_LIMIT_WINDOW_SECONDS} seconds.",
        )


@app.exception_handler(HTTPException)
def handle_http_exception(_: Request, exc: HTTPException) -> JSONResponse:
    """Return a consistent envelope for explicit HTTP exceptions."""

    return JSONResponse(
        status_code=exc.status_code,
        content={"error": {"code": exc.status_code, "message": str(exc.detail)}},
    )


@app.exception_handler(RequestValidationError)
def handle_validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
    """Return a consistent envelope for request validation failures."""

    return JSONResponse(
        status_code=422,
        content={
            "error": {
                "code": 422,
                "message": "Invalid request payload",
                "details": exc.errors(),
            }
        },
    )


@app.exception_handler(Exception)
def handle_unexpected_exception(request: Request, exc: Exception) -> JSONResponse:
    """Catch-all error envelope for unhandled exceptions."""

    api_logger.error(
        "Unhandled API exception",
        extra={
            "extra": {
                "path": str(request.url.path),
                "method": request.method,
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
        },
    )
    return JSONResponse(
        status_code=500,
        content={"error": {"code": 500, "message": "Internal server error"}},
    )


@app.get("/health")
def health() -> dict[str, str]:
    """Health check endpoint."""

    return {"status": "ok"}


@app.post("/process", response_model=ProcessResponse)
def process_document(
    payload: ProcessRequest,
    _: None = Depends(protect_processing_endpoint),
) -> ProcessResponse:
    """Process one OCR document and return extracted structured output."""

    if not payload.ocr_text.strip():
        raise HTTPException(status_code=400, detail="ocr_text cannot be empty")

    result = pipeline.process_text(payload.document_id, payload.ocr_text)
    return ProcessResponse(
        document_id=result.document_id,
        extracted=result.extracted.model_dump(by_alias=True),
        validation=result.validation.model_dump(by_alias=True),
        processing_ms=result.processing_ms,
        error_category=result.error_category,
    )


@app.post("/process/v2", response_model=ProcessResponseV2)
def process_document_v2(
    payload: ProcessRequest,
    _: None = Depends(protect_processing_endpoint),
) -> ProcessResponseV2:
    """Process one OCR document and return API v2 structured response."""

    if not payload.ocr_text.strip():
        raise HTTPException(status_code=400, detail="ocr_text cannot be empty")

    result = pipeline.process_text(payload.document_id, payload.ocr_text)
    try:
        return map_document_result_to_v2(result)
    except V2MappingError as exc:
        api_logger.warning(
            "API v2 mapping failed",
            extra={
                "extra": {
                    "document_id": payload.document_id,
                    "error": str(exc),
                }
            },
        )
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/schemas/response-v2")
def get_response_schema_v2() -> dict:
    """Expose API v2 response JSON schema."""

    with V2_SCHEMA_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)
