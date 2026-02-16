# Project Title
**DocStream AI**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](./pyproject.toml)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.116.1-009688?logo=fastapi&logoColor=white)](./requirements.txt)
[![Pydantic](https://img.shields.io/badge/Pydantic-2.11.7-E92063?logo=pydantic&logoColor=white)](./requirements.txt)
[![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)](./Dockerfile)

# Description
DocStream AI is a document intelligence backend for extracting structured invoice data from OCR text with deterministic validation and confidence scoring.

The system is designed for reliability and auditability. It separates extraction, normalization, validation, confidence scoring, and routing/observability so failures are explainable and monitorable.

# Tech Stack
- Python 3.10+
- FastAPI
- Pydantic v2
- OpenAI-compatible SDK (OpenAI and Groq endpoint support)
- PyYAML
- python-dateutil
- Redis (shared API rate limiting backend)
- Pytest
- Docker

# Project Structure
```text
docstream_ai/
|- app/
|  |- api.py
|  |- api_v2_models.py
|  `- v2_mapper.py
|- configs/
|  `- config.yaml
|- data/
|  |- raw/
|  |- interim/
|  `- labeled/
|- schemas/
|  `- document_intelligence_api_v2_response.schema.json
|- src/
|  |- main_pipeline.py
|  |- ingestion/
|  |- preprocessing/
|  |- extraction/
|  |- validation/
|  |- dataset_builder/
|  |- monitoring/
|  `- utils/
|- tests/
|- Dockerfile
|- requirements.txt
|- requirements-dev.txt
`- pyproject.toml
```

# Architecture Overview
High-level flow:
1. OCR text input
2. Preprocessing and normalization
3. Extraction (LLM with deterministic regex fallback)
4. Validation and confidence scoring
5. API response mapping (v1 and v2 contracts)
6. Monitoring, dataset export, and downstream routing

Rate limiting is API-layer and Redis-backed to remain consistent across multiple app instances.

# Installation
## Prerequisites
- Python 3.10+
- Redis 7+ (required for shared API rate limiting)

## Local setup
```bash
cd docstream_ai
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
# source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

## Run Redis locally
Option A (native Redis install):
```bash
redis-server
```

Option B (Docker):
```bash
docker run --name docstream-redis -p 6379:6379 -d redis:7-alpine
```

# Configuration
Primary config file: [`configs/config.yaml`](./configs/config.yaml)

Environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `DOCSTREAM_ENV` | `dev` | App environment label |
| `DOCSTREAM_LOG_LEVEL` | `INFO` | Logging level |
| `DOCSTREAM_API_KEY` | none | Required API key for `/process` and `/process/v2` |
| `DOCSTREAM_ALLOWED_ORIGINS` | `http://localhost,http://127.0.0.1` | CORS allowlist |
| `DOCSTREAM_RATE_LIMIT_REQUESTS` | `60` | Max requests per key/IP in a window |
| `DOCSTREAM_RATE_LIMIT_WINDOW_SECONDS` | `60` | Rate-limit window duration |
| `DOCSTREAM_RATE_LIMIT_REDIS_URL` | `redis://localhost:6379/0` | Redis URL for shared limiter |
| `DOCSTREAM_RATE_LIMIT_LEGACY_KEY_READ` | `true` | Temporary read-only legacy raw-key migration support |
| `OPENAI_API_KEY` | none | OpenAI provider key |
| `GROQ_API_KEY` | none | Groq provider key |

Notes:
- Startup fails fast when `DOCSTREAM_ENV` is not `dev/local/test` and `DOCSTREAM_API_KEY` is missing.
- In non-dev environments, startup also validates Redis limiter connectivity.

# Usage
## Start API locally
```bash
set DOCSTREAM_ENV=dev
set DOCSTREAM_API_KEY=change-me
set DOCSTREAM_RATE_LIMIT_REDIS_URL=redis://localhost:6379/0
uvicorn app.api:app --reload --port 8000
```

## Health check
```bash
curl -X GET http://127.0.0.1:8000/health
```

## Process OCR text (v1)
```bash
curl -X POST http://127.0.0.1:8000/process ^
  -H "X-API-Key: change-me" ^
  -H "Content-Type: application/json" ^
  -d "{\"document_id\":\"invoice_001\",\"ocr_text\":\"Vendor: Acme Corp\nInvoice Number: INV-42\nDate: 2025-01-10\nSubtotal: USD 100.00\nTax: USD 8.00\nTotal: USD 108.00\"}"
```

## Process OCR text (v2)
```bash
curl -X POST http://127.0.0.1:8000/process/v2 ^
  -H "X-API-Key: change-me" ^
  -H "Content-Type: application/json" ^
  -d "{\"document_id\":\"invoice_001\",\"ocr_text\":\"Vendor: Acme Corp\nInvoice Number: INV-42\nDate: 2025-01-10\nSubtotal: USD 100.00\nTax: USD 8.00\nTotal: USD 108.00\"}"
```

## Run batch pipeline
```bash
python -m src.main_pipeline
```

# API Documentation
Base URL (local): `http://127.0.0.1:8000`

## `GET /health`
- Public health endpoint.

## `POST /process`
- Protected by `X-API-Key`.
- Body:
```json
{
  "document_id": "string",
  "ocr_text": "string"
}
```

## `POST /process/v2`
- Protected by `X-API-Key`.
- Same request body as `/process`.
- Returns strict v2 contract.
- Mapping now fails with `422` if required v2 document fields are missing/invalid (no fabricated placeholders).

## `GET /schemas/response-v2`
- Public endpoint returning v2 JSON Schema.

Error envelope format:
```json
{
  "error": {
    "code": 422,
    "message": "..."
  }
}
```

# Tests
Run full test suite:
```bash
pytest -q
```

Redis integration tests are included and marked as `integration`.

Targeted runs:
```bash
pytest -q tests/test_api_endpoints.py
pytest -q tests/test_api_redis_integration.py
pytest -q tests/test_pipeline_error_category.py
```

# Deployment
## Docker build
```bash
docker build -t docstream-ai:latest .
```

## Docker run (with host Redis)
```bash
docker run --rm -p 8000:8000 ^
  -e DOCSTREAM_ENV=prod ^
  -e DOCSTREAM_API_KEY=change-me ^
  -e DOCSTREAM_RATE_LIMIT_REDIS_URL=redis://host.docker.internal:6379/0 ^
  docstream-ai:latest
```

Note:
- On Linux, use a reachable Redis host/network alias for `DOCSTREAM_RATE_LIMIT_REDIS_URL`.

# Troubleshooting
- `503 Server authentication is not configured`: set `DOCSTREAM_API_KEY`.
- `503 Rate limiter backend unavailable`: verify Redis URL/connectivity.
- `429 Rate limit exceeded`: tune rate-limit env variables.
- `422 Cannot map document result to API v2`: required v2 document fields are missing/invalid.

# Contributing
1. Create a branch from `main`.
2. Add/modify tests with code changes.
3. Run `pytest -q`.
4. Open a PR with test evidence and migration notes.

# License
This project is licensed under the MIT License. See [`LICENSE`](./LICENSE).

# Credits
- FastAPI
- Pydantic
- PyYAML
- python-dateutil
- OpenAI Python SDK
- Redis
- Pytest
