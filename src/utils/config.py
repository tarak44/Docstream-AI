"""Configuration loader utilities."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


_ENV_PATTERN = re.compile(r"\$\{([A-Z0-9_]+):([^}]+)\}")


class LLMSettings(BaseModel):
    """Settings for LLM extraction behavior."""

    provider: str = "openai"
    model: str = "gpt-4o-mini"
    temperature: float = 0.0
    timeout_seconds: int = 30
    enabled: bool = True


class ValidationSettings(BaseModel):
    """Settings for validation tolerances and required fields."""

    total_tolerance: float = 0.05
    required_fields: list[str] = Field(default_factory=list)


class DatasetSettings(BaseModel):
    """Settings for dataset export behavior."""

    version_prefix: str = "v"
    export_json: bool = True
    export_csv: bool = True


class PipelineConfig(BaseModel):
    """Top-level pipeline configuration."""

    app: dict[str, Any]
    paths: dict[str, str]
    processing: dict[str, Any]
    extraction: dict[str, Any]
    validation: ValidationSettings
    dataset: DatasetSettings
    monitoring: dict[str, Any]


def _resolve_env(value: Any) -> Any:
    """Recursively replace ${ENV:default} placeholders with environment values."""

    if isinstance(value, dict):
        return {k: _resolve_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_resolve_env(v) for v in value]
    if isinstance(value, str):
        match = _ENV_PATTERN.fullmatch(value.strip())
        if match:
            env_name, default = match.groups()
            return os.getenv(env_name, default)
    return value


def load_config(config_path: str | Path) -> PipelineConfig:
    """Load pipeline configuration from YAML with environment interpolation."""

    path = Path(config_path)
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    resolved = _resolve_env(raw)
    if "extraction" in resolved and "llm" in resolved["extraction"]:
        resolved["extraction"]["llm"] = LLMSettings(**resolved["extraction"]["llm"]).model_dump()
    return PipelineConfig(**resolved)
