"""Data schemas shared across pipeline components."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from pydantic import AliasChoices, BaseModel, ConfigDict, Field


class LineItem(BaseModel):
    """Represents a parsed line item from a document."""

    description: str
    quantity: float = 1.0
    unit_price: float
    total: float = Field(
        validation_alias=AliasChoices("total", "amount"),
        serialization_alias="amount",
    )


class ExtractedDocument(BaseModel):
    """Structured fields extracted from an invoice/receipt document."""

    vendor_name: str | None = None
    invoice_number: str | None = None
    date: str | None = None
    subtotal: float | None = None
    tax: float | None = None
    total: float | None = None
    currency: str | None = None
    line_items: list[LineItem] = Field(default_factory=list)
    source: str = "unknown"
    confidence: float | None = None
    parse_hints: list[str] = Field(default_factory=list, exclude=True)
    parse_metadata: dict[str, Any] = Field(default_factory=dict, exclude=True)

    model_config = ConfigDict(extra="ignore")


class ValidationResult(BaseModel):
    """Validation outcomes for extracted document fields."""

    is_valid: bool
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    normalized_fields: dict[str, Any] = Field(default_factory=dict)
    confidence_score: float = 0.0


class DocumentResult(BaseModel):
    """Final per-document processing output."""

    document_id: str
    extracted: ExtractedDocument
    validation: ValidationResult
    processing_ms: float
    error_category: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class GroundTruthRecord(BaseModel):
    """Optional record for field-level accuracy evaluation."""

    document_id: str
    fields: dict[str, Any]
