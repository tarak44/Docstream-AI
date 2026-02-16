"""Pydantic models for Document Intelligence API v2 response."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class DocumentSection(BaseModel):
    """Document identity and header fields."""

    document_type: Literal["invoice", "credit_note", "debit_note"]
    vendor_name: str = Field(min_length=1)
    invoice_number: str = Field(min_length=1)
    issue_date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    currency: str = Field(pattern=r"^[A-Z]{3}$", min_length=3, max_length=3)

    model_config = ConfigDict(extra="forbid")


class AmountsSection(BaseModel):
    """Amount-related invoice fields."""

    subtotal: float
    tax: float
    grand_total: float
    discount: float | None = None
    shipping: float | None = None

    model_config = ConfigDict(extra="forbid")


class PaymentSection(BaseModel):
    """Payment settlement fields."""

    amount_paid: float
    amount_due: float
    payment_state: Literal["unpaid", "partially_paid", "paid", "overpaid"]

    model_config = ConfigDict(extra="forbid")


class LineItemV2(BaseModel):
    """One structured line item."""

    description: str
    quantity: float
    unit_price: float
    amount: float
    tax_amount: float | None = None

    model_config = ConfigDict(extra="forbid")


class ExtractionMetaSection(BaseModel):
    """Extraction provenance and confidence."""

    source: Literal["regex", "llm", "hybrid"]
    extraction_confidence: float = Field(ge=0.0, le=1.0)

    model_config = ConfigDict(extra="forbid")


class ValidationSection(BaseModel):
    """Validation outcomes and diagnostics."""

    is_valid: bool
    errors: list[str]
    warnings: list[str]
    diagnostics: dict[str, Any]
    validation_score: float = Field(ge=0.0, le=1.0)

    model_config = ConfigDict(extra="forbid")


class ProcessResponseV2(BaseModel):
    """Top-level API v2 response contract."""

    document: DocumentSection
    amounts: AmountsSection
    payment: PaymentSection
    line_items: list[LineItemV2]
    extraction_meta: ExtractionMetaSection
    validation: ValidationSection
    processing_ms: float = Field(ge=0.0)

    model_config = ConfigDict(extra="forbid")
