"""Mapping helpers from internal pipeline result to API v2 response contract."""

from __future__ import annotations

import re
from typing import Any

from dateutil import parser as date_parser

from app.api_v2_models import (
    AmountsSection,
    DocumentSection,
    ExtractionMetaSection,
    LineItemV2,
    PaymentSection,
    ProcessResponseV2,
    ValidationSection,
)
from src.extraction.schemas import DocumentResult
from src.utils.logging import get_logger


mapper_logger = get_logger("docstream.api.v2_mapper")


class V2MappingError(ValueError):
    """Raised when API v2 mapping cannot preserve document integrity."""

    def __init__(
        self,
        message: str,
        *,
        missing_fields: list[str] | None = None,
        invalid_fields: list[str] | None = None,
    ) -> None:
        self.missing_fields = missing_fields or []
        self.invalid_fields = invalid_fields or []
        detail_parts: list[str] = []
        if self.missing_fields:
            detail_parts.append(f"missing={','.join(self.missing_fields)}")
        if self.invalid_fields:
            detail_parts.append(f"invalid={','.join(self.invalid_fields)}")
        detail = f" ({'; '.join(detail_parts)})" if detail_parts else ""
        super().__init__(f"{message}{detail}")


def map_document_result_to_v2(result: DocumentResult) -> ProcessResponseV2:
    """Convert pipeline document result to API v2 response model."""

    normalized = result.validation.normalized_fields if isinstance(result.validation.normalized_fields, dict) else {}
    validation_meta = normalized.get("_validation_meta")
    if not isinstance(validation_meta, dict):
        validation_meta = {}

    vendor_name_raw = normalized.get("vendor_name") or result.extracted.vendor_name
    invoice_number_raw = normalized.get("invoice_number") or result.extracted.invoice_number
    issue_date_raw = normalized.get("date") or result.extracted.date
    currency_raw = normalized.get("currency") or result.extracted.currency

    vendor_name = _as_non_empty_string(vendor_name_raw)
    invoice_number = _as_non_empty_string(invoice_number_raw)
    issue_date = _as_iso_date(issue_date_raw)
    currency = _as_currency_code(currency_raw)

    missing_fields, invalid_fields = _collect_required_field_issues(
        vendor_name_raw=vendor_name_raw,
        invoice_number_raw=invoice_number_raw,
        issue_date_raw=issue_date_raw,
        currency_raw=currency_raw,
        vendor_name=vendor_name,
        invoice_number=invoice_number,
        issue_date=issue_date,
        currency=currency,
    )
    if missing_fields or invalid_fields:
        mapper_logger.warning(
            "API v2 mapping rejected due to missing/invalid required fields",
            extra={
                "extra": {
                    "document_id": result.document_id,
                    "missing_fields": missing_fields,
                    "invalid_fields": invalid_fields,
                    "validation_errors": list(result.validation.errors),
                }
            },
        )
        raise V2MappingError(
            "Cannot map document result to API v2",
            missing_fields=missing_fields,
            invalid_fields=invalid_fields,
        )

    grand_total_raw = normalized.get("total", result.extracted.total)
    subtotal_raw = normalized.get("subtotal", result.extracted.subtotal)
    tax_raw = normalized.get("tax", result.extracted.tax)

    grand_total = _as_optional_float(grand_total_raw)
    subtotal = _as_optional_float(subtotal_raw)
    tax = _as_optional_float(tax_raw)

    amount_missing, amount_invalid = _collect_required_amount_issues(
        subtotal_raw=subtotal_raw,
        tax_raw=tax_raw,
        grand_total_raw=grand_total_raw,
        subtotal=subtotal,
        tax=tax,
        grand_total=grand_total,
    )
    if amount_missing or amount_invalid:
        mapper_logger.warning(
            "API v2 mapping rejected due to missing/invalid required amount fields",
            extra={
                "extra": {
                    "document_id": result.document_id,
                    "missing_fields": amount_missing,
                    "invalid_fields": amount_invalid,
                }
            },
        )
        raise V2MappingError(
            "Cannot map document result to API v2",
            missing_fields=amount_missing,
            invalid_fields=amount_invalid,
        )
    assert grand_total is not None
    assert subtotal is not None
    assert tax is not None

    discount = _as_optional_float(normalized.get("discount"))
    shipping = _as_optional_float(normalized.get("shipping"))

    amount_paid = _as_float(validation_meta.get("amount_paid"), default=0.0)
    if "amount_due" in validation_meta:
        amount_due = _as_float(validation_meta.get("amount_due"), default=0.0)
    else:
        amount_due = round(grand_total - amount_paid, 2)

    document_type = _resolve_document_type(normalized.get("document_type"), grand_total)

    extraction_confidence = _as_float(
        result.extracted.confidence
        if result.extracted.confidence is not None
        else normalized.get("_confidence_meta", {}).get("extraction_score"),
        default=0.0,
    )

    line_items = [
        LineItemV2(
            description=item.description,
            quantity=float(item.quantity),
            unit_price=float(item.unit_price),
            amount=float(item.total),
        )
        for item in result.extracted.line_items
    ]

    diagnostics = {
        "normalized_fields": normalized,
        "error_category": result.error_category,
        "parse_hints": list(result.extracted.parse_hints),
    }

    payment_state = _derive_payment_state(
        amount_paid,
        amount_due,
        grand_total,
        document_type=document_type,
    )

    return ProcessResponseV2(
        document=DocumentSection(
            document_type=document_type,
            vendor_name=vendor_name,
            invoice_number=invoice_number,
            issue_date=issue_date,
            currency=currency,
        ),
        amounts=AmountsSection(
            subtotal=subtotal,
            tax=tax,
            grand_total=grand_total,
            discount=discount,
            shipping=shipping,
        ),
        payment=PaymentSection(
            amount_paid=amount_paid,
            amount_due=amount_due,
            payment_state=payment_state,
        ),
        line_items=line_items,
        extraction_meta=ExtractionMetaSection(
            source=_map_source(result.extracted.source),
            extraction_confidence=_clamp01(extraction_confidence),
        ),
        validation=ValidationSection(
            is_valid=result.validation.is_valid,
            errors=list(result.validation.errors),
            warnings=list(result.validation.warnings),
            diagnostics=diagnostics,
            validation_score=_clamp01(_as_float(result.validation.confidence_score, default=0.0)),
        ),
        processing_ms=float(result.processing_ms),
    )


def _collect_required_field_issues(
    *,
    vendor_name_raw: Any,
    invoice_number_raw: Any,
    issue_date_raw: Any,
    currency_raw: Any,
    vendor_name: str | None,
    invoice_number: str | None,
    issue_date: str | None,
    currency: str | None,
) -> tuple[list[str], list[str]]:
    """Return missing and invalid required document fields for API v2 contract."""

    missing_fields: list[str] = []
    invalid_fields: list[str] = []

    if _is_missing(vendor_name_raw):
        missing_fields.append("vendor_name")
    elif vendor_name is None:
        invalid_fields.append("vendor_name")

    if _is_missing(invoice_number_raw):
        missing_fields.append("invoice_number")
    elif invoice_number is None:
        invalid_fields.append("invoice_number")

    if _is_missing(issue_date_raw):
        missing_fields.append("issue_date")
    elif issue_date is None:
        invalid_fields.append("issue_date")

    if _is_missing(currency_raw):
        missing_fields.append("currency")
    elif currency is None:
        invalid_fields.append("currency")

    return missing_fields, invalid_fields


def _collect_required_amount_issues(
    *,
    subtotal_raw: Any,
    tax_raw: Any,
    grand_total_raw: Any,
    subtotal: float | None,
    tax: float | None,
    grand_total: float | None,
) -> tuple[list[str], list[str]]:
    """Return missing and invalid amount fields required by API v2 schema."""

    missing_fields: list[str] = []
    invalid_fields: list[str] = []

    if _is_missing(subtotal_raw):
        missing_fields.append("amounts.subtotal")
    elif subtotal is None:
        invalid_fields.append("amounts.subtotal")

    if _is_missing(tax_raw):
        missing_fields.append("amounts.tax")
    elif tax is None:
        invalid_fields.append("amounts.tax")

    if _is_missing(grand_total_raw):
        missing_fields.append("amounts.grand_total")
    elif grand_total is None:
        invalid_fields.append("amounts.grand_total")

    return missing_fields, invalid_fields


def _is_missing(value: Any) -> bool:
    """Return true when a required value is absent."""

    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    return False


def _resolve_document_type(explicit_type: Any, grand_total: float) -> str:
    if explicit_type in {"invoice", "credit_note", "debit_note"}:
        return str(explicit_type)
    if grand_total < 0:
        return "credit_note"
    return "invoice"


def _derive_payment_state(
    amount_paid: float,
    amount_due: float,
    grand_total: float,
    *,
    document_type: str,
) -> str:
    """Resolve payment status and reject impossible financial states."""

    tol = 0.01
    if document_type == "credit_note" or grand_total < -tol:
        if amount_paid > tol or amount_due > tol:
            raise V2MappingError(
                "Invalid payment amounts for negative-total document",
                invalid_fields=["payment.amount_paid", "payment.amount_due"],
            )
        if abs(amount_due) <= tol:
            return "paid"
        return "unpaid"

    if amount_due < -tol or amount_paid > grand_total + tol:
        return "overpaid"
    if abs(amount_due) <= tol:
        return "paid" if amount_paid > tol else "unpaid"
    if amount_paid <= tol:
        return "unpaid"
    return "partially_paid"


def _map_source(source: str) -> str:
    raw = (source or "").lower()
    if "llm" in raw and "regex" in raw:
        return "hybrid"
    if "hybrid" in raw:
        return "hybrid"
    if "llm" in raw:
        return "llm"
    return "regex"


def _as_non_empty_string(value: Any) -> str | None:
    """Normalize any value to a non-empty string or return None."""

    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped if stripped else None


def _as_iso_date(value: Any) -> str | None:
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        if re.match(r"^\d{4}-\d{2}-\d{2}$", stripped):
            return stripped
        try:
            return date_parser.parse(stripped, dayfirst=True, fuzzy=True).date().isoformat()
        except (ValueError, OverflowError):
            return None
    return None


def _as_currency_code(value: Any) -> str | None:
    if isinstance(value, str):
        code = value.strip().upper()
        if re.match(r"^[A-Z]{3}$", code):
            return code
    return None


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _as_optional_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))
