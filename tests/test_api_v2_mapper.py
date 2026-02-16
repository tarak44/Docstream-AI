"""Unit tests for API v2 response mapping."""

from datetime import UTC, datetime

import pytest

from app.v2_mapper import V2MappingError, map_document_result_to_v2
from src.extraction.schemas import DocumentResult, ExtractedDocument, LineItem, ValidationResult


def test_map_document_result_to_v2_maps_partial_payment_and_conflict() -> None:
    result = DocumentResult(
        document_id="invoice_final_boss_009",
        extracted=ExtractedDocument(
            vendor_name="ABC Supplies GmbH",
            invoice_number="INV-47000",
            date="18.02.2026",
            subtotal=10549.99,
            tax=1900.0,
            total=12450.0,
            currency="EUR",
            source="regex_fallback",
            confidence=0.82,
            parse_hints=["currency_conflict_detected", "partial_payment_detected"],
        ),
        validation=ValidationResult(
            is_valid=False,
            errors=["currency_symbol_code_mismatch"],
            warnings=["partial_payment_detected"],
            normalized_fields={
                "date": "2026-02-18",
                "currency": "EUR",
                "_validation_meta": {
                    "declared_currency": "USD",
                    "inferred_currency": "EUR",
                    "amount_paid": 10000.0,
                    "amount_due": 2450.0,
                    "payment_state": "partially_paid",
                },
            },
            confidence_score=0.59,
        ),
        processing_ms=5.0,
        error_category="currency_conflict",
        created_at=datetime.now(UTC),
    )

    mapped = map_document_result_to_v2(result)

    assert mapped.document.document_type == "invoice"
    assert mapped.document.issue_date == "2026-02-18"
    assert mapped.document.currency == "EUR"
    assert mapped.payment.amount_paid == 10000.0
    assert mapped.payment.amount_due == 2450.0
    assert mapped.payment.payment_state == "partially_paid"
    assert mapped.extraction_meta.source == "regex"
    assert mapped.validation.is_valid is False
    assert mapped.validation.validation_score == 0.59
    assert mapped.validation.diagnostics["error_category"] == "currency_conflict"


def test_map_document_result_to_v2_raises_for_missing_required_document_fields() -> None:
    result = DocumentResult(
        document_id="doc-2",
        extracted=ExtractedDocument(
            vendor_name=None,
            invoice_number=None,
            date=None,
            subtotal=None,
            tax=None,
            total=None,
            currency=None,
            line_items=[
                LineItem(description="A4 Paper", quantity=2.0, unit_price=5.0, total=10.0),
            ],
            source="llm",
            confidence=None,
        ),
        validation=ValidationResult(
            is_valid=False,
            errors=["missing_required_field:invoice_number"],
            warnings=[],
            normalized_fields={},
            confidence_score=0.0,
        ),
        processing_ms=7.1,
        error_category="missing_required_fields",
        created_at=datetime.now(UTC),
    )

    with pytest.raises(V2MappingError, match="Cannot map document result to API v2"):
        map_document_result_to_v2(result)


def test_map_document_result_to_v2_maps_negative_totals_to_credit_note_states() -> None:
    result = DocumentResult(
        document_id="credit-note-1",
        extracted=ExtractedDocument(
            vendor_name="Vendor X",
            invoice_number="CN-100",
            date="2026-02-18",
            subtotal=-100.0,
            tax=-10.0,
            total=-110.0,
            currency="EUR",
            source="regex_fallback",
            confidence=0.8,
        ),
        validation=ValidationResult(
            is_valid=True,
            errors=[],
            warnings=["credit_note_inferred"],
            normalized_fields={
                "date": "2026-02-18",
                "currency": "EUR",
                "document_type": "credit_note",
            },
            confidence_score=0.9,
        ),
        processing_ms=4.2,
        error_category=None,
        created_at=datetime.now(UTC),
    )

    mapped = map_document_result_to_v2(result)

    assert mapped.document.document_type == "credit_note"
    assert mapped.payment.payment_state == "unpaid"
    assert mapped.payment.amount_due == -110.0


def test_map_document_result_to_v2_rejects_invalid_credit_note_payment_signs() -> None:
    result = DocumentResult(
        document_id="credit-note-2",
        extracted=ExtractedDocument(
            vendor_name="Vendor Y",
            invoice_number="CN-101",
            date="2026-02-18",
            subtotal=-100.0,
            tax=-10.0,
            total=-110.0,
            currency="EUR",
            source="regex_fallback",
            confidence=0.8,
            parse_metadata={"amount_paid": 5.0, "amount_due": 0.0},
        ),
        validation=ValidationResult(
            is_valid=False,
            errors=[],
            warnings=["credit_note_inferred"],
            normalized_fields={
                "date": "2026-02-18",
                "currency": "EUR",
                "document_type": "credit_note",
                "_validation_meta": {"amount_paid": 5.0, "amount_due": 0.0},
            },
            confidence_score=0.6,
        ),
        processing_ms=4.2,
        error_category="validation_failure",
        created_at=datetime.now(UTC),
    )

    with pytest.raises(V2MappingError, match="Invalid payment amounts for negative-total document"):
        map_document_result_to_v2(result)
