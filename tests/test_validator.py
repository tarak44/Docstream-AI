"""Unit tests for validation rules."""

from src.extraction.schemas import ExtractedDocument, LineItem
from src.validation.validator import DocumentValidator


def _validator() -> DocumentValidator:
    return DocumentValidator(
        required_fields=["vendor_name", "invoice_number", "date", "subtotal", "total", "currency"],
        total_tolerance=0.05,
    )


def test_validator_accepts_valid_document() -> None:
    validator = _validator()
    extracted = ExtractedDocument(
        vendor_name="Store A",
        invoice_number="INV-1",
        date="2025-01-10",
        subtotal=100.0,
        tax=5.0,
        total=105.0,
        currency="usd",
    )
    result = validator.validate(extracted)

    assert result.is_valid is True
    assert result.errors == []
    assert result.normalized_fields["currency"] == "USD"


def test_validator_flags_total_mismatch() -> None:
    validator = _validator()
    extracted = ExtractedDocument(
        vendor_name="Store A",
        invoice_number="INV-2",
        date="2025-01-10",
        subtotal=100.0,
        tax=5.0,
        total=120.0,
        currency="USD",
    )
    result = validator.validate(extracted)

    assert result.is_valid is False
    assert "total_mismatch_subtotal_plus_tax" in result.errors
    assert result.confidence_score <= 0.7
    assert result.normalized_fields["_validation_meta"]["calculated_total"] == 105.0
    assert result.normalized_fields["_validation_meta"]["declared_total"] == 120.0
    assert result.normalized_fields["_validation_meta"]["difference"] == 15.0


def test_validator_flags_line_item_inconsistency_warning() -> None:
    validator = _validator()
    extracted = ExtractedDocument(
        vendor_name="Store A",
        invoice_number="INV-3",
        date="2025-01-10",
        subtotal=10.0,
        tax=0.0,
        total=10.0,
        currency="USD",
        line_items=[LineItem(description="A", quantity=2, unit_price=3.0, total=7.0)],
    )
    result = validator.validate(extracted)

    assert "line_item_total_inconsistency" in result.warnings


def test_validator_flags_ocr_noise_and_keeps_partial_confidence() -> None:
    validator = _validator()
    extracted = ExtractedDocument(
        vendor_name="ABC Supp1ies Pvt Ltd",
        invoice_number=None,
        date=None,
        subtotal=None,
        tax=None,
        total=None,
        currency="INR",
        source="regex_fallback",
        confidence=0.59,
    )
    result = validator.validate(extracted)

    assert result.is_valid is False
    assert "suspected_ocr_noise_vendor_name" in result.warnings
    assert "suspected_ocr_noise" in result.warnings
    assert result.confidence_score > 0


def test_validator_flags_currency_symbol_code_mismatch() -> None:
    validator = _validator()
    extracted = ExtractedDocument(
        vendor_name="ABC Supplies Pvt Ltd",
        invoice_number="INV-45892",
        date="12/02/2026",
        subtotal=10550.0,
        tax=1900.0,
        total=12450.0,
        currency="INR",
        source="regex_fallback",
        confidence=0.9,
        parse_hints=["currency_symbol_code_mismatch", "currency_conflict_detected"],
        parse_metadata={"declared_currency": "USD", "inferred_currency": "INR"},
    )
    result = validator.validate(extracted)

    assert result.is_valid is False
    assert "currency_symbol_code_mismatch" in result.errors
    assert result.normalized_fields["_validation_meta"]["declared_currency"] == "USD"
    assert result.normalized_fields["_validation_meta"]["inferred_currency"] == "INR"
    assert result.confidence_score <= 0.7


def test_validator_adds_rounding_warning_and_metadata_within_tolerance() -> None:
    validator = _validator()
    extracted = ExtractedDocument(
        vendor_name="ABC Supplies Pvt Ltd",
        invoice_number="INV-45892",
        date="12/02/2026",
        subtotal=10549.99,
        tax=1900.0,
        total=12450.0,
        currency="INR",
        source="regex_fallback",
        confidence=0.9,
    )
    result = validator.validate(extracted)

    assert result.is_valid is True
    assert "minor_rounding_difference_detected" in result.warnings
    assert result.normalized_fields["_validation_meta"]["calculated_total"] == 12449.99
    assert result.normalized_fields["_validation_meta"]["declared_total"] == 12450.0
    assert result.normalized_fields["_validation_meta"]["difference"] == 0.01
    assert result.normalized_fields["_validation_meta"]["tolerance_threshold"] == 0.05
    assert result.normalized_fields["_validation_meta"]["tolerance_applied"] is True
    assert result.confidence_score <= 0.94


def test_validator_detects_credit_note_from_negative_amounts() -> None:
    validator = _validator()
    extracted = ExtractedDocument(
        vendor_name="ABC Supplies Pvt Ltd",
        invoice_number="INV-45900",
        date="15/02/2026",
        subtotal=-10550.0,
        tax=-1900.0,
        total=-12450.0,
        currency="INR",
        source="regex_fallback",
        confidence=0.9,
    )
    result = validator.validate(extracted)

    assert result.is_valid is True
    assert "negative_amounts_detected" in result.warnings
    assert "credit_note_inferred" in result.warnings
    assert result.normalized_fields["document_type"] == "credit_note"
    assert result.confidence_score <= 0.93
