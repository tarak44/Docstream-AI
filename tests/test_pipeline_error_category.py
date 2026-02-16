"""Pipeline-level tests for failure categorization behavior."""

from pathlib import Path

from src.main_pipeline import DocumentPipeline

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "config.yaml"


def test_pipeline_sets_ocr_noise_error_category_for_noisy_extraction() -> None:
    pipeline = DocumentPipeline(config_path=CONFIG_PATH)
    ocr_text = (
        "ABC Supp1ies Pvt Ltd\n"
        "Invoice N0: INV-4589Z\n"
        "Date: 12/O2/2026\n"
        "Subtota1: 10S50.00\n"
        "GST: 19O0.00\n"
        "TotaI: 1245O.OO\n"
        "Currency: INR"
    )

    result = pipeline.process_text("invoice_ocr_noise_001", ocr_text)

    assert result.validation.is_valid is False
    assert result.error_category == "ocr_noise_extraction_failure"


def test_pipeline_extracts_eu_formatted_invoice_successfully() -> None:
    pipeline = DocumentPipeline(config_path=CONFIG_PATH)
    ocr_text = (
        "Vendor: ABC Supplies GmbH\n"
        "Invoice: 45892\n"
        "Date: 12.02.2026\n"
        "Subtotal: 10.550,00\n"
        "VAT: 1.900,00\n"
        "Total: 12.450,00\n"
        "Currency: EUR"
    )

    result = pipeline.process_text("invoice_eu_format_002", ocr_text)

    assert result.validation.is_valid is True
    assert result.error_category is None
    assert result.extracted.invoice_number == "45892"
    assert result.extracted.subtotal == 10550.00
    assert result.extracted.tax == 1900.00
    assert result.extracted.total == 12450.00
    assert result.extracted.currency == "EUR"
    assert "european_number_format_detected" in result.validation.warnings
    assert "vat_mapped_to_tax" in result.validation.warnings
    assert "date_normalized_to_iso" in result.validation.warnings


def test_pipeline_categorizes_locale_format_failures_with_vat_line_start() -> None:
    pipeline = DocumentPipeline(config_path=CONFIG_PATH)
    ocr_text = (
        "Supplier ABC GmbH\n"
        "Document ID: 45892\n"
        "Issued On: 18.02.2026\n"
        "Net Amount: 10.550,00\n"
        "VAT: 1.900,00\n"
        "Amount Payable: 12.450,00\n"
        "Currency: EUR"
    )

    result = pipeline.process_text("invoice_locale_fail_001", ocr_text)

    assert result.validation.is_valid is False
    assert result.error_category == "unsupported_locale_format"


def test_pipeline_categorizes_locale_format_failures_with_decimal_comma_fallback() -> None:
    pipeline = DocumentPipeline(config_path=CONFIG_PATH)
    ocr_text = (
        "Merchant: ABC GmbH\n"
        "Doc No: 7001\n"
        "Issued On: 18.02.2026\n"
        "Net Amount: 1099,95\n"
        "Total Due: 1099,95\n"
        "Currency: EUR"
    )

    result = pipeline.process_text("invoice_locale_fail_002", ocr_text)

    assert result.validation.is_valid is False
    assert result.error_category == "unsupported_locale_format"


def test_pipeline_warns_on_multiple_identifier_candidates() -> None:
    pipeline = DocumentPipeline(config_path=CONFIG_PATH)
    ocr_text = (
        "ABC Supplies Pvt Ltd\n"
        "PO Number: PO-99182\n"
        "Invoice No: INV-45892\n"
        "Reference No: INV-45892-REV1\n"
        "Order ID: 45892\n"
        "Date: 12/02/2026\n"
        "Subtotal: 10550.00\n"
        "Tax: 1900.00\n"
        "Total: 12450.00\n"
        "Currency: INR"
    )

    result = pipeline.process_text("invoice_multiple_ids_003", ocr_text)

    assert result.validation.is_valid is True
    assert result.error_category is None
    assert result.extracted.invoice_number == "INV-45892"
    assert "multiple_identifier_candidates_detected" in result.validation.warnings


def test_pipeline_amount_mismatch_reduces_validation_confidence() -> None:
    pipeline = DocumentPipeline(config_path=CONFIG_PATH)
    ocr_text = (
        "ABC Supplies Pvt Ltd\n"
        "Invoice No: INV-45892\n"
        "Date: 12/02/2026\n"
        "Subtotal: 10000\n"
        "Tax: 1800\n"
        "Total: 12450\n"
        "Currency: INR"
    )

    result = pipeline.process_text("invoice_amount_mismatch_004", ocr_text)

    assert result.validation.is_valid is False
    assert result.error_category == "amount_mismatch"
    assert result.validation.confidence_score <= 0.7
    assert result.validation.normalized_fields["_validation_meta"]["calculated_total"] == 11800.0
    assert result.validation.normalized_fields["_validation_meta"]["declared_total"] == 12450.0
    assert result.validation.normalized_fields["_validation_meta"]["difference"] == 650.0


def test_pipeline_currency_conflict_is_invalid_and_categorized() -> None:
    pipeline = DocumentPipeline(config_path=CONFIG_PATH)
    ocr_text = (
        "ABC Supplies Pvt Ltd\n"
        "Invoice No: INV-45892\n"
        "Date: 12/02/2026\n"
        "Subtotal: INR 10550.00\n"
        "Tax: INR 1900.00\n"
        "Total: INR 12450.00\n"
        "Currency: USD"
    )

    result = pipeline.process_text("invoice_currency_conflict_005", ocr_text)

    assert result.validation.is_valid is False
    assert result.error_category == "currency_conflict"
    assert "currency_symbol_code_mismatch" in result.validation.errors
    assert result.validation.normalized_fields["_validation_meta"]["declared_currency"] == "USD"
    assert result.validation.normalized_fields["_validation_meta"]["inferred_currency"] == "INR"
    assert result.validation.confidence_score <= 0.7


def test_pipeline_rounding_edge_warns_but_stays_valid() -> None:
    pipeline = DocumentPipeline(config_path=CONFIG_PATH)
    ocr_text = (
        "ABC Supplies Pvt Ltd\n"
        "Invoice No: INV-45892\n"
        "Date: 12/02/2026\n"
        "Subtotal: 10549.99\n"
        "Tax: 1900.00\n"
        "Total: 12450.00\n"
        "Currency: INR"
    )

    result = pipeline.process_text("invoice_rounding_edge_006", ocr_text)

    assert result.validation.is_valid is True
    assert result.error_category is None
    assert "minor_rounding_difference_detected" in result.validation.warnings
    assert result.validation.normalized_fields["_validation_meta"]["calculated_total"] == 12449.99
    assert result.validation.normalized_fields["_validation_meta"]["declared_total"] == 12450.0
    assert result.validation.normalized_fields["_validation_meta"]["difference"] == 0.01
    assert result.validation.normalized_fields["_validation_meta"]["tolerance_applied"] is True
    assert result.validation.confidence_score <= 0.93


def test_pipeline_credit_note_keeps_negative_signs_and_warns() -> None:
    pipeline = DocumentPipeline(config_path=CONFIG_PATH)
    ocr_text = (
        "ABC Supplies Pvt Ltd\n"
        "Invoice No: INV-45900\n"
        "Date: 15/02/2026\n"
        "Subtotal: -10550.00\n"
        "Tax: -1900.00\n"
        "Total: -12450.00\n"
        "Currency: INR\n"
        "Reason: Returned goods"
    )

    result = pipeline.process_text("invoice_credit_note_007", ocr_text)

    assert result.validation.is_valid is True
    assert result.error_category is None
    assert result.extracted.subtotal == -10550.0
    assert result.extracted.tax == -1900.0
    assert result.extracted.total == -12450.0
    assert "negative_amounts_detected" in result.validation.warnings
    assert "credit_note_inferred" in result.validation.warnings
    assert result.validation.normalized_fields["document_type"] == "credit_note"
    assert result.validation.confidence_score <= 0.93


def test_pipeline_warns_on_multiple_total_candidates() -> None:
    pipeline = DocumentPipeline(config_path=CONFIG_PATH)
    ocr_text = (
        "ABC Supplies Pvt Ltd\n"
        "Invoice No: INV-46000\n"
        "Date: 18/02/2026\n"
        "Subtotal: 10550.00\n"
        "Tax: 1900.00\n"
        "Grand Total: 12450.00\n"
        "Amount Paid: 12450.00\n"
        "Amount Due: 0.00\n"
        "Currency: INR"
    )

    result = pipeline.process_text("invoice_duplicate_totals_008", ocr_text)

    assert result.validation.is_valid is True
    assert result.error_category is None
    assert result.extracted.total == 12450.0
    assert "multiple_total_candidates_detected" in result.validation.warnings


def test_pipeline_exposes_partial_payment_state_metadata() -> None:
    pipeline = DocumentPipeline(config_path=CONFIG_PATH)
    ocr_text = (
        "ABC Supplies GmbH\n"
        "Invoice No: INV-47000\n"
        "Date: 18.02.2026\n"
        "Subtotal: EUR 10.549,99\n"
        "VAT: EUR 1.900,00\n"
        "Grand Total: EUR 12.450,00\n"
        "Amount Paid: EUR 10.000,00\n"
        "Amount Due: EUR 2.450,00\n"
        "Currency: USD"
    )

    result = pipeline.process_text("invoice_final_boss_009", ocr_text)

    assert result.validation.is_valid is False
    assert result.error_category == "currency_conflict"
    assert "multiple_total_candidates_detected" in result.validation.warnings
    assert "partial_payment_detected" in result.validation.warnings
    assert result.validation.normalized_fields["_validation_meta"]["amount_paid"] == 10000.0
    assert result.validation.normalized_fields["_validation_meta"]["amount_due"] == 2450.0
    assert result.validation.normalized_fields["_validation_meta"]["payment_state"] == "partially_paid"
