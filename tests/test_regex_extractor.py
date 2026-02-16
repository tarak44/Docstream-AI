"""Unit tests for regex extraction behavior."""

from src.extraction.regex_extractor import RegexExtractor
from src.preprocessing.normalizer import TextPreprocessor


def test_regex_extracts_core_fields() -> None:
    extractor = RegexExtractor()
    text = (
        "Vendor: Coffee Labs\n"
        "Invoice Number: INV-12345\n"
        "Date: 2025-01-10\n"
        "Subtotal: USD 10.00\n"
        "Tax: USD 0.80\n"
        "Total: USD 10.80\n"
    )
    result = extractor.extract(text)

    assert result.vendor_name == "Coffee Labs"
    assert result.invoice_number == "INV-12345"
    assert result.date == "2025-01-10"
    assert result.subtotal == 10.00
    assert result.tax == 0.80
    assert result.total == 10.80
    assert result.currency == "USD"


def test_regex_handles_missing_fields_gracefully() -> None:
    extractor = RegexExtractor()
    text = "Receipt # R-88\nTotal: 20.00"
    result = extractor.extract(text)

    assert result.invoice_number == "R-88"
    assert result.total == 20.00
    assert result.vendor_name is None


def test_regex_extracts_invoice_sample_with_inr_and_invoice_date() -> None:
    extractor = RegexExtractor()
    preprocessor = TextPreprocessor()
    text = (
        "ABC Supplies Pvt Ltd\n"
        "GSTIN: 29ABCDE1234F1Z5\n"
        "Invoice No: INV-45892\n"
        "Invoice Date: 12/02/2026\n"
        "\n"
        "Bill To:\n"
        "XYZ Technologies Pvt Ltd\n"
        "\n"
        "Items:\n"
        "1. Printer Paper A4 - 500 sheets | Qty: 10 | Rate: 350.00 | Amount: 3500.00\n"
        "2. Office Chairs | Qty: 5 | Rate: 1410.00 | Amount: 7050.00\n"
        "\n"
        "Subtotal: 10550.00\n"
        "GST (18%): 1900.00\n"
        "Total Amount: ₹12450.00\n"
        "\n"
        "Payment Due: 27/02/2026\n"
        "Bank Details: HDFC Bank | A/C No: 50200012345678 | IFSC: HDFC0001234"
    )
    result = extractor.extract(preprocessor.preprocess(text))

    assert result.vendor_name == "ABC Supplies Pvt Ltd"
    assert result.invoice_number == "INV-45892"
    assert result.date == "12/02/2026"
    assert result.subtotal == 10550.00
    assert result.tax == 1900.00
    assert result.total == 12450.00
    assert result.currency == "INR"


def test_regex_extracts_eu_formatted_invoice() -> None:
    extractor = RegexExtractor()
    preprocessor = TextPreprocessor()
    text = (
        "Vendor: ABC Supplies GmbH\n"
        "Invoice: 45892\n"
        "Date: 12.02.2026\n"
        "Subtotal: 10.550,00\n"
        "VAT: 1.900,00\n"
        "Total: 12.450,00\n"
        "Currency: EUR"
    )
    result = extractor.extract(preprocessor.preprocess(text))

    assert result.vendor_name == "ABC Supplies GmbH"
    assert result.invoice_number == "45892"
    assert result.date == "12.02.2026"
    assert result.subtotal == 10550.00
    assert result.tax == 1900.00
    assert result.total == 12450.00
    assert result.currency == "EUR"
    assert "european_number_format_detected" in result.parse_hints
    assert "vat_mapped_to_tax" in result.parse_hints


def test_regex_flags_multiple_identifier_candidates() -> None:
    extractor = RegexExtractor()
    preprocessor = TextPreprocessor()
    text = (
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
    result = extractor.extract(preprocessor.preprocess(text))

    assert result.invoice_number == "INV-45892"
    assert "multiple_identifier_candidates_detected" in result.parse_hints


def test_regex_detects_currency_conflict_between_amount_and_declared_code() -> None:
    extractor = RegexExtractor()
    preprocessor = TextPreprocessor()
    text = (
        "ABC Supplies Pvt Ltd\n"
        "Invoice No: INV-45892\n"
        "Date: 12/02/2026\n"
        "Subtotal: ₹10550.00\n"
        "Tax: ₹1900.00\n"
        "Total: ₹12450.00\n"
        "Currency: USD"
    )
    result = extractor.extract(preprocessor.preprocess(text))

    assert result.currency == "INR"
    assert "currency_symbol_code_mismatch" in result.parse_hints
    assert "currency_conflict_detected" in result.parse_hints
    assert result.parse_metadata["declared_currency"] == "USD"
    assert result.parse_metadata["inferred_currency"] == "INR"


def test_regex_preserves_negative_amount_signs() -> None:
    extractor = RegexExtractor()
    preprocessor = TextPreprocessor()
    text = (
        "ABC Supplies Pvt Ltd\n"
        "Invoice No: INV-45900\n"
        "Date: 15/02/2026\n"
        "Subtotal: -10550.00\n"
        "Tax: -1900.00\n"
        "Total: -12450.00\n"
        "Currency: INR\n"
        "Reason: Returned goods"
    )
    result = extractor.extract(preprocessor.preprocess(text))

    assert result.subtotal == -10550.00
    assert result.tax == -1900.00
    assert result.total == -12450.00


def test_regex_flags_multiple_total_candidates() -> None:
    extractor = RegexExtractor()
    preprocessor = TextPreprocessor()
    text = (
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
    result = extractor.extract(preprocessor.preprocess(text))

    assert result.total == 12450.00
    assert "multiple_total_candidates_detected" in result.parse_hints


def test_regex_extracts_partial_payment_state() -> None:
    extractor = RegexExtractor()
    preprocessor = TextPreprocessor()
    text = (
        "ABC Supplies GmbH\n"
        "Invoice No: INV-47000\n"
        "Date: 18.02.2026\n"
        "Subtotal: €10.549,99\n"
        "VAT: €1.900,00\n"
        "Grand Total: €12.450,00\n"
        "Amount Paid: €10.000,00\n"
        "Amount Due: €2.450,00\n"
        "Currency: USD"
    )
    result = extractor.extract(preprocessor.preprocess(text))

    assert result.parse_metadata["amount_paid"] == 10000.0
    assert result.parse_metadata["amount_due"] == 2450.0
    assert result.parse_metadata["payment_state"] == "partially_paid"
    assert "partial_payment_detected" in result.parse_hints
