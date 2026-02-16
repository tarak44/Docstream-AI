"""Unit tests for ActiveLearningManager behavior."""

from datetime import UTC, datetime

import pytest

from src.monitoring.active_learning import ActiveLearningManager


def _case(
    *,
    raw_ocr_text: str,
    vendor_name: str,
    extracted_fields: dict[str, object],
    corrected_fields: dict[str, object],
    field_confidence: dict[str, float] | None = None,
    validation_errors: list[str] | None = None,
    timestamp: str | None = None,
) -> dict:
    return {
        "raw_ocr_text": raw_ocr_text,
        "extracted_fields": extracted_fields,
        "corrected_fields": corrected_fields,
        "field_confidence": field_confidence
        if field_confidence is not None
        else {"invoice_number": 0.9, "total": 0.8},
        "validation_errors": validation_errors if validation_errors is not None else [],
        "vendor_name": vendor_name,
        "timestamp": timestamp if timestamp is not None else datetime.now(UTC).isoformat(),
    }


def test_active_learning_manager_computes_field_and_vendor_rates() -> None:
    manager = ActiveLearningManager(window_size=5)

    manager.record_review_case(
        _case(
            raw_ocr_text="Vendor A\nInvoice No: A-1\nTotal: 100",
            vendor_name="Vendor A",
            extracted_fields={"invoice_number": "A-1", "total": 100.0, "tax": 10.0},
            corrected_fields={"invoice_number": "A-1", "total": 100.0, "tax": 12.0},
        )
    )
    manager.record_review_case(
        _case(
            raw_ocr_text="Vendor A\nInvoice No: A-2\nTotal: 90",
            vendor_name="Vendor A",
            extracted_fields={"invoice_number": "A-2", "total": 100.0, "tax": 10.0},
            corrected_fields={"invoice_number": "A-2", "total": 90.0, "tax": 10.0},
        )
    )
    manager.record_review_case(
        _case(
            raw_ocr_text="Vendor B\nInvoice No: B-1\nTotal: 120",
            vendor_name="Vendor B",
            extracted_fields={"invoice_number": "B-1", "total": 120.0, "tax": 18.0},
            corrected_fields={"invoice_number": "B-1", "total": 120.0, "tax": 18.0},
        )
    )

    assert manager.get_field_error_rate("tax") == pytest.approx(0.3333, abs=1e-4)
    assert manager.get_field_error_rate("total") == pytest.approx(0.3333, abs=1e-4)
    assert manager.get_vendor_error_rate("Vendor A") == pytest.approx(1.0, abs=1e-9)
    assert manager.get_vendor_error_rate("Vendor B") == pytest.approx(0.0, abs=1e-9)
    assert manager.get_top_problematic_fields(2) == ["tax", "total"]


def test_active_learning_manager_enforces_rolling_window() -> None:
    manager = ActiveLearningManager(window_size=2)

    manager.record_review_case(
        _case(
            raw_ocr_text="Vendor X\nInvoice No: X-1",
            vendor_name="Vendor X",
            extracted_fields={"total": 100.0},
            corrected_fields={"total": 90.0},
        )
    )
    manager.record_review_case(
        _case(
            raw_ocr_text="Vendor X\nInvoice No: X-2",
            vendor_name="Vendor X",
            extracted_fields={"total": 100.0},
            corrected_fields={"total": 100.0},
        )
    )
    manager.record_review_case(
        _case(
            raw_ocr_text="Vendor Y\nInvoice No: Y-1",
            vendor_name="Vendor Y",
            extracted_fields={"total": 80.0},
            corrected_fields={"total": 70.0},
        )
    )

    assert manager.get_vendor_error_rate("Vendor X") == pytest.approx(0.0, abs=1e-9)
    assert manager.get_vendor_error_rate("Vendor Y") == pytest.approx(1.0, abs=1e-9)
    assert manager.get_field_error_rate("total") == pytest.approx(0.5, abs=1e-9)


def test_active_learning_manager_tracks_template_signature_frequency() -> None:
    manager = ActiveLearningManager(window_size=5)

    text_a = "Vendor A\nInvoice No: A-1\nTotal: 100"
    text_b = "Vendor A\nInvoice No: A-2\nTotal: 999"
    text_c = "Vendor C\nCredit Note: C-1\nTotal: -50"

    manager.record_review_case(
        _case(
            raw_ocr_text=text_a,
            vendor_name="Vendor A",
            extracted_fields={"total": 100.0},
            corrected_fields={"total": 100.0},
        )
    )
    manager.record_review_case(
        _case(
            raw_ocr_text=text_b,
            vendor_name="Vendor A",
            extracted_fields={"total": 999.0},
            corrected_fields={"total": 999.0},
        )
    )
    manager.record_review_case(
        _case(
            raw_ocr_text=text_c,
            vendor_name="Vendor C",
            extracted_fields={"total": -50.0},
            corrected_fields={"total": -50.0},
        )
    )

    frequencies = manager.get_template_signature_frequency()
    assert len(frequencies) == 2
    assert sorted(frequencies.values()) == [1, 2]


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({}, "data is missing required keys"),
        (
            _case(
                raw_ocr_text="x",
                vendor_name="v",
                extracted_fields={"a": 1},
                corrected_fields={"a": 1},
                field_confidence={"a": 1.1},
            ),
            "field_confidence\\[a\\] must be between 0 and 1",
        ),
        (
            _case(
                raw_ocr_text="x",
                vendor_name="v",
                extracted_fields={"a": 1},
                corrected_fields={"a": 1},
                validation_errors=[123],  # type: ignore[list-item]
            ),
            "validation_errors must contain non-empty strings",
        ),
    ],
)
def test_active_learning_manager_input_validation(payload: dict, message: str) -> None:
    manager = ActiveLearningManager(window_size=5)
    with pytest.raises(ValueError, match=message):
        manager.record_review_case(payload)
