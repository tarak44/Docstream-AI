"""Unit tests for invoice observability tracker."""

import pytest

from src.monitoring.observability import InvoiceObservabilityTracker


def test_observability_tracker_aggregate_and_rolling_metrics() -> None:
    tracker = InvoiceObservabilityTracker(window_size=2)

    tracker.record_result(
        extraction_confidence=0.9,
        validation_score=0.8,
        field_confidence={"invoice_number": 0.95, "currency": 0.85},
        error_category=None,
        fallback_triggered=False,
        fallback_succeeded=False,
        human_review_escalated=False,
        processing_latency_ms=10.0,
    )
    tracker.record_result(
        extraction_confidence=0.7,
        validation_score=0.6,
        field_confidence={"invoice_number": 0.75, "currency": 0.65},
        error_category="currency_conflict",
        fallback_triggered=True,
        fallback_succeeded=True,
        human_review_escalated=True,
        processing_latency_ms=20.0,
    )
    tracker.record_result(
        extraction_confidence=0.5,
        validation_score=0.4,
        field_confidence={"invoice_number": 0.55, "currency": 0.45},
        error_category="amount_mismatch",
        fallback_triggered=True,
        fallback_succeeded=False,
        human_review_escalated=False,
        processing_latency_ms=30.0,
    )

    aggregate = tracker.aggregate_metrics()
    rolling = tracker.rolling_metrics()

    assert aggregate["processed_count"] == 3
    assert aggregate["average_extraction_confidence"] == pytest.approx(0.7, abs=1e-4)
    assert aggregate["average_validation_score"] == pytest.approx(0.6, abs=1e-4)
    assert aggregate["field_level_average_confidence"]["invoice_number"] == pytest.approx(0.75, abs=1e-4)
    assert aggregate["field_level_average_confidence"]["currency"] == pytest.approx(0.65, abs=1e-4)
    assert aggregate["error_rate_by_category_pct"]["currency_conflict"] == pytest.approx(33.33, abs=0.01)
    assert aggregate["error_rate_by_category_pct"]["amount_mismatch"] == pytest.approx(33.33, abs=0.01)
    assert aggregate["fallback_trigger_rate_pct"] == pytest.approx(66.67, abs=0.01)
    assert aggregate["fallback_success_rate_pct"] == pytest.approx(50.0, abs=0.01)
    assert aggregate["human_review_escalation_rate_pct"] == pytest.approx(33.33, abs=0.01)
    assert aggregate["latency_ms"]["avg"] == pytest.approx(20.0, abs=1e-3)
    assert aggregate["latency_ms"]["p95"] == pytest.approx(20.0, abs=1e-3)

    assert rolling["processed_count"] == 2
    assert rolling["average_extraction_confidence"] == pytest.approx(0.6, abs=1e-4)
    assert rolling["average_validation_score"] == pytest.approx(0.5, abs=1e-4)
    assert rolling["field_level_average_confidence"]["invoice_number"] == pytest.approx(0.65, abs=1e-4)
    assert rolling["error_rate_by_category_pct"]["currency_conflict"] == pytest.approx(50.0, abs=0.01)
    assert rolling["error_rate_by_category_pct"]["amount_mismatch"] == pytest.approx(50.0, abs=0.01)
    assert rolling["fallback_trigger_rate_pct"] == pytest.approx(100.0, abs=0.01)
    assert rolling["fallback_success_rate_pct"] == pytest.approx(50.0, abs=0.01)
    assert rolling["human_review_escalation_rate_pct"] == pytest.approx(50.0, abs=0.01)
    assert rolling["latency_ms"]["avg"] == pytest.approx(25.0, abs=1e-3)
    assert rolling["latency_ms"]["p95"] == pytest.approx(20.0, abs=1e-3)


@pytest.mark.parametrize(
    ("kwargs", "error_substring"),
    [
        (
            {
                "extraction_confidence": 1.2,
                "validation_score": 0.8,
                "field_confidence": {"invoice_number": 0.9},
                "error_category": None,
                "fallback_triggered": False,
                "fallback_succeeded": False,
                "human_review_escalated": False,
                "processing_latency_ms": 10.0,
            },
            "extraction_confidence must be between 0 and 1",
        ),
        (
            {
                "extraction_confidence": 0.8,
                "validation_score": 0.8,
                "field_confidence": {"invoice_number": -0.1},
                "error_category": None,
                "fallback_triggered": False,
                "fallback_succeeded": False,
                "human_review_escalated": False,
                "processing_latency_ms": 10.0,
            },
            "field_confidence\\[invoice_number\\] must be between 0 and 1",
        ),
        (
            {
                "extraction_confidence": 0.8,
                "validation_score": 0.8,
                "field_confidence": {"invoice_number": 0.9},
                "error_category": None,
                "fallback_triggered": False,
                "fallback_succeeded": True,
                "human_review_escalated": False,
                "processing_latency_ms": 10.0,
            },
            "fallback_succeeded cannot be true when fallback_triggered is false",
        ),
        (
            {
                "extraction_confidence": 0.8,
                "validation_score": 0.8,
                "field_confidence": {"invoice_number": 0.9},
                "error_category": None,
                "fallback_triggered": False,
                "fallback_succeeded": False,
                "human_review_escalated": False,
                "processing_latency_ms": -1.0,
            },
            "processing_latency_ms must be >= 0",
        ),
    ],
)
def test_observability_tracker_input_validation(
    kwargs: dict,
    error_substring: str,
) -> None:
    tracker = InvoiceObservabilityTracker(window_size=10)
    with pytest.raises(ValueError, match=error_substring):
        tracker.record_result(**kwargs)
