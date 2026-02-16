"""Unit tests for Human-in-the-Loop review routing."""

import pytest

from src.monitoring.review_router import ReviewRouter


def test_review_router_auto_approves_when_all_rules_pass() -> None:
    router = ReviewRouter()
    result = router.route(
        overall_confidence=0.95,
        field_confidence={
            "vendor_name": 0.9,
            "invoice_number": 0.95,
            "date": 0.92,
            "subtotal": 0.91,
            "total": 0.93,
            "currency": 0.9,
        },
        validation_errors=[],
        critical_error_categories=["currency_conflict", "amount_mismatch"],
    )

    assert result["route_to_review"] is False
    assert result["priority"] == "low"
    assert result["reasons"] == []


def test_review_router_routes_on_low_overall_confidence() -> None:
    router = ReviewRouter()
    result = router.route(
        overall_confidence=0.55,
        field_confidence={
            "vendor_name": 0.9,
            "invoice_number": 0.95,
            "date": 0.92,
            "subtotal": 0.91,
            "total": 0.93,
            "currency": 0.9,
        },
        validation_errors=[],
        critical_error_categories=["currency_conflict", "amount_mismatch"],
    )

    assert result["route_to_review"] is True
    assert result["priority"] == "medium"
    assert "overall_confidence_below_threshold" in result["reasons"]


def test_review_router_routes_on_low_required_field_confidence() -> None:
    router = ReviewRouter()
    result = router.route(
        overall_confidence=0.9,
        field_confidence={
            "vendor_name": 0.9,
            "invoice_number": 0.55,
            "date": 0.92,
            "subtotal": 0.91,
            "total": 0.93,
            "currency": 0.9,
        },
        validation_errors=[],
        critical_error_categories=["currency_conflict", "amount_mismatch"],
    )

    assert result["route_to_review"] is True
    assert result["priority"] == "medium"
    assert "low_required_field_confidence:invoice_number" in result["reasons"]


def test_review_router_routes_high_priority_for_currency_conflict() -> None:
    router = ReviewRouter()
    result = router.route(
        overall_confidence=0.9,
        field_confidence={
            "vendor_name": 0.9,
            "invoice_number": 0.95,
            "date": 0.92,
            "subtotal": 0.91,
            "total": 0.93,
            "currency": 0.9,
        },
        validation_errors=["currency_conflict"],
        critical_error_categories=["currency_conflict", "amount_mismatch"],
    )

    assert result["route_to_review"] is True
    assert result["priority"] == "high"
    assert "critical_validation_error:currency_conflict" in result["reasons"]


def test_review_router_routes_high_priority_for_validator_error_names() -> None:
    router = ReviewRouter()
    result = router.route(
        overall_confidence=0.55,
        field_confidence={
            "vendor_name": 0.9,
            "invoice_number": 0.95,
            "date": 0.92,
            "subtotal": 0.91,
            "total": 0.93,
            "currency": 0.9,
        },
        validation_errors=[
            "currency_symbol_code_mismatch",
            "total_mismatch_subtotal_plus_tax",
        ],
        critical_error_categories=["currency_symbol_code_mismatch"],
    )

    assert result["route_to_review"] is True
    assert result["priority"] == "high"


def test_review_router_routes_medium_priority_for_missing_required_field_error() -> None:
    router = ReviewRouter()
    result = router.route(
        overall_confidence=0.9,
        field_confidence={
            "vendor_name": 0.9,
            "invoice_number": 0.95,
            "date": 0.92,
            "subtotal": 0.91,
            "total": 0.93,
            "currency": 0.9,
        },
        validation_errors=["missing_required_field:currency"],
        critical_error_categories=["currency_conflict", "amount_mismatch"],
    )

    assert result["route_to_review"] is False
    # Rule mapping still categorizes this class as medium once routed.
    routed = router.route(
        overall_confidence=0.55,
        field_confidence={
            "vendor_name": 0.9,
            "invoice_number": 0.95,
            "date": 0.92,
            "subtotal": 0.91,
            "total": 0.93,
            "currency": 0.9,
        },
        validation_errors=["missing_required_field:currency"],
        critical_error_categories=["currency_conflict", "amount_mismatch"],
    )
    assert routed["priority"] == "medium"


def test_review_router_low_priority_for_minor_rounding_difference() -> None:
    router = ReviewRouter()
    result = router.route(
        overall_confidence=0.55,
        field_confidence={
            "vendor_name": 0.9,
            "invoice_number": 0.95,
            "date": 0.92,
            "subtotal": 0.91,
            "total": 0.93,
            "currency": 0.9,
        },
        validation_errors=["minor_rounding_difference_detected"],
        critical_error_categories=["currency_conflict", "amount_mismatch"],
    )

    assert result["route_to_review"] is True
    assert result["priority"] == "low"


@pytest.mark.parametrize(
    ("kwargs", "error_substring"),
    [
        (
            {
                "overall_confidence": 1.2,
                "field_confidence": {"invoice_number": 0.9},
                "validation_errors": [],
                "critical_error_categories": ["currency_conflict"],
            },
            "overall_confidence must be between 0 and 1",
        ),
        (
            {
                "overall_confidence": 0.9,
                "field_confidence": {"invoice_number": -0.1},
                "validation_errors": [],
                "critical_error_categories": ["currency_conflict"],
            },
            "field_confidence\\[invoice_number\\] must be between 0 and 1",
        ),
        (
            {
                "overall_confidence": 0.9,
                "field_confidence": {"invoice_number": 0.9},
                "validation_errors": [123],
                "critical_error_categories": ["currency_conflict"],
            },
            "validation_errors must contain non-empty strings",
        ),
        (
            {
                "overall_confidence": 0.9,
                "field_confidence": {"invoice_number": 0.9},
                "validation_errors": [],
                "critical_error_categories": [""],
            },
            "critical_error_categories must contain non-empty strings",
        ),
    ],
)
def test_review_router_input_validation(kwargs: dict, error_substring: str) -> None:
    router = ReviewRouter()
    with pytest.raises(ValueError, match=error_substring):
        router.route(**kwargs)
