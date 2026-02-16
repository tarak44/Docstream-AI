"""Unit tests for deterministic confidence scoring utility."""

import pytest

from src.validation.confidence import (
    compute_confidence_scores,
    compute_field_level_confidence,
    orchestrate_llm_fallback,
)


def test_compute_confidence_scores_happy_path() -> None:
    scores = compute_confidence_scores(
        required_fields_total=6,
        required_fields_extracted=6,
        noise_penalty=0.05,
        conflict_penalty=0.2,
        arithmetic_valid=True,
        locale_valid=True,
        tolerance_penalty=0.05,
        currency_conflict_penalty=0.3,
        payment_penalty=0.05,
    )

    assert scores["extraction_score"] == pytest.approx(0.76, abs=1e-9)
    assert scores["validation_score"] == pytest.approx(0.63175, abs=1e-9)
    assert scores["final_confidence"] == pytest.approx(0.68305, abs=1e-9)


def test_compute_confidence_scores_zero_required_total_sets_extraction_to_zero() -> None:
    scores = compute_confidence_scores(
        required_fields_total=0,
        required_fields_extracted=0,
        noise_penalty=0.0,
        conflict_penalty=0.0,
        arithmetic_valid=True,
        locale_valid=True,
        tolerance_penalty=0.0,
        currency_conflict_penalty=0.0,
        payment_penalty=0.0,
    )

    assert scores["extraction_score"] == 0.0
    assert scores["validation_score"] == 1.0
    assert scores["final_confidence"] == pytest.approx(0.6, abs=1e-9)


@pytest.mark.parametrize(
    ("kwargs", "error_substring"),
    [
        (
            {
                "required_fields_total": 6,
                "required_fields_extracted": 7,
                "noise_penalty": 0.0,
                "conflict_penalty": 0.0,
                "arithmetic_valid": True,
                "locale_valid": True,
                "tolerance_penalty": 0.0,
                "currency_conflict_penalty": 0.0,
                "payment_penalty": 0.0,
            },
            "required_fields_extracted cannot exceed required_fields_total",
        ),
        (
            {
                "required_fields_total": -1,
                "required_fields_extracted": 0,
                "noise_penalty": 0.0,
                "conflict_penalty": 0.0,
                "arithmetic_valid": True,
                "locale_valid": True,
                "tolerance_penalty": 0.0,
                "currency_conflict_penalty": 0.0,
                "payment_penalty": 0.0,
            },
            "required_fields_total must be >= 0",
        ),
        (
            {
                "required_fields_total": 6,
                "required_fields_extracted": 6,
                "noise_penalty": 1.1,
                "conflict_penalty": 0.0,
                "arithmetic_valid": True,
                "locale_valid": True,
                "tolerance_penalty": 0.0,
                "currency_conflict_penalty": 0.0,
                "payment_penalty": 0.0,
            },
            "noise_penalty must be between 0 and 1",
        ),
        (
            {
                "required_fields_total": 6,
                "required_fields_extracted": 6,
                "noise_penalty": 0.0,
                "conflict_penalty": 0.0,
                "arithmetic_valid": "yes",
                "locale_valid": True,
                "tolerance_penalty": 0.0,
                "currency_conflict_penalty": 0.0,
                "payment_penalty": 0.0,
            },
            "arithmetic_valid must be a bool",
        ),
    ],
)
def test_compute_confidence_scores_invalid_inputs_raise_value_error(
    kwargs: dict,
    error_substring: str,
) -> None:
    with pytest.raises(ValueError, match=error_substring):
        compute_confidence_scores(**kwargs)


def test_compute_field_level_confidence_happy_path() -> None:
    scores = compute_field_level_confidence(
        {
            "invoice_number": {
                "pattern_score": 0.95,
                "context_score": 1.0,
                "noise_penalty": 0.0,
                "ambiguity_penalty": 0.1,
            },
            "currency": {
                "pattern_score": 0.95,
                "context_score": 0.9,
                "noise_penalty": 0.0,
                "ambiguity_penalty": 0.3,
            },
        }
    )

    assert scores["invoice_number"] == 0.855
    assert scores["currency"] == 0.598


@pytest.mark.parametrize(
    ("fields", "error_substring"),
    [
        (
            {
                "invoice_number": {
                    "pattern_score": 1.2,
                    "context_score": 1.0,
                    "noise_penalty": 0.0,
                    "ambiguity_penalty": 0.1,
                }
            },
            "invoice_number.pattern_score must be between 0 and 1",
        ),
        (
            {
                "invoice_number": {
                    "pattern_score": 0.95,
                    "context_score": 1.0,
                    "noise_penalty": 0.0,
                }
            },
            "invoice_number is missing required keys: ambiguity_penalty",
        ),
        (
            {
                "invoice_number": "invalid",
            },
            "invoice_number must map to a dictionary of scoring components",
        ),
        (
            {
                "": {
                    "pattern_score": 0.95,
                    "context_score": 1.0,
                    "noise_penalty": 0.0,
                    "ambiguity_penalty": 0.1,
                }
            },
            "field names must be non-empty strings",
        ),
    ],
)
def test_compute_field_level_confidence_invalid_inputs_raise_value_error(
    fields: dict,
    error_substring: str,
) -> None:
    with pytest.raises(ValueError, match=error_substring):
        compute_field_level_confidence(fields)


def test_orchestrate_llm_fallback_triggers_on_low_field_confidence() -> None:
    result = orchestrate_llm_fallback(
        field_confidence={"invoice_number": 0.95, "currency": 0.6},
        overall_confidence=0.9,
        validation_errors=[],
        critical_error_categories=["currency_symbol_code_mismatch"],
        required_field_threshold=0.8,
        overall_threshold=0.7,
    )

    assert result["trigger_fallback"] is True
    assert result["fields_to_retry"] == ["currency"]


def test_orchestrate_llm_fallback_triggers_on_overall_confidence() -> None:
    result = orchestrate_llm_fallback(
        field_confidence={"invoice_number": 0.95, "currency": 0.9},
        overall_confidence=0.6,
        validation_errors=[],
        critical_error_categories=["currency_symbol_code_mismatch"],
        required_field_threshold=0.8,
        overall_threshold=0.7,
    )

    assert result["trigger_fallback"] is True
    assert result["fields_to_retry"] == []


def test_orchestrate_llm_fallback_triggers_on_critical_validation_error() -> None:
    result = orchestrate_llm_fallback(
        field_confidence={"invoice_number": 0.95, "currency": 0.9},
        overall_confidence=0.9,
        validation_errors=["currency_symbol_code_mismatch"],
        critical_error_categories=["currency_symbol_code_mismatch"],
        required_field_threshold=0.8,
        overall_threshold=0.7,
    )

    assert result["trigger_fallback"] is True
    assert result["fields_to_retry"] == []


def test_orchestrate_llm_fallback_no_trigger_when_all_conditions_pass() -> None:
    result = orchestrate_llm_fallback(
        field_confidence={"invoice_number": 0.95, "currency": 0.9},
        overall_confidence=0.9,
        validation_errors=["non_critical_warning"],
        critical_error_categories=["currency_symbol_code_mismatch"],
        required_field_threshold=0.8,
        overall_threshold=0.7,
    )

    assert result["trigger_fallback"] is False
    assert result["fields_to_retry"] == []


@pytest.mark.parametrize(
    ("kwargs", "error_substring"),
    [
        (
            {
                "field_confidence": {"invoice_number": 1.2},
                "overall_confidence": 0.9,
                "validation_errors": [],
                "critical_error_categories": ["currency_symbol_code_mismatch"],
                "required_field_threshold": 0.8,
                "overall_threshold": 0.7,
            },
            "field_confidence\\[invoice_number\\] must be between 0 and 1",
        ),
        (
            {
                "field_confidence": {"invoice_number": 0.9},
                "overall_confidence": 1.1,
                "validation_errors": [],
                "critical_error_categories": ["currency_symbol_code_mismatch"],
                "required_field_threshold": 0.8,
                "overall_threshold": 0.7,
            },
            "overall_confidence must be between 0 and 1",
        ),
        (
            {
                "field_confidence": {"invoice_number": 0.9},
                "overall_confidence": 0.9,
                "validation_errors": [123],
                "critical_error_categories": ["currency_symbol_code_mismatch"],
                "required_field_threshold": 0.8,
                "overall_threshold": 0.7,
            },
            "validation_errors must contain only strings",
        ),
    ],
)
def test_orchestrate_llm_fallback_invalid_inputs_raise_value_error(
    kwargs: dict,
    error_substring: str,
) -> None:
    with pytest.raises(ValueError, match=error_substring):
        orchestrate_llm_fallback(**kwargs)
