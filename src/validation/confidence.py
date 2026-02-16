"""Deterministic confidence scoring helpers for invoice extraction."""

from __future__ import annotations

from collections.abc import Mapping


def compute_confidence_scores(
    *,
    required_fields_total: int,
    required_fields_extracted: int,
    noise_penalty: float,
    conflict_penalty: float,
    arithmetic_valid: bool,
    locale_valid: bool,
    tolerance_penalty: float,
    currency_conflict_penalty: float,
    payment_penalty: float,
) -> dict[str, float]:
    """Compute extraction, validation, and final confidence scores.

    Formulas:
    - E = (required_fields_extracted / required_fields_total) * (1-noise_penalty) * (1-conflict_penalty)
    - V = A * L * (1-tolerance_penalty) * (1-currency_conflict_penalty) * (1-payment_penalty)
    - F = 0.4 * E + 0.6 * V
    where A/L are binary indicators from arithmetic_valid/locale_valid.
    """

    _validate_non_negative_int("required_fields_total", required_fields_total)
    _validate_non_negative_int("required_fields_extracted", required_fields_extracted)
    if required_fields_extracted > required_fields_total:
        raise ValueError("required_fields_extracted cannot exceed required_fields_total")

    _validate_bool("arithmetic_valid", arithmetic_valid)
    _validate_bool("locale_valid", locale_valid)

    _validate_penalty("noise_penalty", noise_penalty)
    _validate_penalty("conflict_penalty", conflict_penalty)
    _validate_penalty("tolerance_penalty", tolerance_penalty)
    _validate_penalty("currency_conflict_penalty", currency_conflict_penalty)
    _validate_penalty("payment_penalty", payment_penalty)

    if required_fields_total == 0:
        extraction_score = 0.0
    else:
        extraction_score = (
            (required_fields_extracted / required_fields_total)
            * (1.0 - noise_penalty)
            * (1.0 - conflict_penalty)
        )
    extraction_score = _clamp_01(extraction_score)

    arithmetic_component = 1.0 if arithmetic_valid else 0.0
    locale_component = 1.0 if locale_valid else 0.0
    validation_score = (
        arithmetic_component
        * locale_component
        * (1.0 - tolerance_penalty)
        * (1.0 - currency_conflict_penalty)
        * (1.0 - payment_penalty)
    )
    validation_score = _clamp_01(validation_score)

    final_confidence = _clamp_01((0.4 * extraction_score) + (0.6 * validation_score))

    return {
        "extraction_score": extraction_score,
        "validation_score": validation_score,
        "final_confidence": final_confidence,
    }


def compute_field_level_confidence(
    fields: Mapping[str, Mapping[str, float]],
) -> dict[str, float]:
    """Compute per-field confidence using deterministic scoring components.

    Formula:
    FieldConfidence = pattern_score * context_score * (1-noise_penalty) * (1-ambiguity_penalty)

    All four component values must be within [0, 1], otherwise ValueError is raised.
    Results are clamped to [0, 1] and rounded to 3 decimal places.
    """

    if not isinstance(fields, Mapping):
        raise ValueError("fields must be a mapping of field names to scoring components")

    required_keys = ("pattern_score", "context_score", "noise_penalty", "ambiguity_penalty")
    confidences: dict[str, float] = {}

    for field_name, components in fields.items():
        if not isinstance(field_name, str) or not field_name:
            raise ValueError("field names must be non-empty strings")
        if not isinstance(components, Mapping):
            raise ValueError(f"{field_name} must map to a dictionary of scoring components")

        missing = [key for key in required_keys if key not in components]
        if missing:
            raise ValueError(f"{field_name} is missing required keys: {', '.join(missing)}")

        pattern_score = _validate_unit_interval_value(
            f"{field_name}.pattern_score",
            components["pattern_score"],
        )
        context_score = _validate_unit_interval_value(
            f"{field_name}.context_score",
            components["context_score"],
        )
        noise_penalty = _validate_unit_interval_value(
            f"{field_name}.noise_penalty",
            components["noise_penalty"],
        )
        ambiguity_penalty = _validate_unit_interval_value(
            f"{field_name}.ambiguity_penalty",
            components["ambiguity_penalty"],
        )

        confidence = (
            pattern_score
            * context_score
            * (1.0 - noise_penalty)
            * (1.0 - ambiguity_penalty)
        )
        confidences[field_name] = round(_clamp_01(confidence), 3)

    return confidences


def orchestrate_llm_fallback(
    *,
    field_confidence: dict[str, float],
    overall_confidence: float,
    validation_errors: list[str],
    critical_error_categories: list[str],
    required_field_threshold: float,
    overall_threshold: float,
) -> dict[str, object]:
    """Determine whether to trigger LLM fallback and which fields to retry.

    Fallback is triggered if any of the following conditions hold:
    - Any field confidence is below ``required_field_threshold``.
    - ``overall_confidence`` is below ``overall_threshold``.
    - Any validation error matches a value in ``critical_error_categories``.

    Returns:
    - ``trigger_fallback``: whether fallback should run.
    - ``fields_to_retry``: fields with confidence below required threshold.
    """

    if not isinstance(field_confidence, dict):
        raise ValueError("field_confidence must be a dict[str, float]")
    if not isinstance(validation_errors, list):
        raise ValueError("validation_errors must be a list[str]")
    if not isinstance(critical_error_categories, list):
        raise ValueError("critical_error_categories must be a list[str]")

    _validate_unit_interval_value("overall_confidence", overall_confidence)
    _validate_unit_interval_value("required_field_threshold", required_field_threshold)
    _validate_unit_interval_value("overall_threshold", overall_threshold)

    fields_to_retry: list[str] = []
    for field, confidence in field_confidence.items():
        if not isinstance(field, str) or not field:
            raise ValueError("field_confidence keys must be non-empty strings")
        numeric_confidence = _validate_unit_interval_value(f"field_confidence[{field}]", confidence)
        if numeric_confidence < required_field_threshold:
            fields_to_retry.append(field)

    for error in validation_errors:
        if not isinstance(error, str):
            raise ValueError("validation_errors must contain only strings")
    for category in critical_error_categories:
        if not isinstance(category, str) or not category:
            raise ValueError("critical_error_categories must contain non-empty strings")

    has_critical_error = any(error in set(critical_error_categories) for error in validation_errors)
    trigger_fallback = (
        bool(fields_to_retry)
        or (overall_confidence < overall_threshold)
        or has_critical_error
    )

    return {
        "trigger_fallback": trigger_fallback,
        "fields_to_retry": fields_to_retry,
    }


def _clamp_01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _validate_non_negative_int(name: str, value: int) -> None:
    if not isinstance(value, int):
        raise ValueError(f"{name} must be an int")
    if value < 0:
        raise ValueError(f"{name} must be >= 0")


def _validate_bool(name: str, value: bool) -> None:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool")


def _validate_penalty(name: str, value: float) -> None:
    _validate_unit_interval_value(name, value)


def _validate_unit_interval_value(name: str, value: float) -> float:
    if not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number between 0 and 1")
    numeric = float(value)
    if numeric < 0 or numeric > 1:
        raise ValueError(f"{name} must be between 0 and 1")
    return numeric
