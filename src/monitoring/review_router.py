"""Human-in-the-loop routing logic for invoice review decisions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence


class ReviewRouter:
    """Route extracted documents to human review using deterministic rules."""

    def __init__(
        self,
        *,
        required_fields: Sequence[str] | None = None,
        required_field_threshold: float = 0.6,
        overall_threshold: float = 0.6,
    ) -> None:
        """Initialize router thresholds and required-field set."""

        self.required_field_threshold = self._validate_unit_interval(
            "required_field_threshold",
            required_field_threshold,
        )
        self.overall_threshold = self._validate_unit_interval(
            "overall_threshold",
            overall_threshold,
        )

        default_required = (
            "vendor_name",
            "invoice_number",
            "date",
            "subtotal",
            "total",
            "currency",
        )
        source_required = required_fields if required_fields is not None else default_required
        normalized_required: list[str] = []
        for field in source_required:
            if not isinstance(field, str) or not field.strip():
                raise ValueError("required_fields must contain non-empty strings")
            normalized_required.append(field.strip())
        self.required_fields = tuple(normalized_required)

    def route(
        self,
        *,
        overall_confidence: float,
        field_confidence: dict[str, float],
        validation_errors: list[str],
        critical_error_categories: list[str],
    ) -> dict[str, object]:
        """Evaluate routing decision and priority for human review."""

        overall = self._validate_unit_interval("overall_confidence", overall_confidence)
        field_scores = self._validate_field_confidence(field_confidence)
        errors = self._validate_string_list("validation_errors", validation_errors)
        critical_set = set(self._validate_string_list("critical_error_categories", critical_error_categories))

        reasons: list[str] = []
        if overall < self.overall_threshold:
            reasons.append("overall_confidence_below_threshold")

        for field in self.required_fields:
            if field not in field_scores:
                reasons.append(f"required_field_missing_confidence:{field}")
                continue
            if field_scores[field] < self.required_field_threshold:
                reasons.append(f"low_required_field_confidence:{field}")

        critical_hits: list[str] = []
        for error in errors:
            if error in critical_set:
                critical_hits.append(error)
        for error in critical_hits:
            reasons.append(f"critical_validation_error:{error}")

        route_to_review = bool(reasons)
        priority = self._resolve_priority(errors, route_to_review)
        return {
            "route_to_review": route_to_review,
            "priority": priority,
            "reasons": reasons,
        }

    @staticmethod
    def _resolve_priority(validation_errors: list[str], route_to_review: bool) -> str:
        """Resolve review priority based on validation error categories."""

        if not route_to_review:
            return "low"
        if any(
            error in {
                "currency_conflict",
                "currency_symbol_code_mismatch",
                "amount_mismatch",
                "total_mismatch_subtotal_plus_tax",
            }
            for error in validation_errors
        ):
            return "high"
        if any(error.startswith("missing_required_field") for error in validation_errors):
            return "medium"
        if "minor_rounding_difference_detected" in validation_errors:
            return "low"
        return "medium"

    @staticmethod
    def _validate_field_confidence(field_confidence: Mapping[str, float]) -> dict[str, float]:
        """Validate field confidence mapping and normalize numeric values."""

        if not isinstance(field_confidence, Mapping):
            raise ValueError("field_confidence must be a mapping of field names to confidence values")
        normalized: dict[str, float] = {}
        for field, confidence in field_confidence.items():
            if not isinstance(field, str) or not field.strip():
                raise ValueError("field_confidence keys must be non-empty strings")
            normalized[field] = ReviewRouter._validate_unit_interval(
                f"field_confidence[{field}]",
                confidence,
            )
        return normalized

    @staticmethod
    def _validate_string_list(name: str, values: Sequence[str]) -> list[str]:
        """Validate that values is a list-like collection of non-empty strings."""

        if not isinstance(values, list):
            raise ValueError(f"{name} must be a list[str]")
        normalized: list[str] = []
        for value in values:
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must contain non-empty strings")
            normalized.append(value.strip())
        return normalized

    @staticmethod
    def _validate_unit_interval(name: str, value: float) -> float:
        """Validate numeric score is within the closed unit interval [0, 1]."""

        if not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a number between 0 and 1")
        numeric = float(value)
        if numeric < 0.0 or numeric > 1.0:
            raise ValueError(f"{name} must be between 0 and 1")
        return numeric
