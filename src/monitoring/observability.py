"""Observability and monitoring utilities for invoice extraction pipelines."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from collections.abc import Mapping
from typing import Any


class InvoiceObservabilityTracker:
    """Accumulate rolling and aggregate operational metrics for invoice processing.

    The tracker maintains:
    - rolling-window metrics over the last ``window_size`` results
    - aggregate metrics over all results recorded since initialization
    """

    def __init__(self, window_size: int = 1000) -> None:
        """Initialize tracker state and rolling-window capacity."""

        if not isinstance(window_size, int) or window_size <= 0:
            raise ValueError("window_size must be a positive integer")

        self.window_size = window_size
        self._window: deque[dict[str, Any]] = deque(maxlen=window_size)

        self._total_count = 0
        self._extraction_conf_sum = 0.0
        self._extraction_conf_count = 0
        self._validation_score_sum = 0.0
        self._validation_score_count = 0
        self._field_conf_sum: defaultdict[str, float] = defaultdict(float)
        self._field_conf_count: defaultdict[str, int] = defaultdict(int)
        self._error_counts: Counter[str] = Counter()
        self._fallback_triggered_count = 0
        self._fallback_success_count = 0
        self._human_review_escalation_count = 0
        self._latency_sum_ms = 0.0
        self._latencies_ms: list[float] = []

    def record_result(
        self,
        *,
        extraction_confidence: float | None,
        validation_score: float | None,
        field_confidence: Mapping[str, float] | None,
        error_category: str | None,
        fallback_triggered: bool,
        fallback_succeeded: bool = False,
        human_review_escalated: bool = False,
        processing_latency_ms: float = 0.0,
    ) -> None:
        """Record one processed invoice result into rolling and aggregate metrics."""

        if extraction_confidence is not None:
            extraction_confidence = self._validate_unit_interval("extraction_confidence", extraction_confidence)
        if validation_score is not None:
            validation_score = self._validate_unit_interval("validation_score", validation_score)

        normalized_field_conf: dict[str, float] = {}
        if field_confidence is not None:
            if not isinstance(field_confidence, Mapping):
                raise ValueError("field_confidence must be a mapping of field names to confidence values")
            for field, score in field_confidence.items():
                if not isinstance(field, str) or not field:
                    raise ValueError("field_confidence keys must be non-empty strings")
                normalized_field_conf[field] = self._validate_unit_interval(
                    f"field_confidence[{field}]",
                    score,
                )

        if not isinstance(fallback_triggered, bool):
            raise ValueError("fallback_triggered must be a bool")
        if not isinstance(fallback_succeeded, bool):
            raise ValueError("fallback_succeeded must be a bool")
        if fallback_succeeded and not fallback_triggered:
            raise ValueError("fallback_succeeded cannot be true when fallback_triggered is false")
        if not isinstance(human_review_escalated, bool):
            raise ValueError("human_review_escalated must be a bool")
        if error_category is not None and (not isinstance(error_category, str) or not error_category.strip()):
            raise ValueError("error_category must be None or a non-empty string")

        if not isinstance(processing_latency_ms, (int, float)):
            raise ValueError("processing_latency_ms must be a number")
        latency_ms = float(processing_latency_ms)
        if latency_ms < 0:
            raise ValueError("processing_latency_ms must be >= 0")

        event = {
            "extraction_confidence": extraction_confidence,
            "validation_score": validation_score,
            "field_confidence": normalized_field_conf,
            "error_category": error_category,
            "fallback_triggered": fallback_triggered,
            "fallback_succeeded": fallback_succeeded,
            "human_review_escalated": human_review_escalated,
            "processing_latency_ms": latency_ms,
        }
        self._window.append(event)

        self._total_count += 1
        if extraction_confidence is not None:
            self._extraction_conf_sum += extraction_confidence
            self._extraction_conf_count += 1
        if validation_score is not None:
            self._validation_score_sum += validation_score
            self._validation_score_count += 1
        for field, score in normalized_field_conf.items():
            self._field_conf_sum[field] += score
            self._field_conf_count[field] += 1
        if error_category:
            self._error_counts[error_category] += 1
        if fallback_triggered:
            self._fallback_triggered_count += 1
            if fallback_succeeded:
                self._fallback_success_count += 1
        if human_review_escalated:
            self._human_review_escalation_count += 1

        self._latency_sum_ms += latency_ms
        self._latencies_ms.append(latency_ms)

    def rolling_metrics(self) -> dict[str, Any]:
        """Compute metrics over the rolling window (last N results)."""

        return self._compute_window_metrics(list(self._window))

    def aggregate_metrics(self) -> dict[str, Any]:
        """Compute aggregate metrics over all recorded results."""

        total = self._total_count
        avg_extraction_conf = (
            self._extraction_conf_sum / self._extraction_conf_count
            if self._extraction_conf_count
            else 0.0
        )
        avg_validation_score = (
            self._validation_score_sum / self._validation_score_count
            if self._validation_score_count
            else 0.0
        )
        field_level_average_confidence = {
            field: round(self._field_conf_sum[field] / self._field_conf_count[field], 4)
            for field in sorted(self._field_conf_sum)
            if self._field_conf_count[field] > 0
        }
        error_rate_by_category = {
            category: self._rate_percent(count, total)
            for category, count in sorted(self._error_counts.items())
        }
        avg_latency = (self._latency_sum_ms / total) if total else 0.0
        p95_latency = self._percentile(self._latencies_ms, 95.0)

        return {
            "window_size": self.window_size,
            "processed_count": total,
            "average_extraction_confidence": round(avg_extraction_conf, 4),
            "average_validation_score": round(avg_validation_score, 4),
            "field_level_average_confidence": field_level_average_confidence,
            "error_rate_by_category_pct": error_rate_by_category,
            "fallback_trigger_rate_pct": self._rate_percent(self._fallback_triggered_count, total),
            "fallback_success_rate_pct": self._rate_percent(
                self._fallback_success_count,
                self._fallback_triggered_count,
            ),
            "human_review_escalation_rate_pct": self._rate_percent(
                self._human_review_escalation_count,
                total,
            ),
            "latency_ms": {
                "avg": round(avg_latency, 3),
                "p95": round(p95_latency, 3),
            },
            "counts": {
                "fallback_triggered": self._fallback_triggered_count,
                "fallback_success": self._fallback_success_count,
                "human_review_escalated": self._human_review_escalation_count,
                "errors_by_category": dict(self._error_counts),
            },
        }

    def _compute_window_metrics(self, events: list[dict[str, Any]]) -> dict[str, Any]:
        """Compute all required metrics for an arbitrary event subset."""

        total = len(events)

        extraction_scores = [e["extraction_confidence"] for e in events if e["extraction_confidence"] is not None]
        validation_scores = [e["validation_score"] for e in events if e["validation_score"] is not None]
        avg_extraction_conf = (sum(extraction_scores) / len(extraction_scores)) if extraction_scores else 0.0
        avg_validation_score = (sum(validation_scores) / len(validation_scores)) if validation_scores else 0.0

        field_sum: defaultdict[str, float] = defaultdict(float)
        field_count: defaultdict[str, int] = defaultdict(int)
        error_counts: Counter[str] = Counter()
        fallback_triggered_count = 0
        fallback_success_count = 0
        human_escalation_count = 0
        latencies_ms: list[float] = []

        for event in events:
            for field, score in event["field_confidence"].items():
                field_sum[field] += score
                field_count[field] += 1
            category = event["error_category"]
            if category:
                error_counts[category] += 1
            if event["fallback_triggered"]:
                fallback_triggered_count += 1
                if event["fallback_succeeded"]:
                    fallback_success_count += 1
            if event["human_review_escalated"]:
                human_escalation_count += 1
            latencies_ms.append(event["processing_latency_ms"])

        field_level_average_confidence = {
            field: round(field_sum[field] / field_count[field], 4)
            for field in sorted(field_sum)
            if field_count[field] > 0
        }
        error_rate_by_category = {
            category: self._rate_percent(count, total)
            for category, count in sorted(error_counts.items())
        }
        avg_latency = (sum(latencies_ms) / total) if total else 0.0
        p95_latency = self._percentile(latencies_ms, 95.0)

        return {
            "window_size": self.window_size,
            "processed_count": total,
            "average_extraction_confidence": round(avg_extraction_conf, 4),
            "average_validation_score": round(avg_validation_score, 4),
            "field_level_average_confidence": field_level_average_confidence,
            "error_rate_by_category_pct": error_rate_by_category,
            "fallback_trigger_rate_pct": self._rate_percent(fallback_triggered_count, total),
            "fallback_success_rate_pct": self._rate_percent(
                fallback_success_count,
                fallback_triggered_count,
            ),
            "human_review_escalation_rate_pct": self._rate_percent(human_escalation_count, total),
            "latency_ms": {
                "avg": round(avg_latency, 3),
                "p95": round(p95_latency, 3),
            },
            "counts": {
                "fallback_triggered": fallback_triggered_count,
                "fallback_success": fallback_success_count,
                "human_review_escalated": human_escalation_count,
                "errors_by_category": dict(error_counts),
            },
        }

    @staticmethod
    def _validate_unit_interval(name: str, value: float) -> float:
        """Validate that a metric value is a float within [0, 1]."""

        if not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a number between 0 and 1")
        normalized = float(value)
        if normalized < 0.0 or normalized > 1.0:
            raise ValueError(f"{name} must be between 0 and 1")
        return normalized

    @staticmethod
    def _rate_percent(numerator: int, denominator: int) -> float:
        """Compute a percentage rate rounded to two decimals."""

        if denominator <= 0:
            return 0.0
        return round((numerator / denominator) * 100.0, 2)

    @staticmethod
    def _percentile(values: list[float], percentile: float) -> float:
        """Compute percentile using nearest-rank over a numeric list."""

        if not values:
            return 0.0
        sorted_values = sorted(values)
        if len(sorted_values) == 1:
            return sorted_values[0]
        rank = int((percentile / 100.0) * (len(sorted_values) - 1))
        return sorted_values[rank]
