"""Pipeline monitoring and summary metric utilities."""

from __future__ import annotations

from dataclasses import dataclass, field
from statistics import mean
from typing import Any

from src.extraction.schemas import DocumentResult, GroundTruthRecord


@dataclass
class MetricsCollector:
    """Collects runtime metrics and quality signals for processed documents."""

    processed: int = 0
    extraction_failures: int = 0
    validation_failures: int = 0
    latencies_ms: list[float] = field(default_factory=list)

    def log_document(self, result: DocumentResult) -> None:
        """Update counters for one processed document."""

        self.processed += 1
        self.latencies_ms.append(result.processing_ms)
        if result.error_category and result.error_category.startswith("extraction"):
            self.extraction_failures += 1
        if not result.validation.is_valid:
            self.validation_failures += 1

    def summary(self) -> dict[str, Any]:
        """Return aggregate metrics for operational monitoring."""

        success_count = self.processed - self.validation_failures
        success_rate = (success_count / self.processed) if self.processed else 0.0
        avg_latency = mean(self.latencies_ms) if self.latencies_ms else 0.0
        p95_latency = self._percentile(self.latencies_ms, 95)

        return {
            "processed": self.processed,
            "extraction_failures": self.extraction_failures,
            "validation_failures": self.validation_failures,
            "success_rate": round(success_rate, 4),
            "avg_latency_ms": round(avg_latency, 3),
            "p95_latency_ms": round(p95_latency, 3),
        }

    def field_accuracy(
        self,
        results: list[DocumentResult],
        ground_truth: dict[str, GroundTruthRecord],
    ) -> dict[str, float]:
        """Compute field-level extraction accuracy when ground truth exists."""

        counters: dict[str, dict[str, int]] = {}
        for result in results:
            truth = ground_truth.get(result.document_id)
            if not truth:
                continue
            pred = result.extracted.model_dump()
            for field, truth_value in truth.fields.items():
                counters.setdefault(field, {"correct": 0, "total": 0})
                counters[field]["total"] += 1
                if pred.get(field) == truth_value:
                    counters[field]["correct"] += 1

        return {
            field: round(values["correct"] / values["total"], 4)
            for field, values in counters.items()
            if values["total"]
        }

    @staticmethod
    def _percentile(values: list[float], percentile: int) -> float:
        """Compute percentile from a list of numeric values."""

        if not values:
            return 0.0
        sorted_vals = sorted(values)
        index = int((percentile / 100) * (len(sorted_vals) - 1))
        return sorted_vals[index]
