"""Active learning utilities for human-reviewed invoice extraction cases."""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Mapping
from datetime import datetime
import hashlib
import re
from typing import Any


class ActiveLearningManager:
    """Maintain rolling active-learning statistics from reviewed invoice cases."""

    def __init__(self, window_size: int = 1000) -> None:
        """Initialize active-learning state with a rolling window size."""

        if not isinstance(window_size, int) or window_size <= 0:
            raise ValueError("window_size must be a positive integer")

        self.window_size = window_size
        self._cases: deque[dict[str, Any]] = deque()

        self._field_total_counts: Counter[str] = Counter()
        self._field_correction_counts: Counter[str] = Counter()
        self._vendor_total_counts: Counter[str] = Counter()
        self._vendor_corrected_case_counts: Counter[str] = Counter()
        self._template_signature_counts: Counter[str] = Counter()

    def record_review_case(self, data: dict[str, Any]) -> None:
        """Record one reviewed case and update rolling aggregate statistics."""

        if not isinstance(data, dict):
            raise ValueError("data must be a dict")

        required_keys = (
            "raw_ocr_text",
            "extracted_fields",
            "corrected_fields",
            "field_confidence",
            "validation_errors",
            "vendor_name",
            "timestamp",
        )
        missing = [key for key in required_keys if key not in data]
        if missing:
            raise ValueError(f"data is missing required keys: {', '.join(missing)}")

        raw_ocr_text = self._validate_non_empty_string("raw_ocr_text", data["raw_ocr_text"])
        vendor_name = self._validate_non_empty_string("vendor_name", data["vendor_name"])
        timestamp = self._normalize_timestamp(data["timestamp"])
        extracted_fields = self._validate_mapping("extracted_fields", data["extracted_fields"])
        corrected_fields = self._validate_mapping("corrected_fields", data["corrected_fields"])
        field_confidence = self._validate_field_confidence(data["field_confidence"])
        validation_errors = self._validate_string_list("validation_errors", data["validation_errors"])

        compared_fields = set(extracted_fields).intersection(corrected_fields)
        corrected_field_names = {
            field
            for field in compared_fields
            if extracted_fields[field] != corrected_fields[field]
        }
        has_correction = bool(corrected_field_names)

        template_signature = self._compute_template_signature(raw_ocr_text)

        case = {
            "raw_ocr_text": raw_ocr_text,
            "extracted_fields": extracted_fields,
            "corrected_fields": corrected_fields,
            "field_confidence": field_confidence,
            "validation_errors": validation_errors,
            "vendor_name": vendor_name,
            "timestamp": timestamp,
            "template_signature": template_signature,
            "compared_fields": compared_fields,
            "corrected_field_names": corrected_field_names,
            "has_correction": has_correction,
        }

        if len(self._cases) >= self.window_size:
            old_case = self._cases.popleft()
            self._remove_case_stats(old_case)

        self._cases.append(case)
        self._add_case_stats(case)

    def get_field_error_rate(self, field_name: str) -> float:
        """Return correction rate for a field within the rolling window."""

        field = self._validate_non_empty_string("field_name", field_name)
        total = self._field_total_counts[field]
        if total == 0:
            return 0.0
        return round(self._field_correction_counts[field] / total, 4)

    def get_vendor_error_rate(self, vendor_name: str) -> float:
        """Return correction rate for a vendor within the rolling window."""

        vendor = self._validate_non_empty_string("vendor_name", vendor_name)
        total = self._vendor_total_counts[vendor]
        if total == 0:
            return 0.0
        return round(self._vendor_corrected_case_counts[vendor] / total, 4)

    def get_top_problematic_fields(self, n: int) -> list[str]:
        """Return the top N most frequently corrected field names."""

        if not isinstance(n, int) or n <= 0:
            raise ValueError("n must be a positive integer")

        ranked = sorted(
            self._field_correction_counts.items(),
            key=lambda item: (-item[1], item[0]),
        )
        return [field for field, count in ranked[:n] if count > 0]

    def get_template_signature_frequency(self) -> dict[str, int]:
        """Return template signature frequencies within the rolling window."""

        return dict(self._template_signature_counts)

    def _add_case_stats(self, case: dict[str, Any]) -> None:
        """Increment counters for one case."""

        vendor = case["vendor_name"]
        self._vendor_total_counts[vendor] += 1
        if case["has_correction"]:
            self._vendor_corrected_case_counts[vendor] += 1

        for field in case["compared_fields"]:
            self._field_total_counts[field] += 1
        for field in case["corrected_field_names"]:
            self._field_correction_counts[field] += 1

        self._template_signature_counts[case["template_signature"]] += 1

    def _remove_case_stats(self, case: dict[str, Any]) -> None:
        """Decrement counters for one evicted case from rolling window."""

        vendor = case["vendor_name"]
        self._vendor_total_counts[vendor] -= 1
        if self._vendor_total_counts[vendor] <= 0:
            del self._vendor_total_counts[vendor]

        if case["has_correction"]:
            self._vendor_corrected_case_counts[vendor] -= 1
            if self._vendor_corrected_case_counts[vendor] <= 0:
                self._vendor_corrected_case_counts.pop(vendor, None)

        for field in case["compared_fields"]:
            self._field_total_counts[field] -= 1
            if self._field_total_counts[field] <= 0:
                del self._field_total_counts[field]

        for field in case["corrected_field_names"]:
            self._field_correction_counts[field] -= 1
            if self._field_correction_counts[field] <= 0:
                self._field_correction_counts.pop(field, None)

        signature = case["template_signature"]
        self._template_signature_counts[signature] -= 1
        if self._template_signature_counts[signature] <= 0:
            del self._template_signature_counts[signature]

    @staticmethod
    def _compute_template_signature(raw_ocr_text: str) -> str:
        """Compute deterministic hash signature from OCR text layout pattern."""

        lines = [line.strip() for line in raw_ocr_text.splitlines() if line.strip()]
        layout_lines: list[str] = []
        for line in lines:
            masked = re.sub(r"[A-Za-z]", "A", line)
            masked = re.sub(r"\d", "9", masked)
            masked = re.sub(r"\s+", " ", masked)
            layout_lines.append(masked)
        layout_pattern = "\n".join(layout_lines)
        return hashlib.sha256(layout_pattern.encode("utf-8")).hexdigest()

    @staticmethod
    def _validate_non_empty_string(name: str, value: Any) -> str:
        """Validate and normalize non-empty string input."""

        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string")
        return value.strip()

    @staticmethod
    def _validate_mapping(name: str, value: Any) -> dict[str, Any]:
        """Validate mapping-like input and normalize keys to strings."""

        if not isinstance(value, Mapping):
            raise ValueError(f"{name} must be a mapping")
        normalized: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError(f"{name} keys must be non-empty strings")
            normalized[key.strip()] = item
        return normalized

    @staticmethod
    def _validate_field_confidence(value: Any) -> dict[str, float]:
        """Validate field confidence mapping with values in [0, 1]."""

        if not isinstance(value, Mapping):
            raise ValueError("field_confidence must be a mapping")
        normalized: dict[str, float] = {}
        for field, score in value.items():
            if not isinstance(field, str) or not field.strip():
                raise ValueError("field_confidence keys must be non-empty strings")
            if not isinstance(score, (int, float)):
                raise ValueError(f"field_confidence[{field}] must be a number between 0 and 1")
            numeric = float(score)
            if numeric < 0.0 or numeric > 1.0:
                raise ValueError(f"field_confidence[{field}] must be between 0 and 1")
            normalized[field.strip()] = numeric
        return normalized

    @staticmethod
    def _validate_string_list(name: str, value: Any) -> list[str]:
        """Validate list input containing only non-empty strings."""

        if not isinstance(value, list):
            raise ValueError(f"{name} must be a list[str]")
        normalized: list[str] = []
        for item in value:
            if not isinstance(item, str) or not item.strip():
                raise ValueError(f"{name} must contain non-empty strings")
            normalized.append(item.strip())
        return normalized

    @staticmethod
    def _normalize_timestamp(value: Any) -> str:
        """Normalize timestamp to ISO-8601 string representation."""

        if isinstance(value, datetime):
            return value.isoformat()
        if isinstance(value, str) and value.strip():
            return value.strip()
        raise ValueError("timestamp must be a datetime or non-empty ISO string")
