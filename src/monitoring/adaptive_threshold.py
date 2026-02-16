"""Adaptive threshold management for fallback orchestration."""

from __future__ import annotations

from collections import deque
from typing import Any


class AdaptiveThresholdManager:
    """Manage confidence thresholds using rolling operational feedback."""

    def __init__(self, window_size: int = 200) -> None:
        """Initialize rolling window state and base threshold values."""

        if not isinstance(window_size, int) or window_size <= 0:
            raise ValueError("window_size must be a positive integer")

        self.window_size = window_size
        self.base_required_field_threshold = 0.75
        self.base_overall_threshold = 0.65
        self._min_threshold = 0.5
        self._max_threshold = 0.9

        self._required_field_threshold = self.base_required_field_threshold
        self._overall_threshold = self.base_overall_threshold

        self._events: deque[dict[str, Any]] = deque(maxlen=window_size)
        self._total_count = 0
        self._human_corrected_count = 0
        self._fallback_triggered_count = 0
        self._fallback_success_count = 0
        self._confidence_sum = 0.0

        self._human_correction_rate = 0.0
        self._fallback_success_rate = 0.0
        self._average_confidence = 0.0

    def update_metrics(
        self,
        *,
        human_corrected: bool,
        fallback_triggered: bool,
        fallback_succeeded: bool,
        confidence: float,
    ) -> None:
        """Record one result and recompute rolling metrics and adaptive thresholds."""

        if not isinstance(human_corrected, bool):
            raise ValueError("human_corrected must be a bool")
        if not isinstance(fallback_triggered, bool):
            raise ValueError("fallback_triggered must be a bool")
        if not isinstance(fallback_succeeded, bool):
            raise ValueError("fallback_succeeded must be a bool")
        if fallback_succeeded and not fallback_triggered:
            raise ValueError("fallback_succeeded cannot be true when fallback_triggered is false")
        if not isinstance(confidence, (int, float)):
            raise ValueError("confidence must be a number between 0 and 1")
        confidence_value = float(confidence)
        if confidence_value < 0.0 or confidence_value > 1.0:
            raise ValueError("confidence must be between 0 and 1")

        if len(self._events) == self.window_size:
            oldest = self._events.popleft()
            self._remove_event(oldest)

        event = {
            "human_corrected": human_corrected,
            "fallback_triggered": fallback_triggered,
            "fallback_succeeded": fallback_succeeded,
            "confidence": confidence_value,
        }
        self._events.append(event)
        self._add_event(event)
        self._recompute_metrics()
        self._recompute_thresholds()

    def get_current_thresholds(self) -> dict[str, float]:
        """Return the currently active thresholds."""

        return {
            "required_field_threshold": round(self._required_field_threshold, 3),
            "overall_threshold": round(self._overall_threshold, 3),
        }

    def _add_event(self, event: dict[str, Any]) -> None:
        """Increment aggregate counters for one rolling-window event."""

        self._total_count += 1
        self._confidence_sum += float(event["confidence"])
        if event["human_corrected"]:
            self._human_corrected_count += 1
        if event["fallback_triggered"]:
            self._fallback_triggered_count += 1
            if event["fallback_succeeded"]:
                self._fallback_success_count += 1

    def _remove_event(self, event: dict[str, Any]) -> None:
        """Decrement aggregate counters for one evicted event."""

        self._total_count -= 1
        self._confidence_sum -= float(event["confidence"])
        if event["human_corrected"]:
            self._human_corrected_count -= 1
        if event["fallback_triggered"]:
            self._fallback_triggered_count -= 1
            if event["fallback_succeeded"]:
                self._fallback_success_count -= 1

    def _recompute_metrics(self) -> None:
        """Recompute rolling metric values from aggregate counters."""

        if self._total_count <= 0:
            self._human_correction_rate = 0.0
            self._average_confidence = 0.0
        else:
            self._human_correction_rate = self._human_corrected_count / self._total_count
            self._average_confidence = self._confidence_sum / self._total_count

        if self._fallback_triggered_count <= 0:
            self._fallback_success_rate = 0.0
        else:
            self._fallback_success_rate = self._fallback_success_count / self._fallback_triggered_count

    def _recompute_thresholds(self) -> None:
        """Apply deterministic adaptation rules to thresholds."""

        required = self.base_required_field_threshold
        overall = self.base_overall_threshold

        if self._human_correction_rate > 0.15:
            required += 0.05
            overall += 0.05

        if self._fallback_success_rate > 0.90:
            required -= 0.03
            overall -= 0.03

        self._required_field_threshold = self._clamp(required)
        self._overall_threshold = self._clamp(overall)

    def _clamp(self, value: float) -> float:
        """Clamp threshold values into allowed operating bounds."""

        return max(self._min_threshold, min(self._max_threshold, value))
