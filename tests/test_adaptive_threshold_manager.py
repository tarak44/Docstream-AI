"""Unit tests for AdaptiveThresholdManager behavior."""

import pytest

from src.monitoring.adaptive_threshold import AdaptiveThresholdManager


def test_adaptive_threshold_manager_starts_with_base_thresholds() -> None:
    manager = AdaptiveThresholdManager(window_size=10)
    assert manager.get_current_thresholds() == {
        "required_field_threshold": 0.75,
        "overall_threshold": 0.65,
    }


def test_adaptive_threshold_manager_increases_when_human_correction_rate_high() -> None:
    manager = AdaptiveThresholdManager(window_size=10)

    for _ in range(5):
        manager.update_metrics(
            human_corrected=True,
            fallback_triggered=False,
            fallback_succeeded=False,
            confidence=0.8,
        )

    assert manager.get_current_thresholds() == {
        "required_field_threshold": 0.8,
        "overall_threshold": 0.7,
    }


def test_adaptive_threshold_manager_decreases_when_fallback_success_rate_high() -> None:
    manager = AdaptiveThresholdManager(window_size=10)

    for _ in range(5):
        manager.update_metrics(
            human_corrected=False,
            fallback_triggered=True,
            fallback_succeeded=True,
            confidence=0.8,
        )

    assert manager.get_current_thresholds() == {
        "required_field_threshold": 0.72,
        "overall_threshold": 0.62,
    }


def test_adaptive_threshold_manager_combines_adjustments() -> None:
    manager = AdaptiveThresholdManager(window_size=10)

    manager.update_metrics(
        human_corrected=True,
        fallback_triggered=True,
        fallback_succeeded=True,
        confidence=0.8,
    )

    assert manager.get_current_thresholds() == {
        "required_field_threshold": 0.77,
        "overall_threshold": 0.67,
    }


def test_adaptive_threshold_manager_rolling_window_is_applied() -> None:
    manager = AdaptiveThresholdManager(window_size=3)

    manager.update_metrics(
        human_corrected=True,
        fallback_triggered=False,
        fallback_succeeded=False,
        confidence=0.8,
    )
    manager.update_metrics(
        human_corrected=True,
        fallback_triggered=False,
        fallback_succeeded=False,
        confidence=0.8,
    )
    manager.update_metrics(
        human_corrected=True,
        fallback_triggered=False,
        fallback_succeeded=False,
        confidence=0.8,
    )
    assert manager.get_current_thresholds() == {
        "required_field_threshold": 0.8,
        "overall_threshold": 0.7,
    }

    # Oldest corrected event is evicted; rolling set becomes mostly non-corrected.
    manager.update_metrics(
        human_corrected=False,
        fallback_triggered=False,
        fallback_succeeded=False,
        confidence=0.8,
    )
    manager.update_metrics(
        human_corrected=False,
        fallback_triggered=False,
        fallback_succeeded=False,
        confidence=0.8,
    )
    manager.update_metrics(
        human_corrected=False,
        fallback_triggered=False,
        fallback_succeeded=False,
        confidence=0.8,
    )

    assert manager.get_current_thresholds() == {
        "required_field_threshold": 0.75,
        "overall_threshold": 0.65,
    }


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        (
            {
                "human_corrected": False,
                "fallback_triggered": False,
                "fallback_succeeded": True,
                "confidence": 0.8,
            },
            "fallback_succeeded cannot be true when fallback_triggered is false",
        ),
        (
            {
                "human_corrected": False,
                "fallback_triggered": False,
                "fallback_succeeded": False,
                "confidence": 1.2,
            },
            "confidence must be between 0 and 1",
        ),
    ],
)
def test_adaptive_threshold_manager_input_validation(kwargs: dict, message: str) -> None:
    manager = AdaptiveThresholdManager(window_size=10)
    with pytest.raises(ValueError, match=message):
        manager.update_metrics(**kwargs)
