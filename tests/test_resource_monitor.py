
import pytest

from dataset_doctor.analytics.resource_monitor import (
    get_cpu_time_seconds,
    get_peak_memory_mb,
    summarize_measurements,
)


def test_peak_memory_is_positive():
    result = get_peak_memory_mb()

    assert result > 0


def test_cpu_time_is_non_negative():
    result = get_cpu_time_seconds()

    assert result >= 0


def test_measurement_summary():
    result = summarize_measurements([1, 2, 3, 4, 5])

    assert result["median"] == 3
    assert result["mean"] == 3
    assert result["minimum"] == 1
    assert result["maximum"] == 5


def test_measurement_summary_with_repeated_values():
    result = summarize_measurements([2, 2, 4])

    assert result["median"] == 2
    assert result["mean"] == pytest.approx(8 / 3)


def test_empty_measurements_rejected():
    with pytest.raises(ValueError):
        summarize_measurements([])
