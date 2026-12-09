
from dataset_doctor.fault_injection.benchmark import calculate_metrics


def test_perfect_detection():
    actual = {0, 1, 2}
    predicted = {0, 1, 2}

    result = calculate_metrics(actual, predicted)

    assert result["true_positive_count"] == 3
    assert result["false_positive_count"] == 0
    assert result["false_negative_count"] == 0
    assert result["precision"] == 1.0
    assert result["recall"] == 1.0
    assert result["f1_score"] == 1.0


def test_false_positive():
    actual = {0, 1}
    predicted = {0, 1, 5}

    result = calculate_metrics(actual, predicted)

    assert result["true_positive_count"] == 2
    assert result["false_positive_count"] == 1
    assert result["false_negative_count"] == 0
    assert abs(result["precision"] - (2 / 3)) < 1e-9
    assert result["recall"] == 1.0


def test_false_negative():
    actual = {0, 1, 2}
    predicted = {0, 1}

    result = calculate_metrics(actual, predicted)

    assert result["true_positive_count"] == 2
    assert result["false_positive_count"] == 0
    assert result["false_negative_count"] == 1
    assert result["precision"] == 1.0
    assert abs(result["recall"] - (2 / 3)) < 1e-9


def test_no_predictions():
    actual = {0, 1}
    predicted = set()

    result = calculate_metrics(actual, predicted)

    assert result["precision"] == 0.0
    assert result["recall"] == 0.0
    assert result["f1_score"] == 0.0


def test_no_actual_faults():
    actual = set()
    predicted = {5}

    result = calculate_metrics(actual, predicted)

    assert result["true_positive_count"] == 0
    assert result["false_positive_count"] == 1
    assert result["recall"] == 0.0
