import numpy as np

from nn.metrics import accuracy, to_labels, confusion_counts, precision, recall, f1_score


def test_accuracy():
    # 4 of 6 predictions are correct
    assert np.isclose(accuracy([1, 1, 1, 0, 0, 0], [1, 1, 0, 0, 0, 1]), 4 / 6)


def test_perfect_and_worst_prediction():
    y = [0, 1, 1, 0, 1]

    assert accuracy(y, y) == 1.0
    assert accuracy(y, [1 - v for v in y]) == 0.0


def test_one_hot_and_column_inputs():
    one_hot_true = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    probabilities = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.5, 0.4, 0.1]])

    assert np.array_equal(to_labels(one_hot_true), [0, 1, 2])
    assert np.array_equal(to_labels(probabilities), [0, 1, 0])
    assert np.array_equal(to_labels(np.array([[1], [0], [1]])), [1, 0, 1])

    assert np.isclose(accuracy(one_hot_true, probabilities), 2 / 3)


def test_invalid_inputs():
    for bad_call in (
        lambda: accuracy([1, 0], [1]),
        lambda: accuracy([], []),
    ):
        try:
            bad_call()
        except ValueError:
            continue

        raise AssertionError("expected ValueError")


def test_confusion_counts():
    y_true = [1, 1, 1, 0, 0, 0, 0, 1]
    y_pred = [1, 0, 1, 0, 1, 0, 0, 0]

    # tp=2 (idx 0,2), fn=2 (idx 1,7), fp=1 (idx 4), tn=3 (idx 3,5,6)
    assert confusion_counts(y_true, y_pred) == (2, 1, 2, 3)


def test_precision_recall_f1():
    y_true = [1, 1, 1, 0, 0, 0, 0, 1]
    y_pred = [1, 0, 1, 0, 1, 0, 0, 0]

    assert np.isclose(precision(y_true, y_pred), 2 / 3)
    assert np.isclose(recall(y_true, y_pred), 2 / 4)
    assert np.isclose(f1_score(y_true, y_pred), 2 * (2 / 3) * (1 / 2) / ((2 / 3) + (1 / 2)))


def test_metrics_with_no_positive_predictions():
    # The model never predicts 1: precision is undefined -> 0.0, recall is 0.0
    y_true = [1, 0, 1, 0]
    y_pred = [0, 0, 0, 0]

    assert precision(y_true, y_pred) == 0.0
    assert recall(y_true, y_pred) == 0.0
    assert f1_score(y_true, y_pred) == 0.0


def test_precision_recall_invalid_inputs():
    for bad_call in (
        lambda: precision([1, 0], [1]),
        lambda: recall([], []),
    ):
        try:
            bad_call()
        except ValueError:
            continue

        raise AssertionError("expected ValueError")


if __name__ == "__main__":
    test_accuracy()
    test_perfect_and_worst_prediction()
    test_one_hot_and_column_inputs()
    test_invalid_inputs()
    test_confusion_counts()
    test_precision_recall_f1()
    test_metrics_with_no_positive_predictions()
    test_precision_recall_invalid_inputs()

    print("All metrics tests passed!")