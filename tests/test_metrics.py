import numpy as np

from nn.metrics import (
    accuracy, precision, recall, f1_score, confusion_matrix, to_labels
)


# Binary example: TP = 2, FP = 1, FN = 1, TN = 2
Y_TRUE = [1, 1, 1, 0, 0, 0]
Y_PRED = [1, 1, 0, 0, 0, 1]


def test_confusion_matrix():

    matrix = confusion_matrix(Y_TRUE, Y_PRED)

    assert np.array_equal(matrix, [[2, 1], [1, 2]])


def test_binary_metrics():

    assert np.isclose(accuracy(Y_TRUE, Y_PRED), 4 / 6)
    assert np.isclose(precision(Y_TRUE, Y_PRED), 2 / 3)
    assert np.isclose(recall(Y_TRUE, Y_PRED), 2 / 3)
    assert np.isclose(f1_score(Y_TRUE, Y_PRED), 2 / 3)


def test_precision_recall_differ():
    # TP = 1, FP = 0, FN = 3 -> precision 1, recall 0.25, f1 0.4
    y_true = [1, 1, 1, 1, 0]
    y_pred = [1, 0, 0, 0, 0]

    assert np.isclose(precision(y_true, y_pred), 1.0)
    assert np.isclose(recall(y_true, y_pred), 0.25)
    assert np.isclose(f1_score(y_true, y_pred), 0.4)


def test_perfect_prediction():

    y = [0, 1, 1, 0, 1]

    assert accuracy(y, y) == 1.0
    assert precision(y, y) == 1.0
    assert recall(y, y) == 1.0
    assert f1_score(y, y) == 1.0


def test_no_positive_predictions_gives_zero_not_nan():

    y_true = [1, 1, 0]
    y_pred = [0, 0, 0]

    assert precision(y_true, y_pred) == 0.0
    assert recall(y_true, y_pred) == 0.0
    assert f1_score(y_true, y_pred) == 0.0


def test_multiclass_macro():

    y_true = [0, 1, 2, 2, 1, 0]
    y_pred = [0, 2, 2, 2, 1, 1]

    # per class precision: 1, 0.5, 2/3 -> recall: 0.5, 0.5, 1
    assert np.isclose(accuracy(y_true, y_pred), 4 / 6)
    assert np.isclose(precision(y_true, y_pred), (1 + 0.5 + 2 / 3) / 3)
    assert np.isclose(recall(y_true, y_pred), (0.5 + 0.5 + 1) / 3)

    f1_per_class = [2 / 3, 0.5, 0.8]
    assert np.isclose(f1_score(y_true, y_pred), np.mean(f1_per_class))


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
        lambda: precision([1, 0], [1, 0], average="weird"),
    ):
        try:
            bad_call()
        except ValueError:
            continue

        raise AssertionError("expected ValueError")


if __name__ == "__main__":

    test_confusion_matrix()
    test_binary_metrics()
    test_precision_recall_differ()
    test_perfect_prediction()
    test_no_positive_predictions_gives_zero_not_nan()
    test_multiclass_macro()
    test_one_hot_and_column_inputs()
    test_invalid_inputs()

    print("All metrics tests passed!")