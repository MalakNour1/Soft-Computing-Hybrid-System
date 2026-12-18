import numpy as np


def to_labels(y):
    """Convert targets/predictions into a 1D array of integer class labels.

    Accepted shapes:
      (n,)    -> already labels
      (n, 1)  -> flattened to labels
      (n, k)  -> one-hot / probabilities, k > 1 -> argmax per row
    """
    y = np.asarray(y)

    if y.ndim == 2:
        if y.shape[1] == 1:
            y = y.ravel()
        else:
            y = np.argmax(y, axis=1)

    return y.astype(int)


def _check(y_true, y_pred):
    y_true = to_labels(y_true)
    y_pred = to_labels(y_pred)

    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same number of samples.")

    if y_true.size == 0:
        raise ValueError("Inputs cannot be empty.")

    return y_true, y_pred


def confusion_matrix(y_true, y_pred, num_classes=None):
    """matrix[i, j] = number of samples with true class i predicted as class j."""
    y_true, y_pred = _check(y_true, y_pred)

    if num_classes is None:
        num_classes = int(max(y_true.max(), y_pred.max())) + 1

    matrix = np.zeros((num_classes, num_classes), dtype=int)

    for t, p in zip(y_true, y_pred):
        matrix[t, p] += 1

    return matrix


def accuracy(y_true, y_pred):
    y_true, y_pred = _check(y_true, y_pred)
    return float(np.mean(y_true == y_pred))


def _safe_divide(numerator, denominator):
    # Return 0 instead of NaN when the denominator is 0
    numerator = np.asarray(numerator, dtype=float)
    denominator = np.asarray(denominator, dtype=float)

    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator),
        where=denominator != 0
    )


def _per_class_scores(y_true, y_pred):
    """Return precision, recall, f1 for every class (arrays of length k)."""
    matrix = confusion_matrix(y_true, y_pred)

    tp = np.diag(matrix).astype(float)
    predicted = matrix.sum(axis=0)   # TP + FP for each class
    actual = matrix.sum(axis=1)      # TP + FN for each class

    prec = _safe_divide(tp, predicted)
    rec = _safe_divide(tp, actual)
    f1 = _safe_divide(2 * prec * rec, prec + rec)

    return prec, rec, f1


def _resolve_average(y_true, y_pred, average):
    if average not in ("auto", "binary", "macro"):
        raise ValueError("average must be 'auto', 'binary' or 'macro'.")

    if average == "auto":
        classes = np.union1d(y_true, y_pred)
        average = "binary" if np.all(np.isin(classes, [0, 1])) else "macro"

    return average


def _score(y_true, y_pred, average, index):
    y_true, y_pred = _check(y_true, y_pred)
    average = _resolve_average(y_true, y_pred, average)

    scores = _per_class_scores(y_true, y_pred)[index]

    if average == "binary":
        if len(scores) < 2:
            # Only class 0 appeared, so the positive class has no samples
            return 0.0
        return float(scores[1])      # class 1 is the positive class

    return float(np.mean(scores))    # macro: average over classes


def precision(y_true, y_pred, average="auto"):
    """TP / (TP + FP). 'binary' = positive class 1, 'macro' = mean over classes."""
    return _score(y_true, y_pred, average, 0)


def recall(y_true, y_pred, average="auto"):
    """TP / (TP + FN)."""
    return _score(y_true, y_pred, average, 1)


def f1_score(y_true, y_pred, average="auto"):
    """2 * precision * recall / (precision + recall)."""
    return _score(y_true, y_pred, average, 2)