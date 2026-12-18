import numpy as np


def to_labels(y):
    """Convert targets/predictions into a 1D array of integer class labels.

    Accepted shapes:
      (n,)    -> already labels
      (n, 1)  -> flattened to labels
      (n, k)  -> one-hot / probabilities, k > 1 -> index of the largest value per row
    """
    y = np.asarray(y)

    if y.ndim == 2:
        if y.shape[1] == 1:
            y = y.ravel()
        else:
            y = np.argmax(y, axis=1)

    return y.astype(int)


def accuracy(y_true, y_pred):
    """Fraction of samples whose predicted class equals the true class."""
    y_true = to_labels(y_true)
    y_pred = to_labels(y_pred)

    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same number of samples.")

    if y_true.size == 0:
        raise ValueError("Inputs cannot be empty.")

    return float(np.mean(y_true == y_pred))


def confusion_counts(y_true, y_pred):
    """Binary confusion matrix counts (class 1 = positive, e.g. "reserved").

    Returns (tp, fp, fn, tn):
      tp: predicted 1 and really 1      fp: predicted 1 but really 0
      fn: predicted 0 but really 1      tn: predicted 0 and really 0
    """
    y_true = to_labels(y_true)
    y_pred = to_labels(y_pred)

    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same number of samples.")

    if y_true.size == 0:
        raise ValueError("Inputs cannot be empty.")

    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))

    return tp, fp, fn, tn


def precision(y_true, y_pred):
    """Of the customers we predicted would reserve, how many really did: tp / (tp + fp)."""
    tp, fp, fn, tn = confusion_counts(y_true, y_pred)

    return tp / (tp + fp) if (tp + fp) > 0 else 0.0


def recall(y_true, y_pred):
    """Of the customers who really reserved, how many we found: tp / (tp + fn)."""
    tp, fp, fn, tn = confusion_counts(y_true, y_pred)

    return tp / (tp + fn) if (tp + fn) > 0 else 0.0


def f1_score(y_true, y_pred):
    """Harmonic mean of precision and recall (0 when both are 0)."""
    p = precision(y_true, y_pred)
    r = recall(y_true, y_pred)

    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0