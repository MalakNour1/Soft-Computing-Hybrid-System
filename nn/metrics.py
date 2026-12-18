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
