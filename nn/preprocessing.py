import numpy as np


def train_val_test_split(
    X,
    y,
    val_size=0.15,
    test_size=0.15,
    shuffle=True,
    seed=None,
    stratify=False
):
    
    X = np.asarray(X)
    y = np.asarray(y)

    if len(X) != len(y):
        raise ValueError("X and y must have the same number of samples.")

    if val_size < 0 or test_size < 0 or val_size + test_size >= 1:
        raise ValueError("val_size and test_size must be >= 0 and sum to less than 1.")

    rng = np.random.RandomState(seed)
    n_samples = len(X)

    if stratify:
        labels = y.ravel() if y.ndim == 2 and y.shape[1] == 1 else y

        if labels.ndim != 1:
            raise ValueError("stratify needs 1D class labels.")

        train_idx, val_idx, test_idx = [], [], []

        for cls in np.unique(labels):
            cls_idx = np.where(labels == cls)[0]

            if shuffle:
                cls_idx = rng.permutation(cls_idx)

            n_test = int(round(len(cls_idx) * test_size))
            n_val = int(round(len(cls_idx) * val_size))

            test_idx.extend(cls_idx[:n_test])
            val_idx.extend(cls_idx[n_test:n_test + n_val])
            train_idx.extend(cls_idx[n_test + n_val:])

        train_idx = np.array(train_idx, dtype=int)
        val_idx = np.array(val_idx, dtype=int)
        test_idx = np.array(test_idx, dtype=int)

        if shuffle:
            train_idx = rng.permutation(train_idx)
            val_idx = rng.permutation(val_idx)
            test_idx = rng.permutation(test_idx)

    else:
        indices = rng.permutation(n_samples) if shuffle else np.arange(n_samples)

        n_test = int(round(n_samples * test_size))
        n_val = int(round(n_samples * val_size))

        test_idx = indices[:n_test]
        val_idx = indices[n_test:n_test + n_val]
        train_idx = indices[n_test + n_val:]

    if len(train_idx) == 0:
        raise ValueError("Training set is empty, reduce val_size/test_size.")

    return (
        X[train_idx], X[val_idx], X[test_idx],
        y[train_idx], y[val_idx], y[test_idx]
    )


class StandardScaler:
    """Standardization: (x - mean) / std for every feature (column)."""

    def __init__(self):
        self.mean = None
        self.std = None

    def fit(self, X):
        X = np.asarray(X, dtype=float)

        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0)

        # Constant columns have std = 0, avoid dividing by zero
        self.std[self.std == 0] = 1.0

        return self

    def transform(self, X):
        if self.mean is None:
            raise ValueError("Call fit() before transform().")

        X = np.asarray(X, dtype=float)

        return (X - self.mean) / self.std

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def inverse_transform(self, X):
        if self.mean is None:
            raise ValueError("Call fit() before inverse_transform().")

        return np.asarray(X, dtype=float) * self.std + self.mean


class MinMaxScaler:
    """Normalization: scales every feature to [0, 1]."""

    def __init__(self):
        self.min = None
        self.range = None

    def fit(self, X):
        X = np.asarray(X, dtype=float)

        self.min = X.min(axis=0)
        self.range = X.max(axis=0) - self.min

        # Constant columns have range = 0, avoid dividing by zero
        self.range[self.range == 0] = 1.0

        return self

    def transform(self, X):
        if self.min is None:
            raise ValueError("Call fit() before transform().")

        X = np.asarray(X, dtype=float)

        return (X - self.min) / self.range

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def inverse_transform(self, X):
        if self.min is None:
            raise ValueError("Call fit() before inverse_transform().")

        return np.asarray(X, dtype=float) * self.range + self.min


def one_hot(y, num_classes=None):
    """Convert class labels [0, 2, 1] into one-hot rows (for Softmax + CategoricalCrossEntropy)."""
    y = np.asarray(y).astype(int).ravel()

    if num_classes is None:
        num_classes = int(y.max()) + 1

    encoded = np.zeros((len(y), num_classes))
    encoded[np.arange(len(y)), y] = 1.0

    return encoded