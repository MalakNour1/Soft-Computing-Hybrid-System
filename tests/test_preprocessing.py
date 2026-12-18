import numpy as np

from nn.preprocessing import train_val_test_split, StandardScaler


def make_data(n=100):
    X = np.arange(n * 2, dtype=float).reshape(n, 2)
    y = np.arange(n)
    return X, y


def test_split_sizes():
    X, y = make_data(100)

    X_tr, X_val, X_te, y_tr, y_val, y_te = train_val_test_split(
        X, y, val_size=0.15, test_size=0.15, seed=1
    )

    assert len(X_tr) == 70 and len(X_val) == 15 and len(X_te) == 15
    assert len(y_tr) == 70 and len(y_val) == 15 and len(y_te) == 15


def test_split_has_no_overlap_and_keeps_all_samples():
    X, y = make_data(100)

    _, _, _, y_tr, y_val, y_te = train_val_test_split(X, y, seed=1)

    all_ids = np.concatenate([y_tr, y_val, y_te])

    assert len(set(all_ids)) == 100
    assert sorted(all_ids) == list(range(100))


def test_split_keeps_x_and_y_aligned():
    X, y = make_data(50)

    X_tr, _, _, y_tr, _, _ = train_val_test_split(X, y, seed=3)

    # X[i] was built from y[i]: row i = [2i, 2i+1]
    assert np.array_equal(X_tr[:, 0], y_tr * 2)


def test_split_is_reproducible_with_seed():
    X, y = make_data(50)

    first = train_val_test_split(X, y, seed=7)
    second = train_val_test_split(X, y, seed=7)

    assert np.array_equal(first[3], second[3])


def test_no_shuffle_keeps_original_order():
    X, y = make_data(10)

    _, _, _, y_tr, y_val, y_te = train_val_test_split(
        X, y, val_size=0.2, test_size=0.2, shuffle=False
    )

    assert list(y_te) == [0, 1] and list(y_val) == [2, 3]
    assert list(y_tr) == [4, 5, 6, 7, 8, 9]


def test_split_invalid_sizes():
    X, y = make_data(10)

    try:
        train_val_test_split(X, y, val_size=0.5, test_size=0.5)
    except ValueError:
        return

    raise AssertionError("expected ValueError")


def test_stratified_split_keeps_class_ratio():
    X = np.zeros((100, 2))
    y = np.array([0] * 80 + [1] * 20)

    _, _, _, y_tr, y_val, y_te = train_val_test_split(
        X, y, val_size=0.2, test_size=0.2, seed=0, stratify=True
    )

    for part in (y_tr, y_val, y_te):
        assert np.isclose(part.mean(), 0.2)


def test_standard_scaler():
    X = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]])

    X_scaled = StandardScaler().fit_transform(X)

    assert np.allclose(X_scaled.mean(axis=0), 0)
    assert np.allclose(X_scaled.std(axis=0), 1)


def test_scaler_uses_training_statistics_only():
    train = np.array([[0.0], [10.0]])
    test = np.array([[20.0]])

    scaler = StandardScaler().fit(train)

    # train mean = 5, std = 5 -> (20 - 5) / 5 = 3
    assert np.allclose(scaler.transform(test), [[3.0]])


def test_constant_column_does_not_break_scaling():
    X = np.array([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0]])

    assert not np.any(np.isnan(StandardScaler().fit_transform(X)))


def test_transform_before_fit_raises():
    try:
        StandardScaler().transform(np.ones((2, 2)))
    except ValueError:
        return

    raise AssertionError("expected ValueError")


if __name__ == "__main__":
    test_split_sizes()
    test_split_has_no_overlap_and_keeps_all_samples()
    test_split_keeps_x_and_y_aligned()
    test_split_is_reproducible_with_seed()
    test_no_shuffle_keeps_original_order()
    test_split_invalid_sizes()
    test_stratified_split_keeps_class_ratio()
    test_standard_scaler()
    test_scaler_uses_training_statistics_only()
    test_constant_column_does_not_break_scaling()
    test_transform_before_fit_raises()

    print("All preprocessing tests passed!")
