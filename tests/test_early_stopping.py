import numpy as np

from nn.network import NeuralNetwork
from nn.layers import Dense
from nn.activations import Tanh
from nn.losses import MSELoss
from nn.optimizers import Adam
from nn.early_stopping import EarlyStopping


class DummyModel:
    # Only what EarlyStopping needs
    def get_weights(self):
        return "weights"


def test_stops_after_patience_epochs_without_improvement():

    stopper = EarlyStopping(patience=3)
    model = DummyModel()

    losses = [1.0, 0.9, 0.8, 0.85, 0.86, 0.87, 0.5]
    stopped_at = None

    for epoch, loss in enumerate(losses):
        if stopper.update(loss, epoch, model):
            stopped_at = epoch
            break

    assert stopped_at == 5            # 3 bad epochs after the best (epoch 2)
    assert stopper.best_epoch == 2
    assert stopper.best_loss == 0.8


def test_improvement_resets_the_counter():

    stopper = EarlyStopping(patience=2)
    model = DummyModel()

    results = [stopper.update(l, i, model) for i, l in enumerate([1.0, 1.1, 0.9, 1.0, 0.8])]

    assert results == [False, False, False, False, False]


def test_min_delta():

    stopper = EarlyStopping(patience=2, min_delta=0.1)
    model = DummyModel()

    # improvements smaller than 0.1 do not count
    results = [stopper.update(l, i, model) for i, l in enumerate([1.0, 0.95, 0.93])]

    assert results == [False, False, True]


def test_invalid_patience():

    try:
        EarlyStopping(patience=0)
    except ValueError:
        return

    raise AssertionError("expected ValueError")


def make_overfitting_setup():
    # Validation targets are unrelated to the inputs, so the validation
    # loss cannot keep improving while the training loss does.
    np.random.seed(0)

    X_train = np.random.randn(20, 2)
    y_train = X_train[:, :1] + 0.1 * np.random.randn(20, 1)

    X_val = np.random.randn(20, 2)
    y_val = np.random.randn(20, 1)

    model = NeuralNetwork(optimizer=Adam(learning_rate=0.01))
    model.add(Dense(2, 16))
    model.add(Tanh())
    model.add(Dense(16, 1))
    model.set_loss(MSELoss())

    return model, X_train, y_train, X_val, y_val


def test_fit_stops_early_and_restores_best_weights():

    model, X_train, y_train, X_val, y_val = make_overfitting_setup()

    stopper = EarlyStopping(patience=5, restore_best_weights=True)

    history = model.fit(
        X_train, y_train,
        epochs=2000,
        batch_size=20,
        validation_data=(X_val, y_val),
        early_stopping=stopper,
        verbose=False
    )

    assert model.stopped_epoch is not None
    assert model.stopped_epoch < 2000
    assert len(history) == model.stopped_epoch
    assert len(model.val_history) == model.stopped_epoch

    # patience epochs after the best one
    assert model.stopped_epoch - model.best_epoch == 5

    # weights were restored, so validation loss equals the best recorded one
    assert np.isclose(model.evaluate(X_val, y_val), min(model.val_history))


def test_without_early_stopping_runs_all_epochs():

    model, X_train, y_train, X_val, y_val = make_overfitting_setup()

    history = model.fit(
        X_train, y_train,
        epochs=30,
        validation_data=(X_val, y_val),
        verbose=False
    )

    assert len(history) == 30
    assert len(model.val_history) == 30
    assert model.stopped_epoch is None


def test_early_stopping_requires_validation_data():

    model, X_train, y_train, _, _ = make_overfitting_setup()

    try:
        model.fit(X_train, y_train, epochs=5, early_stopping=EarlyStopping(), verbose=False)
    except ValueError:
        return

    raise AssertionError("expected ValueError")


if __name__ == "__main__":

    test_stops_after_patience_epochs_without_improvement()
    test_improvement_resets_the_counter()
    test_min_delta()
    test_invalid_patience()
    test_fit_stops_early_and_restores_best_weights()
    test_without_early_stopping_runs_all_epochs()
    test_early_stopping_requires_validation_data()

    print("All early stopping tests passed!")
