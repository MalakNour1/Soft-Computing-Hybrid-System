import numpy as np

from nn.network import NeuralNetwork
from nn.layers import Dense
from nn.activations import Tanh, Sigmoid
from nn.losses import BinaryCrossEntropy
from nn.optimizers import SGD, Adam


X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
y = np.array([[0], [1], [1], [0]], dtype=float)


def build_model(optimizer):

    model = NeuralNetwork(optimizer=optimizer)

    # Activations are REQUIRED: without them the network is linear,
    # and a linear model can never solve XOR (its best MSE is 0.25).
    model.add(Dense(2, 4))
    model.add(Tanh())
    model.add(Dense(4, 1))
    model.add(Sigmoid())

    model.set_loss(BinaryCrossEntropy())

    return model


def test_optimizer_training(optimizer, epochs):

    np.random.seed(42)

    model = build_model(optimizer)

    initial_loss = model.evaluate(X, y)

    model.fit(X, y, epochs=epochs, batch_size=4, verbose=False)

    final_loss = model.evaluate(X, y)

    predicted = model.predict_classes(X)

    assert final_loss < initial_loss
    assert final_loss < 0.1, "network did not really learn XOR"
    assert np.array_equal(predicted, y.ravel().astype(int)), "wrong XOR predictions"

    print(
        f"{type(optimizer).__name__}: "
        f"Initial Loss = {initial_loss:.6f}, "
        f"Final Loss = {final_loss:.6f}, "
        f"Predictions = {predicted.tolist()}"
    )


def test_sgd_training():
    test_optimizer_training(SGD(learning_rate=0.5), epochs=5000)


def test_adam_training():
    test_optimizer_training(Adam(learning_rate=0.05), epochs=1000)


def test_default_optimizer_is_sgd():

    np.random.seed(0)

    model = build_model(None)
    model.fit(X, y, epochs=5, learning_rate=0.1, verbose=False)

    assert isinstance(model.optimizer, SGD)
    assert model.optimizer.learning_rate == 0.1


def test_fit_does_not_modify_input_data():

    X_copy = X.copy()
    y_copy = y.copy()

    model = build_model(SGD(0.1))
    model.fit(X, y, epochs=10, shuffle=True, verbose=False)

    assert np.array_equal(X, X_copy)
    assert np.array_equal(y, y_copy)


if __name__ == "__main__":

    test_sgd_training()
    test_adam_training()
    test_default_optimizer_is_sgd()
    test_fit_does_not_modify_input_data()

    print("All network + optimizer tests passed!")