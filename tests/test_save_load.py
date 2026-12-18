import os
import tempfile

import numpy as np

from nn.network import NeuralNetwork
from nn.layers import Dense
from nn.activations import ReLU, Tanh, Sigmoid
from nn.losses import MSELoss
from nn.optimizers import SGD


def build_trained_model(optimizer):

    np.random.seed(1)

    X = np.random.randn(30, 3)
    y = np.random.randint(0, 2, (30, 1)).astype(float)

    model = NeuralNetwork(optimizer=optimizer)

    model.add(Dense(3, 5))
    model.add(ReLU())
    model.add(Dense(5, 4))
    model.add(Tanh())
    model.add(Dense(4, 1))
    model.add(Sigmoid())

    model.set_loss(MSELoss())

    model.fit(X, y, epochs=20, batch_size=10, verbose=False)

    return model, X, y


def test_save_load_gives_identical_predictions():

    model, X, _ = build_trained_model(SGD(learning_rate=0.1))

    with tempfile.TemporaryDirectory() as folder:

        path = os.path.join(folder, "model.npz")

        model.save(path)
        loaded = NeuralNetwork.load(path)

    assert np.array_equal(model.predict(X), loaded.predict(X))


def test_architecture_is_restored():

    model, _, _ = build_trained_model(SGD(learning_rate=0.05))

    with tempfile.TemporaryDirectory() as folder:

        path = os.path.join(folder, "model.bin")   # any extension works

        model.save(path)
        loaded = NeuralNetwork.load(path)

    assert [type(l).__name__ for l in loaded.layers] == \
           [type(l).__name__ for l in model.layers]

    for original, restored in zip(model.layers, loaded.layers):

        if isinstance(original, Dense):
            assert np.array_equal(original.weights, restored.weights)
            assert np.array_equal(original.biases, restored.biases)
            assert restored.input_size == original.input_size
            assert restored.output_size == original.output_size


def test_loss_and_optimizer_are_restored():

    model, _, _ = build_trained_model(SGD(learning_rate=0.007))

    with tempfile.TemporaryDirectory() as folder:

        path = os.path.join(folder, "model.npz")

        model.save(path)
        loaded = NeuralNetwork.load(path)

    assert isinstance(loaded.loss, MSELoss)
    assert isinstance(loaded.optimizer, SGD)
    assert loaded.optimizer.learning_rate == 0.007


def test_loaded_model_can_keep_training():

    model, X, y = build_trained_model(SGD(learning_rate=0.1))

    with tempfile.TemporaryDirectory() as folder:

        path = os.path.join(folder, "model.npz")

        model.save(path)
        loaded = NeuralNetwork.load(path)

    before = loaded.evaluate(X, y)
    loaded.fit(X, y, epochs=50, batch_size=10, verbose=False)
    after = loaded.evaluate(X, y)

    assert after < before


def test_model_without_loss_or_optimizer():

    model = NeuralNetwork()
    model.add(Dense(2, 1))
    model.add(Sigmoid())

    with tempfile.TemporaryDirectory() as folder:

        path = os.path.join(folder, "model.npz")

        model.save(path)
        loaded = NeuralNetwork.load(path)

    X = np.array([[0.5, -1.0]])

    assert loaded.loss is None and loaded.optimizer is None
    assert np.array_equal(model.predict(X), loaded.predict(X))


if __name__ == "__main__":

    test_save_load_gives_identical_predictions()
    test_architecture_is_restored()
    test_loss_and_optimizer_are_restored()
    test_loaded_model_can_keep_training()
    test_model_without_loss_or_optimizer()

    print("All save/load tests passed!")
