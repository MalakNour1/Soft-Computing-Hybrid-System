import numpy as np

from nn.network import NeuralNetwork
from nn.layers import Dense
from nn.activations import Sigmoid
from nn.losses import MSELoss
from nn.optimizers import SGD


X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
y = np.array([[0], [1], [1], [0]], dtype=float)


def build_xor_model(optimizer=None):
    model = NeuralNetwork(optimizer=optimizer)

    # Activations are REQUIRED: without them the network is linear
    # and a linear model can never solve XOR.
    model.add(Dense(2, 4))
    model.add(Sigmoid())
    model.add(Dense(4, 1))
    model.add(Sigmoid())

    model.set_loss(MSELoss())
    return model


def build_lab_model():
    """The lab's XNOR network: hidden layer with bias, output layer without bias."""
    model = NeuralNetwork(optimizer=SGD(learning_rate=0.3))

    hidden = Dense(2, 2)
    hidden.weights = np.array([[-0.9, 1.0], [1.0, 1.0]])   # rows = inputs x1, x2
    hidden.biases = np.array([[0.3, -1.2]])                # the lab's x0 weights

    output = Dense(2, 1)
    output.weights = np.array([[1.0], [0.8]])
    output.biases = np.zeros((1, 1))

    for layer in (hidden, Sigmoid(), output, Sigmoid()):
        model.add(layer)

    model.set_loss(MSELoss())
    return model, hidden, output


def test_lab_example_forward_and_backward():
    # Lab: x = [0, 1], y = 0, eta = 0.3
    model, hidden, output = build_lab_model()

    x = np.array([[0.0, 1.0]])
    target = np.array([[0.0]])

    prediction = model.forward(x)

    assert np.allclose(model.layers[1].output, [[0.786, 0.45]], atol=1e-3)
    assert np.allclose(prediction, [[0.759]], atol=1e-3)

    model.loss.forward(target, prediction)
    model.backward(target, prediction)
    model.update()

    assert np.allclose(output.weights.ravel(), [0.967, 0.78], atol=2e-3)
    assert np.allclose(hidden.biases, [[0.29, -1.2]], atol=1e-2)
    assert np.allclose(hidden.weights, [[-0.9, 1.0], [0.99, 0.99]], atol=1e-2)


def test_xor_training_with_sgd():
    np.random.seed(1)
    model = build_xor_model(SGD(learning_rate=0.5))

    initial_loss = model.evaluate(X, y)
    model.fit(X, y, epochs=5000, batch_size=1, verbose=False)
    final_loss = model.evaluate(X, y)

    assert final_loss < initial_loss
    assert final_loss < 0.01, "network did not really learn XOR"
    assert np.array_equal(model.predict_classes(X), y.ravel().astype(int))


def test_target_error_stops_training():
    np.random.seed(1)
    model = build_xor_model(SGD(learning_rate=0.5))

    history = model.fit(X, y, epochs=5000, batch_size=1, target_error=0.01, verbose=False)

    assert model.stopped_epoch is not None
    assert model.stopped_epoch < 5000
    assert len(history) == model.stopped_epoch
    assert history[-1] <= 0.01


def test_without_target_error_runs_all_epochs():
    model = build_xor_model()
    history = model.fit(X, y, epochs=20, learning_rate=0.1, verbose=False)

    assert len(history) == 20
    assert model.stopped_epoch is None


def test_validation_loss_is_recorded():
    model = build_xor_model()
    model.fit(X, y, epochs=10, learning_rate=0.1, validation_data=(X, y), verbose=False)

    assert len(model.val_history) == 10


def test_default_optimizer_is_sgd():
    model = build_xor_model(None)
    model.fit(X, y, epochs=5, learning_rate=0.1, verbose=False)

    assert isinstance(model.optimizer, SGD)
    assert model.optimizer.learning_rate == 0.1


def test_fit_does_not_modify_input_data():
    X_copy, y_copy = X.copy(), y.copy()

    model = build_xor_model(SGD(0.1))
    model.fit(X, y, epochs=10, shuffle=True, verbose=False)

    assert np.array_equal(X, X_copy)
    assert np.array_equal(y, y_copy)


def test_evaluate_metrics_returns_accuracy():
    np.random.seed(1)
    model = build_xor_model(SGD(learning_rate=0.5))
    model.fit(X, y, epochs=5000, batch_size=1, verbose=False)

    assert model.evaluate_metrics(X, y) == {"accuracy": 1.0}


if __name__ == "__main__":
    test_lab_example_forward_and_backward()
    test_xor_training_with_sgd()
    test_target_error_stops_training()
    test_without_target_error_runs_all_epochs()
    test_validation_loss_is_recorded()
    test_default_optimizer_is_sgd()
    test_fit_does_not_modify_input_data()
    test_evaluate_metrics_returns_accuracy()

    print("All network tests passed!")
