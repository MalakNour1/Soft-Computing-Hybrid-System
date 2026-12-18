import numpy as np

from nn.layers import Dense
from nn.optimizers import Optimizer, SGD, Adam


def make_layer(d_value=0.5):

    layer = Dense(2, 1)

    layer.weights = np.array([[1.0], [2.0]])
    layer.biases = np.array([[1.0]])

    layer.d_weights = np.array([[d_value], [d_value]])
    layer.d_biases = np.array([[d_value]])

    return layer


def test_sgd():

    layer = make_layer()

    optimizer = SGD(learning_rate=0.1)

    optimizer.update(layer)

    assert np.allclose(layer.weights, [[0.95], [1.95]])
    assert np.allclose(layer.biases, [[0.95]])


def test_adam():

    layer = make_layer()

    optimizer = Adam(learning_rate=0.01)

    optimizer.update(layer)

    assert np.all(layer.weights < [[1.0], [2.0]])
    assert np.all(layer.biases < [[1.0]])


def test_adam_first_step_value():
    # First step: m_hat = g and v_hat = g^2, so the step is lr * g / (|g| + eps) ~ lr
    layer = make_layer(d_value=0.5)

    Adam(learning_rate=0.01).update(layer)

    assert np.allclose(layer.weights, [[0.99], [1.99]], atol=1e-6)
    assert np.allclose(layer.biases, [[0.99]], atol=1e-6)


def test_adam_moments_accumulate():

    layer = make_layer(d_value=0.5)
    optimizer = Adam(learning_rate=0.01)

    optimizer.update(layer)
    optimizer.update(layer)

    layer_id = id(layer)

    assert optimizer.t[layer_id] == 2

    # m after 2 steps with constant gradient g: (1 - beta1^2) * g
    expected_m = (1 - 0.9 ** 2) * 0.5
    assert np.allclose(optimizer.m[layer_id]["weights"], expected_m)

    # v after 2 steps: (1 - beta2^2) * g^2
    expected_v = (1 - 0.999 ** 2) * 0.5 ** 2
    assert np.allclose(optimizer.v[layer_id]["weights"], expected_v)


def test_adam_keeps_separate_state_per_layer():

    layer_a = make_layer()
    layer_b = make_layer()

    optimizer = Adam(learning_rate=0.01)

    optimizer.update(layer_a)
    optimizer.update(layer_a)
    optimizer.update(layer_b)

    assert optimizer.t[id(layer_a)] == 2
    assert optimizer.t[id(layer_b)] == 1


def test_get_config():

    assert SGD(0.3).get_config() == {"learning_rate": 0.3}
    assert Adam(0.002).get_config()["learning_rate"] == 0.002


def test_optimizers_inherit_from_base_class():

    assert isinstance(SGD(), Optimizer)
    assert isinstance(Adam(), Optimizer)


def test_base_optimizer_must_be_implemented():

    class Broken(Optimizer):
        pass

    for call in (lambda: Broken().update(make_layer()), lambda: Broken().get_config()):
        try:
            call()
        except NotImplementedError:
            continue

        raise AssertionError("expected NotImplementedError")


if __name__ == "__main__":

    test_sgd()
    test_adam()
    test_adam_first_step_value()
    test_adam_moments_accumulate()
    test_adam_keeps_separate_state_per_layer()
    test_get_config()
    test_optimizers_inherit_from_base_class()
    test_base_optimizer_must_be_implemented()

    print("All optimizer tests passed!")