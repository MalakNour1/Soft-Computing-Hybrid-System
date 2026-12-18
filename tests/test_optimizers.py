import numpy as np

from nn.layers import Dense
from nn.optimizers import Optimizer, SGD


def make_layer(d_value=0.5):
    layer = Dense(2, 1)
    layer.weights = np.array([[1.0], [2.0]])
    layer.biases = np.array([[1.0]])
    layer.d_weights = np.array([[d_value], [d_value]])
    layer.d_biases = np.array([[d_value]])
    return layer


def test_sgd_follows_lab_rule():
    # w = w - eta * gradient  ->  1 - 0.1*0.5 = 0.95
    layer = make_layer()
    SGD(learning_rate=0.1).update(layer)

    assert np.allclose(layer.weights, [[0.95], [1.95]])
    assert np.allclose(layer.biases, [[0.95]])


def test_sgd_lab_example_output_weights():
    # Lab: w11 = 1 - 0.3*0.139*0.786 = 0.967 , w12 = 0.8 - 0.3*0.139*0.45 = 0.78
    layer = Dense(2, 1)
    layer.weights = np.array([[1.0], [0.8]])
    layer.biases = np.zeros((1, 1))

    delta, a_hidden = 0.139, np.array([[0.786, 0.45]])
    layer.d_weights = a_hidden.T * delta
    layer.d_biases = np.array([[delta]])

    SGD(learning_rate=0.3).update(layer)

    assert np.allclose(layer.weights.ravel(), [0.967, 0.78], atol=2e-3)


def test_get_config():
    assert SGD(0.3).get_config() == {"learning_rate": 0.3}


def test_sgd_inherits_from_base_class():
    assert isinstance(SGD(), Optimizer)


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
    test_sgd_follows_lab_rule()
    test_sgd_lab_example_output_weights()
    test_get_config()
    test_sgd_inherits_from_base_class()
    test_base_optimizer_must_be_implemented()
    print("All optimizer tests passed!")
