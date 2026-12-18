import numpy as np


class Optimizer:
    """Base class: every optimizer must implement update() and get_config()."""

    # Update the weights and biases of one layer using its gradients
    def update(self, layer):
        raise NotImplementedError("Optimizer must implement update(layer).")

    # Settings needed to rebuild the optimizer (used by save/load)
    def get_config(self):
        raise NotImplementedError("Optimizer must implement get_config().")


class SGD(Optimizer):

    def __init__(self, learning_rate=0.01):
        self.learning_rate = learning_rate

    def update(self, layer):

        layer.weights -= self.learning_rate * layer.d_weights

        layer.biases -= self.learning_rate * layer.d_biases

    # Settings needed to rebuild this optimizer (used by save/load)
    def get_config(self):
        return {"learning_rate": self.learning_rate}


class Adam(Optimizer):

    def __init__(
        self,
        learning_rate=0.001,
        beta1=0.9,
        beta2=0.999,
        epsilon=1e-8
    ):
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon

        self.t = {}
        self.m = {}
        self.v = {}

    def update(self, layer):

        layer_id = id(layer)

        # Initialize moments for each layer
        if layer_id not in self.m:

            self.t[layer_id] = 0

            self.m[layer_id] = {
                "weights": np.zeros_like(layer.weights),
                "biases": np.zeros_like(layer.biases)
            }

            self.v[layer_id] = {
                "weights": np.zeros_like(layer.weights),
                "biases": np.zeros_like(layer.biases)
            }

        self.t[layer_id] += 1

        t = self.t[layer_id]

        m = self.m[layer_id]
        v = self.v[layer_id]

        parameters = {
            "weights": layer.weights,
            "biases": layer.biases
        }

        gradients = {
            "weights": layer.d_weights,
            "biases": layer.d_biases
        }

        for name in parameters:

            # First moment
            m[name] = (
                self.beta1 * m[name]
                + (1 - self.beta1) * gradients[name]
            )

            # Second moment
            v[name] = (
                self.beta2 * v[name]
                + (1 - self.beta2) * gradients[name] ** 2
            )

            # Bias correction
            m_hat = m[name] / (1 - self.beta1 ** t)
            v_hat = v[name] / (1 - self.beta2 ** t)

            # Update parameters
            parameters[name] -= (
                self.learning_rate
                * m_hat
                / (np.sqrt(v_hat) + self.epsilon)
            )

    # Settings needed to rebuild this optimizer (used by save/load)
    def get_config(self):
        return {
            "learning_rate": self.learning_rate,
            "beta1": self.beta1,
            "beta2": self.beta2,
            "epsilon": self.epsilon
        }