class Optimizer:
    """Base class: every optimizer must implement update() and get_config()."""

    def update(self, layer):
        raise NotImplementedError("Optimizer must implement update(layer).")

    # Settings needed to rebuild the optimizer (used by save/load)
    def get_config(self):
        raise NotImplementedError("Optimizer must implement get_config().")


class SGD(Optimizer):
    """Gradient descent, as in the lab:

        w_ji = w_ji - eta * delta_j * a_i

    Backpropagation (Dense.backward) already computed
        d_weights = a_prev^T . delta     (delta_j * a_i for every weight)
        d_biases  = sum of delta         (bias = weight from a constant input 1)
    so the update is just: parameter = parameter - eta * gradient.
    """

    def __init__(self, learning_rate=0.01):
        self.learning_rate = learning_rate      # eta

    def update(self, layer):
        layer.weights -= self.learning_rate * layer.d_weights
        layer.biases -= self.learning_rate * layer.d_biases

    def get_config(self):
        return {"learning_rate": self.learning_rate}
