
import numpy as np


class ReLU:

    def __init__(self):
        self.input = None

    def forward(self, X):
        self.input = X
        return np.maximum(0, X)

    def backward(self, grad_output):
        grad_input = grad_output * (self.input > 0)
        return grad_input


class Sigmoid:

    def __init__(self):
        self.output = None

    def forward(self, X):
        X = np.clip(X, -500, 500)

        self.output = 1 / (1 + np.exp(-X))

        return self.output

    def backward(self, grad_output):
        grad_input = (
            grad_output
            * self.output
            * (1 - self.output)
        )

        return grad_input


class Tanh:

    def __init__(self):
        self.output = None

    def forward(self, X):
        self.output = np.tanh(X)
        return self.output

    def backward(self, grad_output):
        grad_input = grad_output * (1 - self.output ** 2)
        return grad_input


class Softmax:

    def __init__(self):
        self.output = None

    def forward(self, X):

        # Numerical stability
        X = X - np.max(X, axis=1, keepdims=True)

        exp_values = np.exp(X)

        self.output = exp_values / np.sum(
            exp_values,
            axis=1,
            keepdims=True
        )

        return self.output

    def backward(self, grad_output):

        # Jacobian-vector product
        dot_product = np.sum(
            grad_output * self.output,
            axis=1,
            keepdims=True
        )

        grad_input = self.output * (
            grad_output - dot_product
        )

        return grad_input
