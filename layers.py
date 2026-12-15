import numpy as np


class Dense:

    def __init__(self, input_size, output_size):
        self.input_size = input_size
        self.output_size = output_size

        # Initialize weights using Xavier initialization
        limit = np.sqrt(6 / (input_size + output_size))

        self.weights = np.random.uniform(
            -limit,
            limit,
            (input_size, output_size)
        )

        # Initialize biases with zeros
        self.biases = np.zeros((1, output_size))

        # Gradients
        self.d_weights = None
        self.d_biases = None

        # Store input for backpropagation
        self.input = None

    def forward(self, X):
        self.input = X

        Z = np.dot(X, self.weights) + self.biases

        return Z

    def backward(self, grad_output):

        # Gradient with respect to weights
        self.d_weights = np.dot(
            self.input.T,
            grad_output
        )

        # Gradient with respect to biases
        self.d_biases = np.sum(
            grad_output,
            axis=0,
            keepdims=True
        )

        # Gradient with respect to input
        grad_input = np.dot(
            grad_output,
            self.weights.T
        )

        return grad_input

    def update(self, learning_rate):

        self.weights -= learning_rate * self.d_weights

        self.biases -= learning_rate * self.d_biases
