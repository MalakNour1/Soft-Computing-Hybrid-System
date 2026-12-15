
import numpy as np

from nn.layers import Dense


class NeuralNetwork:

    def __init__(self):
        self.layers = []
        self.loss = None

    # Add layers to the network
    def add(self, layer):
        self.layers.append(layer)

    # Set loss function
    def set_loss(self, loss):
        self.loss = loss

    # Forward propagation
    def forward(self, X):

        output = X

        for layer in self.layers:
            output = layer.forward(output)

        return output

    # Backpropagation
    def backward(self, y_true, y_pred):

        grad = self.loss.backward()

        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    # Update weights and biases
    def update(self, learning_rate):

        for layer in self.layers:

            if isinstance(layer, Dense):
                layer.update(learning_rate)

    # Training
    def fit(
        self,
        X,
        y,
        epochs=1000,
        learning_rate=0.01,
        batch_size=None,
        shuffle=True
    ):

        if self.loss is None:
            raise ValueError("Please set a loss function first.")

        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        n_samples = X.shape[0]

        if batch_size is None:
            batch_size = n_samples

        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        history = []

        for epoch in range(epochs):

            # Shuffle training data
            if shuffle:
                indices = np.random.permutation(n_samples)
                X = X[indices]
                y = y[indices]

            epoch_loss = 0.0

            # Mini-batch training
            for start in range(0, n_samples, batch_size):

                end = start + batch_size

                X_batch = X[start:end]
                y_batch = y[start:end]

                # Forward
                y_pred = self.forward(X_batch)

                # Calculate loss
                batch_loss = self.loss.forward(
                    y_batch,
                    y_pred
                )

                # Backward
                self.backward(y_batch, y_pred)

                # Update parameters
                self.update(learning_rate)

                epoch_loss += batch_loss * len(X_batch)

            epoch_loss /= n_samples

            history.append(epoch_loss)

            if (epoch + 1) % 100 == 0:
                print(
                    f"Epoch {epoch + 1}/{epochs} "
                    f"- Loss: {epoch_loss:.6f}"
                )

        return history

    # Prediction
    def predict(self, X):

        X = np.asarray(X, dtype=float)

        return self.forward(X)

    # Evaluation
    def evaluate(self, X, y):

        if self.loss is None:
            raise ValueError("Please set a loss function first.")

        y = np.asarray(y, dtype=float)

        predictions = self.predict(X)

        return self.loss.forward(y, predictions)
