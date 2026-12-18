import json

import numpy as np

from nn.layers import Dense
from nn.activations import ReLU, Sigmoid, Tanh, Softmax
from nn.losses import MSELoss, BinaryCrossEntropy, CategoricalCrossEntropy
from nn.optimizers import SGD, Adam
from nn.metrics import accuracy, precision, recall, f1_score, to_labels


# Used by load() to rebuild objects from their saved names
ACTIVATIONS = {cls.__name__: cls for cls in (ReLU, Sigmoid, Tanh, Softmax)}
LOSSES = {
    cls.__name__: cls
    for cls in (MSELoss, BinaryCrossEntropy, CategoricalCrossEntropy)
}
OPTIMIZERS = {cls.__name__: cls for cls in (SGD, Adam)}


class NeuralNetwork:

    def __init__(self, optimizer=None):

        self.layers = []
        self.loss = None

        self.optimizer = optimizer

        # Filled by fit()
        self.val_history = []
        self.best_epoch = None
        self.stopped_epoch = None

    def add(self, layer):
        self.layers.append(layer)

    def set_loss(self, loss):
        self.loss = loss

    def forward(self, X):

        output = X

        for layer in self.layers:
            output = layer.forward(output)

        return output

    def backward(self, y_true, y_pred):

        grad = self.loss.backward()

        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    # Update weights and biases
    def update(self):

        for layer in self.layers:

            if isinstance(layer, Dense):
                self.optimizer.update(layer)

    def get_weights(self):

        return [
            (layer.weights.copy(), layer.biases.copy())
            for layer in self.layers
            if isinstance(layer, Dense)
        ]

    def set_weights(self, weights):

        dense_layers = [l for l in self.layers if isinstance(l, Dense)]

        if len(weights) != len(dense_layers):
            raise ValueError("Number of weight sets does not match number of Dense layers.")

        for layer, (w, b) in zip(dense_layers, weights):
            layer.weights = w.copy()
            layer.biases = b.copy()

    # Training
    def fit(
        self,
        X,
        y,
        epochs=1000,
        learning_rate=0.01,
        batch_size=None,
        shuffle=True,
        validation_data=None,
        early_stopping=None,
        verbose=True
    ):

        if self.loss is None:
            raise ValueError("Please set a loss function first.")

        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        if X.ndim == 0 or y.ndim == 0:
            raise ValueError("X and y must have a sample dimension.")

        if len(X) != len(y):
            raise ValueError("X and y must have the same number of samples.")

        n_samples = X.shape[0]

        if n_samples == 0:
            raise ValueError("Training data cannot be empty.")

        if epochs <= 0:
            raise ValueError("epochs must be positive.")

        if batch_size is None:
            batch_size = n_samples

        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        if early_stopping is not None and validation_data is None:
            raise ValueError("early_stopping needs validation_data.")

        if validation_data is not None:
            X_val, y_val = validation_data
            X_val = np.asarray(X_val, dtype=float)
            y_val = np.asarray(y_val, dtype=float)

            if len(X_val) != len(y_val) or len(X_val) == 0:
                raise ValueError("validation_data must be non-empty with matching X and y.")

        # Use SGD by default if no optimizer was selected
        if self.optimizer is None:
            self.optimizer = SGD(learning_rate)

        if early_stopping is not None:
            early_stopping.reset()

        history = []
        self.val_history = []
        self.best_epoch = None
        self.stopped_epoch = None

        for epoch in range(epochs):

            # Shuffle using indices without changing original data
            if shuffle:
                indices = np.random.permutation(n_samples)
            else:
                indices = np.arange(n_samples)

            epoch_loss = 0.0

            # Mini-batch training
            for start in range(0, n_samples, batch_size):

                end = start + batch_size

                batch_indices = indices[start:end]

                X_batch = X[batch_indices]
                y_batch = y[batch_indices]

                # Forward
                y_pred = self.forward(X_batch)

                # Calculate loss
                batch_loss = self.loss.forward(
                    y_batch,
                    y_pred
                )

                # Backward
                self.backward(y_batch, y_pred)

                # Update using selected optimizer
                self.update()

                epoch_loss += batch_loss * len(X_batch)

            epoch_loss /= n_samples

            history.append(epoch_loss)

            # Validation loss (no weight updates here)
            val_loss = None

            if validation_data is not None:
                val_loss = self.evaluate(X_val, y_val)
                self.val_history.append(val_loss)

            if verbose and (epoch + 1) % 100 == 0:
                message = (
                    f"Epoch {epoch + 1}/{epochs} "
                    f"- Loss: {epoch_loss:.6f}"
                )

                if val_loss is not None:
                    message += f" - Val Loss: {val_loss:.6f}"

                print(message)

            # Early stopping check
            if early_stopping is not None:

                should_stop = early_stopping.update(val_loss, epoch, self)

                if should_stop:

                    self.stopped_epoch = epoch + 1
                    self.best_epoch = early_stopping.best_epoch + 1

                    if early_stopping.restore_best_weights:
                        self.set_weights(early_stopping.best_weights)

                    if verbose:
                        print(
                            f"Early stopping at epoch {self.stopped_epoch} "
                            f"(best epoch: {self.best_epoch}, "
                            f"best val loss: {early_stopping.best_loss:.6f})"
                        )

                    break

        return history

    # Prediction
    def predict(self, X):

        X = np.asarray(X, dtype=float)

        return self.forward(X)

    # Predicted class labels (binary: threshold, multi-class: argmax)
    def predict_classes(self, X, threshold=0.5):

        output = self.predict(X)

        if output.ndim == 2 and output.shape[1] > 1:
            return np.argmax(output, axis=1)

        return (output.ravel() >= threshold).astype(int)

    # Evaluation (loss)
    def evaluate(self, X, y):

        if self.loss is None:
            raise ValueError("Please set a loss function first.")

        y = np.asarray(y, dtype=float)

        predictions = self.predict(X)

        return self.loss.forward(y, predictions)

    # Evaluation (classification metrics)
    def evaluate_metrics(self, X, y, threshold=0.5, average="auto"):

        y_true = to_labels(y)
        y_pred = self.predict_classes(X, threshold)

        return {
            "accuracy": accuracy(y_true, y_pred),
            "precision": precision(y_true, y_pred, average),
            "recall": recall(y_true, y_pred, average),
            "f1": f1_score(y_true, y_pred, average),
        }

    # Save architecture + weights + biases in one file
    def save(self, path):

        layers_config = []
        arrays = {}

        for i, layer in enumerate(self.layers):

            if isinstance(layer, Dense):
                layers_config.append({
                    "type": "Dense",
                    "input_size": layer.input_size,
                    "output_size": layer.output_size
                })
                arrays[f"weights_{i}"] = layer.weights
                arrays[f"biases_{i}"] = layer.biases

            else:
                layers_config.append({"type": type(layer).__name__})

        config = {
            "layers": layers_config,
            "loss": type(self.loss).__name__ if self.loss is not None else None,
            "optimizer": None
        }

        if self.optimizer is not None:
            config["optimizer"] = {
                "type": type(self.optimizer).__name__,
                "params": self.optimizer.get_config()
            }

        with open(path, "wb") as f:
            np.savez(f, architecture=np.array(json.dumps(config)), **arrays)

    
    @classmethod
    def load(cls, path):

        data = np.load(path, allow_pickle=False)
        config = json.loads(str(data["architecture"]))

        optimizer = None

        if config["optimizer"] is not None:
            opt_cls = OPTIMIZERS[config["optimizer"]["type"]]
            optimizer = opt_cls(**config["optimizer"]["params"])

        model = cls(optimizer=optimizer)

        for i, layer_config in enumerate(config["layers"]):

            if layer_config["type"] == "Dense":
                layer = Dense(
                    layer_config["input_size"],
                    layer_config["output_size"]
                )
                layer.weights = data[f"weights_{i}"].copy()
                layer.biases = data[f"biases_{i}"].copy()

            else:
                layer = ACTIVATIONS[layer_config["type"]]()

            model.add(layer)

        if config["loss"] is not None:
            model.set_loss(LOSSES[config["loss"]]())

        return model