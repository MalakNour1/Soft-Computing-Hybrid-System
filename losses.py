
import numpy as np


class MSELoss:

    def forward(self, y_true, y_pred):

        self.y_true = y_true
        self.y_pred = y_pred

        loss = np.mean((y_true - y_pred) ** 2)

        return loss

    def backward(self):

        n = self.y_pred.size

        grad = 2 * (self.y_pred - self.y_true) / n

        return grad


class BinaryCrossEntropy:

    def forward(self, y_true, y_pred):

        self.y_true = y_true

        # Avoid log(0)
        self.y_pred = np.clip(y_pred, 1e-12, 1 - 1e-12)

        loss = -np.mean(
            y_true * np.log(self.y_pred)
            + (1 - y_true) * np.log(1 - self.y_pred)
        )

        return loss

    def backward(self):

        n = self.y_pred.size

        grad = (
            -self.y_true / self.y_pred
            + (1 - self.y_true) / (1 - self.y_pred)
        ) / n

        return grad


class CategoricalCrossEntropy:

    def forward(self, y_true, y_pred):

        self.y_true = y_true

        # Avoid log(0)
        self.y_pred = np.clip(y_pred, 1e-12, 1.0)

        loss = -np.mean(
            np.sum(
                y_true * np.log(self.y_pred),
                axis=1
            )
        )

        return loss

    def backward(self):

        n = self.y_pred.shape[0]

        grad = -self.y_true / self.y_pred / n

        return grad
