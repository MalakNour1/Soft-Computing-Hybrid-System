import numpy as np


class MSELoss:
    """Lab loss: E = 1/2 * sum_k (a_k - y_k)^2, averaged over the samples in the batch.

    Its derivative with respect to the output a_k is simply (a_k - y_k),
    which is the (a - y) term in the lab's delta of the output layer.
    """

    def forward(self, y_true, y_pred):

        self.y_true = y_true
        self.y_pred = y_pred

        n_samples = y_pred.shape[0]

        loss = 0.5 * np.sum((y_pred - y_true) ** 2) / n_samples

        return loss

    def backward(self):

        n_samples = self.y_pred.shape[0]

        grad = (self.y_pred - self.y_true) / n_samples

        return grad
