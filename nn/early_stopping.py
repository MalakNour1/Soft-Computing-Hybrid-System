import numpy as np


class EarlyStopping:
    """Stop training when the validation loss stops improving.

    patience             : how many epochs in a row without improvement we tolerate
    min_delta            : the smallest decrease that counts as an improvement
    restore_best_weights : go back to the best weights when training stops
    """

    def __init__(self, patience=10, min_delta=0.0, restore_best_weights=True):

        if patience < 1:
            raise ValueError("patience must be at least 1.")

        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights

        self.reset()

    def reset(self):
        self.best_loss = np.inf
        self.best_epoch = -1
        self.wait = 0
        self.best_weights = None

    def update(self, val_loss, epoch, model):
        """Call once per epoch. Returns True if training should stop."""

        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.best_epoch = epoch
            self.wait = 0

            if self.restore_best_weights:
                self.best_weights = model.get_weights()

            return False

        self.wait += 1

        return self.wait >= self.patience