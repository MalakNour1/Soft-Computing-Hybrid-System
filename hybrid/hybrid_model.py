import json
import numpy as np

from fuzzy.fuzzy_system import FUZZY_COLUMNS
from nn.network import NeuralNetwork
from nn.layers import Dense
from nn.activations import Tanh, Sigmoid
from nn.losses import MSELoss
from nn.optimizers import SGD
from nn.metrics import accuracy, precision, recall, f1_score



class HybridNeuroFuzzy:
    """
    Sequential hybrid: the 3 fuzzy membership features
    are added as extra inputs to the NN.

    use_fuzzy=False -> plain NN baseline.
    use_fuzzy=True  -> NN + 3 fuzzy membership features.
    """

    def __init__(self, use_fuzzy=True, hidden=32, learning_rate=0.05, epochs=600, batch_size=32):
        self.use_fuzzy = use_fuzzy
        self.hidden = hidden
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.model = None
        self.threshold = 0.5
        self.history = []
        self.val_history = []

    def _split(self, df):
        drop = ["ProdTaken"]
        if self.use_fuzzy:
            drop += ["Fuzzy_Score"]
        else:
            drop += FUZZY_COLUMNS

        X = df.drop(columns=drop).to_numpy(float)
        y = df["ProdTaken"].to_numpy(int).reshape(-1, 1)
        return X, y

    def fit(self, train_df, val_df=None):
        X, y = self._split(train_df)

        self.model = NeuralNetwork(optimizer=SGD(self.learning_rate))
        self.model.add(Dense(X.shape[1], self.hidden))
        self.model.add(Tanh())
        self.model.add(Dense(self.hidden, 1))
        self.model.add(Sigmoid())
        self.model.set_loss(MSELoss())

        validation = self._split(val_df) if val_df is not None else None
        self.history = self.model.fit(X, y, epochs=self.epochs, batch_size=self.batch_size,validation_data = validation, verbose = False)
        self.val_history = self.model.val_history
        return self

    def predict_proba(self, df):
        X, _ = self._split(df)
        return self.model.predict(X).ravel()

    def tune_threshold(self, val_df):
        scores = self.predict_proba(val_df)
        _, y = self._split(val_df)
        grid = np.arange(0.05, 0.95, 0.01)
        self.threshold = max(grid, key=lambda t: f1_score(y, (scores >= t).astype(int)))
        return self.threshold

    def predict(self, df):
        return (self.predict_proba(df) >= self.threshold).astype(int)

    def evaluate(self, df):
        _, y = self._split(df)
        pred = self.predict(df)
        return {
            "accuracy": accuracy(y, pred),
            "precision": precision(y, pred),
            "recall": recall(y, pred),
            "f1": f1_score(y, pred),
        }
    def save(self, path):
        self.model.save(path + ".npz")
        config = {
            "use_fuzzy": self.use_fuzzy,
            "hidden": self.hidden,
            "learning_rate": self.learning_rate,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "threshold": float(self.threshold),
        }
        with open(path + ".json", "w") as f:
            json.dump(config, f, indent=2)

    @classmethod
    def load(cls, path):
        with open(path + ".json") as f:
            config = json.load(f)
        threshold = config.pop("threshold")
        obj = cls(**config)
        obj.model = NeuralNetwork.load(path + ".npz")
        obj.threshold = threshold
        return obj