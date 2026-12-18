"""End-to-end demo: split -> scale -> train (Adam + early stopping) -> metrics -> save -> load."""

import numpy as np

from nn.network import NeuralNetwork
from nn.layers import Dense
from nn.activations import ReLU, Sigmoid
from nn.losses import BinaryCrossEntropy
from nn.optimizers import Adam
from nn.early_stopping import EarlyStopping
from nn.preprocessing import train_val_test_split, StandardScaler


# Synthetic binary classification data (two noisy blobs)
np.random.seed(0)

X = np.vstack([
    np.random.randn(150, 4) + 1.5,
    np.random.randn(150, 4) - 1.5
]) * [1, 10, 100, 1000]               # different feature scales on purpose

y = np.array([[1]] * 150 + [[0]] * 150)

# 1. Split
X_train, X_val, X_test, y_train, y_val, y_test = train_val_test_split(
    X, y, val_size=0.15, test_size=0.15, seed=42, stratify=True
)

# 2. Scale (fit on the training set only)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

# 3. Build + train
model = NeuralNetwork(optimizer=Adam(learning_rate=0.01))
model.add(Dense(4, 8))
model.add(ReLU())
model.add(Dense(8, 1))
model.add(Sigmoid())
model.set_loss(BinaryCrossEntropy())

model.fit(
    X_train, y_train,
    epochs=500,
    batch_size=16,
    validation_data=(X_val, y_val),
    early_stopping=EarlyStopping(patience=20)
)

# 4. Evaluate
print("\nTest loss   :", model.evaluate(X_test, y_test))
print("Test metrics:", model.evaluate_metrics(X_test, y_test))

# 5. Save and load
model.save("demo_model.npz")
loaded = NeuralNetwork.load("demo_model.npz")

same = np.array_equal(model.predict(X_test), loaded.predict(X_test))
print("Loaded model gives identical predictions:", same)
