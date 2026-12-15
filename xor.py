
import numpy as np

from nn.network import NeuralNetwork
from nn.layers import Dense
from nn.activations import Tanh, Sigmoid
from nn.losses import BinaryCrossEntropy


# XOR Dataset
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

y = np.array([
    [0],
    [1],
    [1],
    [0]
])


# Build Neural Network
model = NeuralNetwork()

model.add(Dense(2, 4))
model.add(Tanh())

model.add(Dense(4, 1))
model.add(Sigmoid())


# Set Loss Function
model.set_loss(BinaryCrossEntropy())


# Train the model
history = model.fit(
    X,
    y,
    epochs=10000,
    learning_rate=0.1,
    batch_size=4
)


# Make Predictions
predictions = model.predict(X)

print("\nPredictions:")

for i in range(len(X)):
    print(
        X[i],
        "=>",
        predictions[i],
        "Class:",
        int(predictions[i, 0] >= 0.5)
    )

print("\nFinal Loss:", model.evaluate(X, y))
