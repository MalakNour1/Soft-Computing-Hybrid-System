import numpy as np

from nn.network import NeuralNetwork
from nn.layers import Dense
from nn.activations import Sigmoid
from nn.losses import MSELoss
from nn.optimizers import SGD


# XOR Dataset
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([[0], [1], [1], [0]])

np.random.seed(1)

# Build Neural Network: 2 inputs -> 4 hidden (sigmoid) -> 1 output (sigmoid)
model = NeuralNetwork(optimizer=SGD(learning_rate=0.5))

model.add(Dense(2, 4))
model.add(Sigmoid())

model.add(Dense(4, 1))
model.add(Sigmoid())

# Set Loss Function
model.set_loss(MSELoss())

# Train the model (batch_size=1: update after every example, as in the lab)
history = model.fit(X, y, epochs=5000, batch_size=1, target_error=0.001)

# Make Predictions
predictions = model.predict(X)

print("\nPredictions:")

for i in range(len(X)):
    print(X[i], "=>", predictions[i], "Class:", int(predictions[i, 0] >= 0.5))

print("\nFinal Loss:", model.evaluate(X, y))
