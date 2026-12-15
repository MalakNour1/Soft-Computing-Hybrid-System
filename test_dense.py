
import numpy as np
from nn.layers import Dense


# Create a Dense Layer
layer = Dense(input_size=2, output_size=3)

# Sample input: 4 samples, 2 features
X = np.array([
    [1, 2],
    [3, 4],
    [5, 6],
    [7, 8]
])

# Forward propagation
output = layer.forward(X)

print("Output:")
print(output)

print("Output shape:", output.shape)

# Backpropagation
grad_output = np.ones((4, 3))

grad_input = layer.backward(grad_output)

print("\nGradient Input Shape:", grad_input.shape)
print("Gradient Weights Shape:", layer.d_weights.shape)
print("Gradient Biases Shape:", layer.d_biases.shape)

# Update parameters
layer.update(learning_rate=0.01)
