
import numpy as np

from nn.activations import ReLU, Sigmoid, Tanh


X = np.array([
    [-2, -1, 0, 1, 2],
    [ 1,  2, 3, 4, 5]
])

grad_output = np.ones_like(X)


# Test ReLU
relu = ReLU()

relu_output = relu.forward(X)
relu_grad = relu.backward(grad_output)

print("ReLU:")
print(relu_output)
print("Gradient:")
print(relu_grad)


# Test Sigmoid
sigmoid = Sigmoid()

sigmoid_output = sigmoid.forward(X)
sigmoid_grad = sigmoid.backward(grad_output)

print("\nSigmoid:")
print(sigmoid_output)
print("Gradient:")
print(sigmoid_grad)


# Test Tanh
tanh = Tanh()

tanh_output = tanh.forward(X)
tanh_grad = tanh.backward(grad_output)

print("\nTanh:")
print(tanh_output)
print("Gradient:")
print(tanh_grad)


# Basic assertions
assert relu_output.shape == X.shape
assert sigmoid_output.shape == X.shape
assert tanh_output.shape == X.shape


print("\nAll tests passed!")
