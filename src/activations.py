"""Activation functions and their derivatives for the MLP library"""

import numpy as np


def sigmoid(z):
    """Apply logistic function to input vector"""

    z = np.asarray(z, dtype=float)

    return 1.0 / (1.0 + np.exp(-z))


def sigmoid_derivative(z):
    """Calculate sigmoid function derivative"""

    s = sigmoid(z)

    return s * (1.0 - s)


def tanh(z):
    """Apply hyperbolic tangent function to input vector"""

    return np.tanh(z)


def tanh_derivative(z):
    """Calculate hyperbolic tangent function derivative"""

    return 1.0 - (np.tanh(z))**2


def relu(z):
    """Apply rectified linear unit (ReLU) function to input vector"""

    return np.maximum(0.0, z)


def relu_derivative(z):
    """Calculate the rectified linear unit (ReLU) derivative"""

    z = np.asarray(z, dtype=float)

    return np.where(z > 0, 1.0, 0.0)


def leaky_relu(z, alpha = 0.01):
    """Apply leaky rectified linear unit (ReLU) function to input vector"""

    z = np.asarray(z, dtype=float)

    return np.where(z > 0, z, alpha * z)


def leaky_relu_derivative(z, alpha = 0.01):
    """
    Calculate the leaky rectified linear unit (ReLU) derivative.
    This method uses the convention that z=0 returns 1
    """
    
    z = np.asarray(z, dtype=float)
    
    return np.where(z >= 0, 1.0, alpha)


def softmax(z):
    """Apply softmax function to input vector"""

    z = np.asarray(z, dtype=float)
    z_shifted = z - np.max(z, axis=-1, keepdims=True)
    exp_z = np.exp(z_shifted)

    return exp_z / np.sum(exp_z, axis=-1, keepdims=True)


def softmax_derivative(z):
    """Calculates Jacobian matrix of softmax function"""

    s = softmax(z)
    n = len(s)
    jacobian = np.zeros((n, n))

    for i in range(n):
        for j in range(n):
            if i == j:
                jacobian[i, j] = s[i] * (1.0 - s[i])
            else:
                jacobian[i, j] = -s[i] * s[j]

    return jacobian


def elu(z, alpha=1.0):
    """Apply exponential linear unit (ELU) function to input vector"""

    z = np.asarray(z, dtype=float)

    return np.where(z > 0, z, alpha * (np.exp(z) - 1))


def elu_derivative(z, alpha = 1.0):
    """Calculate the exponential linear unit (ELU) derivative"""

    z = np.asarray(z, dtype=float)

    return np.where(z > 0, 1.0, alpha * np.exp(z))


def linear(z):
    """Apply the identity function to the input."""

    return np.asarray(z)


def linear_derivative(z):
    """Calculate linear derivative"""

    return np.ones_like(z, dtype=float)


ACTIVATION_FUNCTIONS = {
    "sigmoid": (sigmoid, sigmoid_derivative),
    "tanh": (tanh, tanh_derivative),
    "relu": (relu, relu_derivative), 
    "leaky_relu": (leaky_relu, leaky_relu_derivative),
    "softmax": (softmax, softmax_derivative),
    "elu": (elu, elu_derivative),
    "linear": (linear, linear_derivative)
}
