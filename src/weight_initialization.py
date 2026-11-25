
import numpy as np


def random_initialization(n_inputs, n_neurons, scale=0.3):
    """Simple random weight initialization, multiplied with a small scaling variable"""
    W = np.random.randn(n_inputs, n_neurons) * scale
    b = np.zeros(n_neurons)
    return W, b


def he_initialization(n_inputs, n_neurons):
    """He weight initialization - good for ReLU activation and variants

    W ~ N(0, sqrt(2 / n_inputs))
    """
    W = np.random.randn(n_inputs, n_neurons) * np.sqrt(2.0 / n_inputs)
    b = np.zeros(n_neurons)
    return W, b


def xavier_initialization(n_inputs, n_neurons):
    """Xavier/Glorot weight initialization - it's good for sigmoid, tanh and softmax activations

    W ~ N(0, sqrt(2 / (n_inputs + n_neurons)))
    """
    W = np.random.randn(n_inputs, n_neurons) * np.sqrt(2.0 / (n_inputs + n_neurons))
    b = np.zeros(n_neurons)
    return W, b


INITIALIZATIONS = {
    "random": random_initialization,
    "he": he_initialization,
    "xavier": xavier_initialization,
}