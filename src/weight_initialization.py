
import numpy as np


def random_initialization(n_inputs, n_neurons):
    W = np.random.randn(n_inputs, n_neurons) * 0.01
    b = np.zeros(n_neurons)
    return W,b

INITIALIZATIONS = {
    "random" : random_initialization
}