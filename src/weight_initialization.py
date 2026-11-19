
import numpy as np


def random_initialization(n_inputs, n_neurons):
    return np.random.randn(n_neurons,n_inputs), np.zeros(n_neurons)

INITIALIZATIONS = {
    "random" : random_initialization
}