import numpy as np

from weight_initialization import INITIALIZATIONS


class Layer:
    def __init__(self, n_inputs, n_neurons, weight_initialization, activation_function):
        self.n_inputs = n_inputs
        self.n_neurons = n_neurons
        self.weight_initialization = weight_initialization
        self.activation_function = activation_function

        try:
            self.weights, self.bias = INITIALIZATIONS[weight_initialization](self.n_inputs, self.n_neurons)
        except KeyError:
            raise ValueError(f"Inicializador de peso deve ser um dos listados a seguir: {INITIALIZATIONS}")
            

    # Method that does the z = W*x + b
    def forward(self, input):
        inputs = np.asarray(input)

        print(self.weights)
        print(inputs)
        print(self.bias)
        self.z = self.weights @ inputs + self.bias

        activation = self.activation_function(self.z)
        return activation




#Teste
#l = Layer(3, 2, "random", "")
#print(l.forward([1,2,3]))

    