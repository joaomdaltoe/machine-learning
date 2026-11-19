import numpy as np

from layer import Layer


class MLP:
    def __init__(self):
        self.layers = []

    def add_layer(self, n_inputs, n_neurons, weight_initialization, activation_function):
        if len(self.layers) > 0 and n_inputs != self.layers[-1].n_neurons:
            raise ValueError("O número de entradas da nova camada não condiz com o número de saída da última camada inserida.")

        new_layer = Layer(n_inputs=n_inputs,
              n_neurons=n_neurons,
              weight_initialization=weight_initialization,
              activation_function=activation_function
              )

        self.layers.append(new_layer)

    def backpropagation(self):
        pass

    def feedforward(self, input):
        if len(self.layers) == 0:
            raise ValueError("MLP possui 0 camadas. ")


    
