import numpy as np

from weight_initialization import INITIALIZATIONS
from activations import ACTIVATION_FUNCTIONS

class Layer:
    def __init__(self, n_inputs, n_neurons, weight_initialization, activation):
        self.n_inputs = n_inputs
        self.n_neurons = n_neurons
        self.weight_initialization = weight_initialization
        self.activation_name = activation

        if self.activation_name not in ACTIVATION_FUNCTIONS:
            raise ValueError(f"Ativação deve ser uma das seguintes: {list(ACTIVATION_FUNCTIONS)}")

        self.activation_function, self.activation_derivatite = ACTIVATION_FUNCTIONS[self.activation_name]

        if self.weight_initialization not in INITIALIZATIONS:
            raise ValueError(f"Inicializador de peso deve ser um dos listados a seguir: {list(INITIALIZATIONS)}")

        self.weights, self.bias = INITIALIZATIONS[weight_initialization(self.n_inputs, self.n_neurons)]

        self.inputs = None
        self.activation = None
        self.z = None
            

    # Method that does the z = x@W + b
    def forward(self, input_):
        self.inputs = np.asarray(input_)

        if self.inputs.ndim != 2:
            raise ValueError(f"Espera-se a matriz de entrada em 2D: (num_amostras, num_entradas)")

        
        self.z = self.inputs @ self.weights + self.bias
        self.activation = self.activation_function(self.z)

        return self.activation




#Teste
#l = Layer(3, 2, "random", "")
#print(l.forward([1,2,3]))

    