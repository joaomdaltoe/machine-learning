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
        """Does the forward step for a layer.

        Parameters:
            input_: A 2D Matrix (n_samples, n_inputs) that has a group/batch of inputs

        Returns:
            activation: The sum of multiplications after going in the activation function.
                        It will serve as the input of the next layer.forward() call, in MLP class.
        """
        self.inputs = np.asarray(input_)

        if self.inputs.ndim != 2:
            raise ValueError(f"Espera-se a matriz de entrada em 2D: (num_amostras, num_entradas)")

        
        self.z = self.inputs @ self.weights + self.bias
        self.activation = self.activation_function(self.z)

        return self.activation


    def backward(self, grad_output, learning_rate):

        """Does the backward step for a layer.

        Parameters:
            grad_output: the gradient from the last backward step.
            learning_rate: dictates how much the weights and biases are affected by the gradient.

        Returns:
            grad_input: the gradient that will be the input of the next layer.backward() call,
            in MLP class.
        """
        n_samples = self.inputs.shape[0]

        #Softmax derivative is kinda different (it's jacobian), so we need to treat like a special case
        if self.activation_name == "softmax":
            s = self.activation
            delta = s * (grad_output - np.sum(grad_output * s, axis=1, keepdims=True))

        else:
            delta = grad_output * self.activation_derivatite(self.z)


        #We divide by N further on
        grad_weights = self.inputs.T @ delta
        grad_bias = delta.sum(axis=0)

        grad_input = delta @ self.weights.T

        self.weights = self.weights - learning_rate * grad_weights
        self.bias = self.bias - learning_rate * grad_bias

        return grad_input





#Teste
#l = Layer(3, 2, "random", "")
#print(l.forward([1,2,3]))

    