import random
from .activations import sigmoid, sigmoid_derivative

class Dense:
    def __init__(self, input_size, output_size, activation=sigmoid, activation_derivative=sigmoid_derivative):
        self.input_size = input_size
        self.output_size = output_size
        self.activation = activation
        self.activation_derivative = activation_derivative
        self.weights = []
        self.biases = []
        self.last_input = []
        self.last_output = []
        self.dweights = []
        self.dbiases = []

    def initialize(self):
        limit = 1.0 / (self.input_size ** 0.5)
        self.weights = [[random.uniform(-limit, limit) for _ in range(self.output_size)] for _ in range(self.input_size)]
        self.biases = [0.0 for _ in range(self.output_size)]

    def forward(self, inputs):
        self.last_input = inputs
        outputs = []
        for j in range(self.output_size):
            activation_value = self.biases[j]
            for i in range(self.input_size):
                activation_value += inputs[i] * self.weights[i][j]
            outputs.append(self.activation(activation_value))
        self.last_output = outputs
        return outputs

    def backward(self, output_gradient):
        input_gradient = [0.0 for _ in range(self.input_size)]
        self.dweights = [[0.0 for _ in range(self.output_size)] for _ in range(self.input_size)]
        self.dbiases = [0.0 for _ in range(self.output_size)]

        for j in range(self.output_size):
            delta = output_gradient[j] * self.activation_derivative(self.last_output[j])
            self.dbiases[j] = delta
            for i in range(self.input_size):
                self.dweights[i][j] = self.last_input[i] * delta
                input_gradient[i] += self.weights[i][j] * delta

        return input_gradient
