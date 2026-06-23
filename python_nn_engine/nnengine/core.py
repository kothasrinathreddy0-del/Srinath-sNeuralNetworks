from .layers import Dense
from .activations import sigmoid, sigmoid_derivative
from .losses import mse_derivative
from .optimizers import SGD

class NeuralNetwork:
    def __init__(self):
        self.layers = []
        self.optimizer = SGD(learning_rate=0.1)

    def add(self, layer):
        self.layers.append(layer)

    def compile(self, optimizer=None):
        if optimizer is not None:
            self.optimizer = optimizer
        for layer in self.layers:
            layer.initialize()

    def predict(self, inputs):
        output = inputs
        for layer in self.layers:
            output = layer.forward(output)
        return output

    def train(self, x_train, y_train, epochs=1000):
        for epoch in range(epochs):
            total_loss = 0.0
            for x, y in zip(x_train, y_train):
                output = self.predict(x)
                loss = mse_derivative(output, y)
                total_loss += sum((o - t) ** 2 for o, t in zip(output, y)) / len(y)
                grad = loss
                for layer in reversed(self.layers):
                    grad = layer.backward(grad)
                self.optimizer.update(self.layers)
            if epoch % 100 == 0:
                print(f"Epoch {epoch}: loss={total_loss / len(x_train):.6f}")
