class SGD:
    def __init__(self, learning_rate=0.1):
        self.learning_rate = learning_rate

    def update(self, layers):
        for layer in layers:
            if hasattr(layer, "weights") and hasattr(layer, "dweights"):
                for i in range(len(layer.weights)):
                    for j in range(len(layer.weights[0])):
                        layer.weights[i][j] -= self.learning_rate * layer.dweights[i][j]
                for j in range(len(layer.biases)):
                    layer.biases[j] -= self.learning_rate * layer.dbiases[j]
