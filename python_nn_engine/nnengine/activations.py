def sigmoid(x):
    return 1.0 / (1.0 + (2.718281828459045 ** (-x)))


def sigmoid_derivative(y):
    return y * (1.0 - y)


def relu(x):
    return x if x > 0 else 0.0


def relu_derivative(y):
    return 1.0 if y > 0 else 0.0


def linear(x):
    return x


def linear_derivative(y):
    return 1.0
