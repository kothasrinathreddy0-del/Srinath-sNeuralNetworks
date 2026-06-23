def mse(output, target):
    return sum((o - t) ** 2 for o, t in zip(output, target)) / len(target)


def mse_derivative(output, target):
    return [(o - t) * 2.0 / len(target) for o, t in zip(output, target)]
