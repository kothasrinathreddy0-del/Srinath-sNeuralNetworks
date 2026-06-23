#include "../include/layer.h"
#include <iostream>

using namespace nnengine;

int main() {
    Dense hidden(2, 2);
    Dense output(2, 1);

    Matrix x_train = {{0.0, 0.0}, {0.0, 1.0}, {1.0, 0.0}, {1.0, 1.0}};
    Matrix y_train = {{0.0}, {1.0}, {1.0}, {0.0}};

    for (int epoch = 0; epoch < 2000; ++epoch) {
        Matrix hidden_out = hidden.forward(x_train);
        Matrix predictions = output.forward(hidden_out);

        Matrix grad(predictions.size(), std::vector<double>(1));
        for (size_t i = 0; i < predictions.size(); ++i) {
            grad[i][0] = 2.0 * (predictions[i][0] - y_train[i][0]);
        }

        Matrix grad_hidden = output.backward(grad, 0.5);
        hidden.backward(grad_hidden, 0.5);
    }

    std::cout << "XOR predictions:\n";
    for (const auto &x : x_train) {
        Matrix h = hidden.forward({x});
        Matrix y = output.forward(h);
        std::cout << x[0] << ", " << x[1] << " -> " << y[0][0] << "\n";
    }
    return 0;
}
