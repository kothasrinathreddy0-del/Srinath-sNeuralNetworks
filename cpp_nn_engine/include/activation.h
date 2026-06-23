#pragma once

namespace nnengine {

inline double sigmoid(double x) {
    return 1.0 / (1.0 + std::exp(-x));
}

inline double sigmoid_derivative(double y) {
    return y * (1.0 - y);
}

} // namespace nnengine
