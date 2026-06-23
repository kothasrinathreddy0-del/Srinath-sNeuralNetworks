#include "../include/layer.h"
#include "../include/matrix.h"
#include "../include/activation.h"
#include <random>

namespace nnengine {

Dense::Dense(int input_size, int output_size)
    : input_size_(input_size), output_size_(output_size),
      weights_(input_size, std::vector<double>(output_size)),
      biases_(1, std::vector<double>(output_size, 0.0)) {}

Matrix Dense::forward(const Matrix &input) {
    last_input_ = input;
    Matrix output(input.size(), std::vector<double>(output_size_));
    for (size_t r = 0; r < input.size(); ++r) {
        for (int j = 0; j < output_size_; ++j) {
            double sum = biases_[0][j];
            for (int i = 0; i < input_size_; ++i) {
                sum += input[r][i] * weights_[i][j];
            }
            output[r][j] = sigmoid(sum);
        }
    }
    last_output_ = output;
    return output;
}

Matrix Dense::backward(const Matrix &gradient, double learning_rate) {
    Matrix input_gradient(last_input_.size(), std::vector<double>(input_size_, 0.0));
    Matrix transposed_input = transpose(last_input_);
    Matrix weight_grad(input_size_, std::vector<double>(output_size_, 0.0));

    for (size_t r = 0; r < gradient.size(); ++r) {
        for (int j = 0; j < output_size_; ++j) {
            double delta = gradient[r][j] * sigmoid_derivative(last_output_[r][j]);
            for (int i = 0; i < input_size_; ++i) {
                weight_grad[i][j] += last_input_[r][i] * delta;
                input_gradient[r][i] += weights_[i][j] * delta;
            }
            biases_[0][j] -= learning_rate * delta;
        }
    }

    for (int i = 0; i < input_size_; ++i) {
        for (int j = 0; j < output_size_; ++j) {
            weights_[i][j] -= learning_rate * weight_grad[i][j];
        }
    }

    return input_gradient;
}

} // namespace nnengine
