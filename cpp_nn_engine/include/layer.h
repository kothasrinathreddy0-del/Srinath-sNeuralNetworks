#pragma once
#include "matrix.h"

namespace nnengine {

class Layer {
public:
    virtual ~Layer() = default;
    virtual Matrix forward(const Matrix &input) = 0;
    virtual Matrix backward(const Matrix &gradient, double learning_rate) = 0;
};

class Dense : public Layer {
public:
    Dense(int input_size, int output_size);
    Matrix forward(const Matrix &input) override;
    Matrix backward(const Matrix &gradient, double learning_rate) override;

private:
    int input_size_;
    int output_size_;
    Matrix weights_;
    Matrix biases_;
    Matrix last_input_;
    Matrix last_output_;
};

} // namespace nnengine
