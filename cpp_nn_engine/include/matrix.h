#pragma once
#include <vector>

namespace nnengine {

using Matrix = std::vector<std::vector<double>>;

Matrix matmul(const Matrix &a, const Matrix &b);
Matrix transpose(const Matrix &m);
Matrix add(const Matrix &a, const Matrix &b);
Matrix subtract(const Matrix &a, const Matrix &b);
Matrix scalar_multiply(const Matrix &m, double scalar);
Matrix apply_function(const Matrix &m, double (*fn)(double));

} // namespace nnengine
