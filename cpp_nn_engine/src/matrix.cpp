#include "../include/matrix.h"
#include <stdexcept>

namespace nnengine {

Matrix matmul(const Matrix &a, const Matrix &b) {
    if (a.empty() || b.empty() || a[0].size() != b.size()) {
        throw std::invalid_argument("Invalid matrix dimensions for multiplication");
    }
    Matrix result(a.size(), std::vector<double>(b[0].size(), 0.0));
    for (size_t i = 0; i < a.size(); ++i) {
        for (size_t j = 0; j < b[0].size(); ++j) {
            for (size_t k = 0; k < b.size(); ++k) {
                result[i][j] += a[i][k] * b[k][j];
            }
        }
    }
    return result;
}

Matrix transpose(const Matrix &m) {
    if (m.empty()) return Matrix();
    Matrix result(m[0].size(), std::vector<double>(m.size()));
    for (size_t i = 0; i < m.size(); ++i) {
        for (size_t j = 0; j < m[0].size(); ++j) {
            result[j][i] = m[i][j];
        }
    }
    return result;
}

Matrix add(const Matrix &a, const Matrix &b) {
    Matrix result = a;
    for (size_t i = 0; i < a.size(); ++i) {
        for (size_t j = 0; j < a[0].size(); ++j) {
            result[i][j] += b[i][j];
        }
    }
    return result;
}

Matrix subtract(const Matrix &a, const Matrix &b) {
    Matrix result = a;
    for (size_t i = 0; i < a.size(); ++i) {
        for (size_t j = 0; j < a[0].size(); ++j) {
            result[i][j] -= b[i][j];
        }
    }
    return result;
}

Matrix scalar_multiply(const Matrix &m, double scalar) {
    Matrix result = m;
    for (auto &row : result) {
        for (auto &value : row) {
            value *= scalar;
        }
    }
    return result;
}

Matrix apply_function(const Matrix &m, double (*fn)(double)) {
    Matrix result = m;
    for (auto &row : result) {
        for (auto &value : row) {
            value = fn(value);
        }
    }
    return result;
}

} // namespace nnengine
