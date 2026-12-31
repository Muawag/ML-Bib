#include "Layer.h"
#include <cassert>

Layer::Layer(const std::size_t in_count, const std::size_t out_count, Activation act, std::mt19937& gen)
    : weights_(Matrix::random(Matrix_Size{static_cast<int>(out_count), static_cast<int>(in_count)}, 0.0, std::sqrt(2.0 / in_count), gen)), 
        bias_(Matrix_Size{static_cast<int>(out_count), 1}), activation_(std::move(act)) {}


Matrix Layer::forward(const Matrix& input) {
    input_ = input;
    pre_act_ = weights_ * input;

    Matrix output = pre_act_;

    for(std::size_t i = 0; i < pre_act_.get_Size().rows; ++i) {
        for(std::size_t j = 0; j < pre_act_.get_Size().cols; ++j) {
            pre_act_[i][j] += bias_[i][0];
            output[i][j] = activation_.f(pre_act_[i][j]);
        }
    }

    return output;
}

Matrix Layer::backward(Matrix delta, double lr) {
    assert(delta.get_Size().rows == pre_act_.get_Size().rows);
    assert(delta.get_Size().cols == pre_act_.get_Size().cols);

    for(std::size_t i = 0; i < delta.get_Size().rows; ++i) {
        for(std::size_t j = 0; j < delta.get_Size().cols; ++j) {
            delta[i][j] *= activation_.df(pre_act_[i][j]);
        }
    }

    Matrix grad_input = Matrix::transposed_mult(weights_, delta);
    for (std::size_t i = 0; i < weights_.get_Size().rows; ++i) {          
        for (std::size_t k = 0; k < delta.get_Size().cols; ++k) {         
            const double d = lr * delta[i][k];
            for (std::size_t j = 0; j < weights_.get_Size().cols; ++j) {  
                weights_[i][j] -= d * input_[j][k];
            }
            bias_[i][0] -= d;
        }
    }

    return grad_input;
}

Matrix Layer::predict(const Matrix& input) const {
    Matrix z = weights_ * input;
    for (std::size_t i = 0; i < z.get_Size().rows; ++i)
        for (std::size_t j = 0; j < z.get_Size().cols; ++j)
            z[i][j] = activation_.f(z[i][j] + bias_[i][0]);
    return z;
}