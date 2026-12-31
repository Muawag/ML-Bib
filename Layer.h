#include "Matrix.h"
#include <iostream>
#include <vector>
#include "ActivationFunktion.h" 
#include <functional>


class Layer {

    public:
        Layer(const std::size_t in_count, const std::size_t out_count, Activation act, std::mt19937& gen);

        Matrix forward(const Matrix& input);
        Matrix backward(Matrix delta, double lr);
        Matrix predict(const Matrix& input) const;

    private:
        Matrix weights_;
        Matrix bias_;
        Activation activation_;
        Matrix input_;
        Matrix pre_act_;
};