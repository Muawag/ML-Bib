#include "Matrix.h"
#include <iostream>
#include <vector>
#include <ActivationFunktion.h> 
#include <functional>

using Activation = std::function<double(double)>;

class Layer {

    public:
        Layer(const std::size_t in_count, const std::size_t out_count, Activation act);

        Matrix get_Weights() const;
        Matrix get_Weights();

    private:
        std::size_t in_count;
        std::size_t out_count;
        Matrix weights;
        Activation activation;
};