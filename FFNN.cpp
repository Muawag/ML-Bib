#include "FFNN.h"
#include "Utility.h"



void FFNN::build_layers(std::size_t inputs, std::size_t outputs) {

    std::vector<std::size_t> sizes{inputs};
    sizes.insert(sizes.end(), params_.hidden_sizes.begin(), params_.hidden_sizes.end());
    sizes.push_back(outputs);

    layers_.clear();
    gen_.seed(42);

    layers_.reserve(sizes.size() - 1);
    for(std::size_t i = 0; i + 1 < sizes.size(); ++i) {
        const bool is_output = (i + 2 == sizes.size());
        layers_.emplace_back(sizes[i], sizes[i+1], is_output ? activations::Linear : params_.hidden, gen_);
    }
}

Matrix FFNN::forward(const Matrix& input) {
    Matrix a = input;
    for(auto& layer : layers_) a = layer.forward(a);
    return a;
}

void FFNN::backward(Matrix grad) {
    for(auto it = layers_.rbegin(); it != layers_.rend(); ++it) grad = it->backward(std::move(grad), params_.lr);
}

Matrix FFNN::predict(const Matrix& input) const {
    Matrix a = input;
    for (const auto& layer : layers_) a = layer.predict(a);
    return a;
}