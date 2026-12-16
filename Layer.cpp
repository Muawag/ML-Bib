#include "Layer.h"

Layer::Layer(const std::size_t in_count, const std::size_t out_count, Activation act)
                        : in_count(in_count), out_count(out_count), activation(act) 
{
    weights = Matrix::get_Matrix_With_Value({out_count, in_count}, 1.0); // Erstmals nur initialisiert mit einsen später updaten
    bias = Matrix::get_Matrix_With_Value({out_count, 1}, 1.0); // Bias auch erstmal nur mit einsen
    output_vec_pre_act = Matrix({out_count, 1});
}

Matrix Layer::get_Bias() const {
    return bias;
}

Matrix Layer::get_Bias() {
    return bias;
}

Matrix Layer::get_Weights() const {
    return weights;
}

Matrix Layer::get_Weights() {
    return weights;
}

Matrix Layer::calculate_Output(const Matrix& input) {
    input_vec = input;
    output_vec_pre_act = weights * input_vec + bias;
    return output_vec_pre_act.apply_all(activation);
}