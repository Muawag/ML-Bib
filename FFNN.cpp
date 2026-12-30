#include "FFNN.h"
#include "Utility.h"


FFNN::FFNN(const std::vector<std::size_t>& layer_sizes, const Activation& hidden, Task task, std::size_t epochs,
            std::size_t batch_size, double lr) : task_(task), epochs_(epochs), batch_size_(batch_size), lr_(lr){
    if(layer_sizes.size() < 2) throw std::invalid_argument("Mindestens in und output size");

    layers_.reserve(layer_sizes.size() - 1);


    for(std::size_t i = 0; i + 1 < layer_sizes.size(); ++i) {
        const bool is_output = (i + 2 == layer_sizes.size());

        layers_.emplace_back(layer_sizes[i], layer_sizes[i+1], is_output ? activations::Linear : hidden, gen_);
    }
}

FFNN::FFNN(const Params& p) : FFNN(p.layer_sizes, p.hidden, p.task, p.epochs, p.batch_size, p.lr) {}


void FFNN::train(const Matrix& x_daten, const DataMatrix& labels) {
    auto [y_idx, type_key, class_map, k] = Utility::y_DataMatrix_Converter<std::string>(labels);
    //possible_Classes = class_map;
    //possibility_Classes_Type_Key = type_key;
}


DataMatrix FFNN::predict(const Matrix& x_daten) {

}