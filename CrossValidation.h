#pragma once
#include <vector>
#include "Matrix.h"
#include "Regressor.h"
#include "Classifier.h"
#include "PCA.h"
#include "TrainTestSplit.h"
#include "DataMatrix.h"
#include <stdexcept>
#include <type_traits>
#include <concepts>  


std::vector<std::string> generate_header(const std::size_t);

using Metric_function = double(*)(const DataMatrix&, const DataMatrix&);

template<typename M>
concept Trainable = requires(M model, const Matrix& daten, const DataMatrix& labels) {
    model.train(daten, labels);
    model.predict(daten);
};

template<typename M>
concept Tuneable = Trainable<M> 
    && requires { typename M::Params; }
    && std::constructible_from<M , const typename M::Params&>;

template<Tuneable M>
auto default_factory() {
    return [](const typename M::Params& p) {return M(p);};
}

class CrossValidation {
    public :
        template<typename Param, typename Factory, typename Metric>
        requires std::invocable<Factory&, const Param&>
        && Trainable<std::invoke_result<Factory&, const Param&>>
        void grid_search(const std::size_t folds, const Matrix& daten, const DataMatrix& labels, const std::vector<Param>& params,
            Factory factory_model, Metric metric, std::size_t seed = 42) {

                
            }
};


std::vector<std::string> generate_Header(const std::size_t folds) {
    std::vector<std::string> header(folds);
    for(std::size_t i = 1; i <= folds; ++i) {
        header[i-1] = "Fold : " + std::to_string(i);
    }
} 