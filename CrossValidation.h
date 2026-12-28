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
        template<typename Metric>
        using result_t = std::decay_t<std::invoke_result_t<Metric&, const DataMatrix&, const DataMatrix&>>;

        template<typename Param, typename Factory, typename Metric>
        requires std::invocable<Factory&, const Param&>
        && Trainable<std::invoke_result_t<Factory&, const Param&>>
        std::vector<result_t<Metric>> grid_search(const std::size_t folds, const DataMatrix& daten, const DataMatrix& labels, const std::vector<Param>& params,
            Factory factory_model, Metric metric, const std::string& stratify_col, std::size_t seed = 42) {
                std::vector<DataMatrix> folds_vec = TrainTestSplit::split_folds(daten, folds, stratify_col, seed);

                // Über alle Parameter iterieren
                for(auto& param : params) {
                    //Alle Folds durchführen
                    for(std::size_t i = 0; i < folds; ++i) {

                        auto model = factory_model(param);
                        model.train()
                    }
                }
            }
};


std::vector<std::string> generate_Header(const std::size_t folds) {
    std::vector<std::string> header(folds);
    for(std::size_t i = 1; i <= folds; ++i) {
        header[i-1] = "Fold : " + std::to_string(i);
    }
} 