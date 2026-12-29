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



class CrossValidation {
    public :

        
        template<Tuneable M>
        static auto default_factory() {
            return [](const typename M::Params& p) {return M(p);};
        }

        /*
            Basic grid search, man übergibt eine Factory für das zu testende modell und eine Liste an den zu testenden Parameter kombinationen
            die Datenmatrizen die übergeben werden sollten nur gesplittet sein, PCA ist eingebaut
            output ist ein zwei dimensionaler Vektor der für jede Parameterkombination den output der Metrik von allen Folds beinhaltet
        */

        template<typename Metric>
        using result_t = std::decay_t<std::invoke_result_t<Metric&, const DataMatrix&, const DataMatrix&>>;

        template<typename Param, typename Factory, typename Metric>
        requires std::invocable<Factory&, const Param&>
        && Trainable<std::invoke_result_t<Factory&, const Param&>>
        && std::invocable<Metric&, const DataMatrix&, const DataMatrix&>
        
        static std::vector<std::vector<result_t<Metric>>> grid_search(const std::size_t folds, const Matrix& daten, const DataMatrix& labels,
            const std::vector<Param>& params, Factory factory_model, Metric metric, std::size_t seed = 42) {
                auto[x_folds, y_folds] = TrainTestSplit::split_folds(daten, labels, folds, seed);

                std::vector<std::vector<result_t<Metric>>> result_vec(params.size());

                std::size_t count = 0;
                for(std::size_t i = 0; i < folds; ++i) {
                    StandartScaler scaler;
                    PCAFast pca;
                    Matrix x_train = pca.train_apply(scaler.train_apply(Matrix::combine(x_folds, i)));
                    Matrix x_val   = pca.apply(scaler.apply(x_folds[i]));
                    DataMatrix y_train = DataMatrix::combine(y_folds, i);

                    for(std::size_t p = 0; p < params.size(); ++p) {
                        auto model = factory_model(params[p]);
                        model.train(x_train, y_train);
                        DataMatrix predict = model.predict(x_val);
                        result_vec[p].push_back(metric(predict, y_folds[i]));
                        std::cout << "Training Nr: " << ++count << " ist abgeschlossen" << std::endl;
                    }
                }

                return result_vec;
            }
};

