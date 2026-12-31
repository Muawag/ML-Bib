#pragma once

#include "Layer.h"
#include "Matrix.h"
#include "DataMatrix.h"
#include <vector>
#include <iostream>
#include "ActivationFunktion.h"
#include <map>
#include <memory>
#include <random>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include "Utility.h"
#include "Classifier.h"

class FFNN {

    public:
        struct Params {
            std::vector<std::size_t> hidden_sizes{16};
            Activation hidden = activations::Relu;
            std::size_t epochs = 1000;
            std::size_t batch_size = 32;
            double lr = 0.01;
        };

        explicit FFNN(const Params& p) : params_(std::move(p)) {}

        void build_layers(std::size_t inputs, std::size_t outputs); 
        Matrix forward(const Matrix& input);                        
        void backward(Matrix grad);
        const Params& params() const { return params_; }
        Matrix predict(const Matrix& input) const;

    private:
        Params params_;
        std::vector<Layer> layers_;
        std::mt19937 gen_{42};
    };

template<typename T>
class FFNNClassifier : public Classifier<T> {
    public:

        struct Params {
                std::vector<std::size_t> hidden_sizes{16};
                Activation hidden = activations::Relu;
                std::size_t epochs = 1000;
                std::size_t batch_size = 32;
                double lr = 0.01;
            };
        explicit FFNNClassifier(const Params& p) : net_({p.hidden_sizes, p.hidden, p.epochs, p.batch_size, p.lr}) {};

        void train(const Matrix& x, const DataMatrix& y) override {
            auto [y_idx, type_key, class_map, k] = Utility::y_DataMatrix_Converter<T>(y);
            classes_ = class_map;

            const std::size_t n = y_idx.get_Size().rows;
            const std::size_t classes = static_cast<std::size_t>(k);
            Matrix y_onehot = Matrix::get_Matrix_With_Value({static_cast<int>(n), static_cast<int>(classes)}, 0.0);
            for (std::size_t i = 0; i < n; ++i)
                y_onehot[i][static_cast<std::size_t>(y_idx[i][0])] = 1.0;

            net_.build_layers(x.get_Size().cols, classes);

            const FFNN::Params& p = net_.params();
            for (std::size_t epoch = 0; epoch < p.epochs; ++epoch) {
                for (auto& [x_batch, y_batch] : Utility::get_Batches(x, y_onehot, p.batch_size)) {
                    Matrix grad = net_.forward(x_batch.transpose());
                    softmax(grad);

                    const Matrix target = y_batch.transpose();
                    const std::size_t B = target.get_Size().cols;
                    for (std::size_t i = 0; i < grad.get_Size().rows; ++i)
                        for (std::size_t s = 0; s < B; ++s)
                            grad[i][s] = (grad[i][s] - target[i][s]) / B;

                    net_.backward(std::move(grad));
                }
            }
        }

        DataMatrix predict(const Matrix& x) const override {
            const Matrix z = net_.predict(x.transpose()); // k x n

            std::vector<T> labels;
            labels.reserve(z.get_Size().cols);
            for (std::size_t s = 0; s < z.get_Size().cols; ++s) {
                std::size_t best = 0;
                for (std::size_t c = 1; c < z.get_Size().rows; ++c)
                    if (z[c][s] > z[best][s]) best = c;
                labels.push_back(classes_.at(static_cast<int>(best)));
            }

            std::vector<std::unique_ptr<Spalte>> result;
            TypedSpalte<T> spalte(std::move(labels));
            result.push_back(std::make_unique<TypedSpalte<T>>(std::move(spalte)));
            DataMatrix ret_matrix({"Predict"}, std::move(result));
            return ret_matrix;
        }

        Matrix predict_proba(const Matrix& predict_daten) const override {
                Matrix z = net_.predict(predict_daten.transpose()); 
                softmax(z);
                return z.transpose();
        }

    private:
        static void softmax(Matrix& z) {
            for (std::size_t s = 0; s < z.get_Size().cols; ++s) {
                double max = z[0][s];
                for (std::size_t c = 1; c < z.get_Size().rows; ++c) max = std::max(max, z[c][s]);

                double sum = 0.0;
                for (std::size_t c = 0; c < z.get_Size().rows; ++c) {
                    z[c][s] = std::exp(z[c][s] - max); // - max verhindert Overflow
                    sum += z[c][s];
                }
                for (std::size_t c = 0; c < z.get_Size().rows; ++c) z[c][s] /= sum;
            }
        }

    private:

        FFNN net_;
        std::map<int, T> classes_;
}; 