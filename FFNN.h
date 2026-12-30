#pragma once

#include "Layer.h"
#include "Matrix.h"
#include "DataMatrix.h"
#include <vector>
#include <iostream>
#include "ActivationFunktion.h"
#include "Layer.h"

enum class Task { Regression, BinaryClassification, MulticlassClassification };

class FFNN {

    struct Params {
        std::vector<std::size_t> layer_sizes;
        Activation hidden;
        Task task;
        std::size_t epochs = 1000;
        std::size_t batch_size = 32;
        double lr = 0.01;
    };

    public:
        FFNN(const std::vector<std::size_t>& layer_sizes, const Activation& hidden, Task task, std::size_t epochs = 1000, std::size_t batch_size = 32, double lr = 0.01);

        explicit FFNN(const Params& p);

        Matrix forward(const Matrix& input);

        void train(const Matrix& x_daten, const DataMatrix& y_daten);

        DataMatrix predict(const Matrix& predict_daten);

    private:
        std::vector<Layer> layers_;
        Task task_;
        std::size_t epochs_;
        std::size_t batch_size_;
        double lr_;
        std::mt19937 gen_{42};

        //std::map<int, T> possible_Classes;
        //std::map<T, int> possibility_Classes_Type_Key;
};