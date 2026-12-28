#pragma once
#include <iostream>
#include <string>
#include <vector>
#include "DataMatrix.h"
#include "Matrix_Size.h"
#include "Train_Test_Split_Matricies.h"
#include "Matrix.h"

class TrainTestSplit {
    public:
        static Train_Test_Split_Matricies split(DataMatrix& data_matrix, double train_size, unsigned seed = 42);
        static Train_Test_Split_Matricies split(DataMatrix& data_matrix, double train_size, std::string stratify_column, unsigned seed = 42);
        static Train_Test_Split_Matricies split(DataMatrix& data_matrix, double train_size, std::size_t column_index, unsigned seed = 42);
        static Train_Test_Split_Matricies_2 split(Matrix& x_vals, DataMatrix& y_labels, double train_size, std::string stratify_column, unsigned seed = 42);
        static std::tuple<std::vector<Matrix>, std::vector<DataMatrix>> split_folds(const Matrix& data_matrix, const DataMatrix& labels, std::size_t folds, unsigned seed = 42);
    };

