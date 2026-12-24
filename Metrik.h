#pragma once
#include <iostream>
#include <vector>
#include "Matrix.h"
#include <stdexcept>
#include "DataMatrix.h"
#include <unordered_set>

class Metrik {
    public:
        static double mse(const DataMatrix& d1, const DataMatrix& d2);
        static double mse(const Matrix& m1, const Matrix& m2);
        static double rmse(const DataMatrix& d1, const DataMatrix& d2);
        static double rmse(const Matrix& m1, const Matrix& m2);
        static double mae(const DataMatrix& d1, const DataMatrix& d2);
        static double mae(const Matrix& m1, const Matrix& m2);
        static int klassifikationsfehler(const DataMatrix& d1, const DataMatrix& d2);
        static double accuracy(const DataMatrix& d1, const DataMatrix& d2);
        static DataMatrix recall(const DataMatrix& d1, const DataMatrix& d2);
        static DataMatrix precision(const DataMatrix& d1, const DataMatrix& d2);
        static DataMatrix f1_score(const DataMatrix& d1, const DataMatrix& d2);

        static double euclidean(const double*, const double*, std::size_t);
        static double manhattan(const double*, const double*, std::size_t);
        static double max_metrik(const double*, const double*, std::size_t);
};