#pragma once
#include <iostream>
#include <vector>
#include "Matrix.h"
#include <string>
#include "DataMatrix.h"

template <typename T>
class Classifier {
    public:
        virtual DataMatrix predict(const Matrix& predict_daten) const = 0;
        virtual ~Classifier() = default;
        virtual void train(const Matrix& x_daten, const DataMatrix& y_daten) = 0; // muss noch schauen wies ist wekche matrizen übergeben werden sollten
        virtual Matrix predict_proba(const Matrix& predict_daten) const = 0; // Ka was das ist glaube gibt die wahrscheinlichkeit für die jeweilige Klasse zurück
};