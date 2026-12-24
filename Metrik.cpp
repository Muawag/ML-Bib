#include "Metrik.h"
#include <cmath>


std::tuple<std::unordered_map<std::string, std::size_t>, std::unordered_map<std::string, std::size_t>, std::unordered_map<std::string, std::size_t>, std::vector<std::string>, std::vector<std::unique_ptr<Spalte>>> get_maps(const DataMatrix& predicted, const DataMatrix& actual);


double Metrik::mse(const Matrix& m1, const Matrix& m2) {
    size_t n1 = (m1.get_Size().rows == 1) ? m1.get_Size().cols : m1.get_Size().rows;
    size_t n2 = (m2.get_Size().rows == 1) ? m2.get_Size().cols : m2.get_Size().rows;
    
    if (n1 != n2)
        throw std::runtime_error("Vektoren muessen gleich gross sein");

    double sum = 0.0;
    for (size_t i = 0; i < n1; ++i) {
        double v1 = (m1.get_Size().rows == 1) ? m1[0][i] : m1[i][0];
        double v2 = (m2.get_Size().rows == 1) ? m2[0][i] : m2[i][0];
        sum += (v1 - v2) * (v1 - v2);
    }

    return sum / n1;
}

double Metrik::mse(const DataMatrix& d1, const DataMatrix& d2) {
    return mse(Matrix(d1),Matrix(d2));
}

double Metrik::rmse(const Matrix& m1, const Matrix& m2) {
    return std::sqrt(mse(m1,m2));
}

double Metrik::rmse(const DataMatrix& d1, const DataMatrix& d2) {
    return std::sqrt(mse(d1,d2));
}

double Metrik::mae(const Matrix& m1, const Matrix& m2) {
    size_t n1 = (m1.get_Size().rows == 1) ? m1.get_Size().cols : m1.get_Size().rows;
    size_t n2 = (m2.get_Size().rows == 1) ? m2.get_Size().cols : m2.get_Size().rows;
    
    if (n1 != n2)
        throw std::runtime_error("Vektoren muessen gleich gross sein");

    double sum = 0.0;
    for (size_t i = 0; i < n1; ++i) {
        double v1 = (m1.get_Size().rows == 1) ? m1[0][i] : m1[i][0];
        double v2 = (m2.get_Size().rows == 1) ? m2[0][i] : m2[i][0];
        sum += std::abs(v1 - v2);
    }

    return sum / n1;
}

double Metrik::mae(const DataMatrix& d1, const DataMatrix& d2) {
    return mae(Matrix(d1), Matrix(d2));
}

int Metrik::klassifikationsfehler(const DataMatrix& d1, const DataMatrix& d2) {
    if(d1.get_Size() != d2.get_Size() || !d1.is_Vector()) {
        throw std::runtime_error("Daten müssen gleich Gross sein und ein Vector"); 
    }
    std::vector<std::string> v_1 = d1.get_Raw()[0]->get_Daten_as_String();
    std::vector<std::string> v_2 = d2.get_Raw()[0]->get_Daten_as_String();

    int fehler = 0;

    for(std::size_t i = 0; i < v_1.size(); ++i) {
        fehler = (v_1[i] == v_2[i]) ? fehler : fehler + 1;
    }
    return fehler;
}

double Metrik::accuracy(const DataMatrix& d1, const DataMatrix& d2) {
    if(d1.get_Size() != d2.get_Size() || !d1.is_Vector()) {
        throw std::runtime_error("Daten müssen gleich Gross sein und ein Vector");
    }
    int richtig = 0;
    std::vector<std::string> v_1 = d1.get_Raw()[0]->get_Daten_as_String();
    std::vector<std::string> v_2 = d2.get_Raw()[0]->get_Daten_as_String();
    for(std::size_t i = 0; i < v_1.size(); ++i) {
        richtig = (v_1[i] == v_2[i]) ? richtig + 1 : richtig;
    }
    return (float) richtig / v_1.size();
}

double Metrik::euclidean(const double* x1, const double* x2, std::size_t size) {
    double sum = 0.0;
    for(std::size_t i = 0; i < size; ++i) {
        sum += (x1[i] - x2[i]) * (x1[i] - x2[i]);
    }
    return std::sqrt(sum);
}

double Metrik::manhattan(const double* x1, const double* x2, std::size_t size) {
    double sum = 0.0;
    for(std::size_t i = 0; i < size; ++i) {
        sum += std::abs(x1[i] - x2[i]);
    }
    return sum;
}

double Metrik::max_metrik(const double* x1, const double* x2, std::size_t size) {
    double max = 0.0;
    for(std::size_t i = 0; i < size; ++i) {
        max = (max < std::abs(x1[i]- x2[i])) ? std::abs(x1[i] - x2[i]) : max;
    }
    return max;
}


// So programmiert dass der zweite Vektor der wirkliche ist, muss später noch verbessert werden
DataMatrix Metrik::recall(const DataMatrix& predicted, const DataMatrix& actual) {
    if(!predicted.is_Vector() || !actual.is_Vector() || predicted.get_Size() != actual.get_Size()) throw std::runtime_error("Vektoren bei der Recall auswertung muessen gleich gross sein und auch reine Vektoren sein");
    
    auto[correct_classified_classes, all_classes_count, predicted_classes_count, header_, recalls] = get_maps(predicted, actual);

    for (const auto& [key, count] : predicted_classes_count) {
        all_classes_count.try_emplace(key, 0);
    }

    for (const auto& [key, actual_count] : all_classes_count) {
        double recall = actual_count != 0
            ? static_cast<double>(correct_classified_classes[key]) / actual_count
            : 0.0;

        recalls.push_back(std::make_unique<TypedSpalte<double>>(
            std::vector<double>{recall}, Column_Type::Double));
        header_.push_back(key);
    }

    DataMatrix d(header_, std::move(recalls));
    return d;
}

DataMatrix Metrik::precision(const DataMatrix& predicted, const DataMatrix& actual) {
    if(!predicted.is_Vector() || !actual.is_Vector() || predicted.get_Size() != actual.get_Size()) throw std::runtime_error("Vektoren bei der Precision auswertung muessen gleich gross sein und auch reine Vektoren sein");
    
    auto[correct_classified_classes, all_classes_count, predicted_classes_count, header_, precisions] = get_maps(predicted, actual);

    for (const auto& [key, count] : predicted_classes_count) {
        all_classes_count.try_emplace(key, 0);  
    }
    for(auto& [key, val] : all_classes_count){
        std::vector<double> temp;

        if(predicted_classes_count[key] != 0) {
            temp.push_back(static_cast<double>(correct_classified_classes[key])/predicted_classes_count[key]);
        }
        else {
            temp.push_back(0);
        }
        
        precisions.push_back(std::make_unique<TypedSpalte<double>>(std::move(temp), Column_Type::Double));
        header_.push_back(key);
    }
    DataMatrix d(header_, std::move(precisions));
    return d;
}

std::tuple<std::unordered_map<std::string, std::size_t>, std::unordered_map<std::string, std::size_t>, std::unordered_map<std::string, std::size_t>, std::vector<std::string>, std::vector<std::unique_ptr<Spalte>>> get_maps(const DataMatrix& predicted, const DataMatrix& actual) {
    std::vector<std::string> predicted_vec = predicted.get_Column_as_String_vec(0);
    std::vector<std::string> actual_vec = actual.get_Column_as_String_vec(0);

    std::unordered_map<std::string, std::size_t> correct_classified_classes;
    std::unordered_map<std::string, std::size_t> all_classes_count;
    std::unordered_map<std::string, std::size_t> predicted_classes_count;

    for(std::size_t i = 0; i < predicted_vec.size(); ++i) {
        ++all_classes_count[actual_vec[i]];
        ++predicted_classes_count[predicted_vec[i]];
        if(predicted_vec[i] == actual_vec[i]) ++correct_classified_classes[predicted_vec[i]];
    }

    std::vector<std::unique_ptr<Spalte>> temp_matrix;
    temp_matrix.reserve(all_classes_count.size());

    std::vector<std::string> header_;
    header_.reserve(all_classes_count.size());
    
    return {correct_classified_classes, all_classes_count, predicted_classes_count, header_, std::move(temp_matrix)};
}

DataMatrix Metrik::f1_score(const DataMatrix& predicted, const DataMatrix& actual) {
    if(!predicted.is_Vector() || !actual.is_Vector() || predicted.get_Size() != actual.get_Size()) throw std::runtime_error("Vektoren bei der F1_Score auswertung muessen gleich gross sein und auch reine Vektoren sein");

    auto[correct_classified_classes, all_classes_count, predicted_classes_count, header_, f1_scores] = get_maps(predicted, actual);

    for (const auto& [key, count] : predicted_classes_count) {
        all_classes_count.try_emplace(key, 0);  
    }

    for(auto[key, val] : all_classes_count) {
        std::vector<double> temp;

        temp.push_back(static_cast<double>(2 * correct_classified_classes[key])/(all_classes_count[key] + predicted_classes_count[key]));
    
        f1_scores.push_back(std::make_unique<TypedSpalte<double>>(std::move(temp), Column_Type::Double));
        header_.push_back(key);
    }
    return DataMatrix(header_, std::move(f1_scores));
}