#include "DataMatrix.h"
#include <set>
#include "NumberDataMatrix.h"
#include <stdexcept>
#include <numeric>

bool check_Spalten_size(const std::vector<std::unique_ptr<Spalte>>& vec, std::size_t anzahl) {
    for(auto& el : vec) {
        if (el->size() != anzahl)  {
            return false;
        }
    }
    return true;
}

DataMatrix::DataMatrix(const std::vector<std::string>& titles, std::vector<std::unique_ptr<Spalte>>&& spalten) {
    if(titles.size() != spalten.size()) {
        std::cerr << "Titelanzahl und Spaltenanzahl stimmen nicht überein" << std::endl;
        throw std::runtime_error("Titelanzahl und Spaltenanzahl stimmen nicht überein");
        return;
    }
    eintraegeCount_ = spalten[0]->size();
    if(!check_Spalten_size(spalten, eintraegeCount_)) {
        std::cerr << "Elementanzahl der Spalten muss gleich sein" << std::endl;
        throw std::runtime_error("Elementanzahl der Spalten muss gleich sein");
        return;
    }
    spaltenCount_ = titles.size();
    for(int i = 0; i < spaltenCount_; ++i) {
        if(header_indexes_.contains(titles[i])){
            std::cerr << "Mehmals derselbe Titel" << std::endl;
            throw std::runtime_error("Mehmals derselbe Titel");
            return;
        }
        header_indexes_.emplace(titles[i], i);
        spalten_.push_back(std::move(spalten[i]));
    }
    std::copy(titles.begin(), titles.end(), std::back_inserter(header_));
    update_Matrix_Size();
}

void DataMatrix::print_Matrix_Spalten() const {
    for(int i = 0; i < spaltenCount_; ++i) {
        std::cout << header_[i] << std::endl;
        spalten_[i]->print_Spalte();
    }
}
bool DataMatrix::add_Spalte(const std::vector<std::string>& titles, std::vector<std::unique_ptr<Spalte>>&& spalten) {
    if(titles.size() != spalten.size()) {
        std::cerr << "Anzahl Spaltennamen und Spalten passt nich zusammen" << std::endl;
        return false;
    }
    if(!check_Spalten_size(spalten, eintraegeCount_)) {
        std::cerr << "Elementanzahl der Spalten muss gleich sein" << std::endl;
        return false;
    }
        for(int i = 0; i < titles.size(); ++i) {
            if(header_indexes_.contains(titles[i])) {
                std::cerr << "Doppelter spaltenname" << std::endl;
                return false;
            }
            header_.push_back(titles[i]);
            header_indexes_.emplace(titles[i] , (int)header_.size()-1);
            spalten_.push_back(std::move(spalten[i]));
        }
    spaltenCount_ += titles.size();
    update_Matrix_Size();
    return true;
}
void DataMatrix::show_Spalten_info() const {
    for(int i = 0; i < spaltenCount_ ; ++i) {
        std::cout << header_[i] << " Number: " << (spalten_[i]->is_Number() ? "Ja" : "Nein") << std::endl;
    }
}
DataMatrix DataMatrix::remove_Spalte(const std::string& name) {
    if(std::find(header_.begin(), header_.end(), name) == header_.end()) {
        std::cerr << "Spalte nicht gefunden" << std::endl;
        throw std::runtime_error("Spalte nicht gefunden");
    }
    std::vector<std::unique_ptr<Spalte>> ret_vec;
    std::string title;
    std::size_t offset = header_indexes_.at(name);
    ret_vec.push_back(std::move(spalten_.at(offset)));
    title = header_.at(offset);
    header_.erase(header_.begin() + offset);
    spalten_.erase(spalten_.begin() + offset);
    header_indexes_.erase(name);
    for(auto it = header_indexes_.begin(); it != header_indexes_.end(); ++it) {
        if(it->second > offset) {
            it->second--;
        }
    }
    spaltenCount_--;
    update_Matrix_Size();
    DataMatrix ret({title}, std::move(ret_vec));
    return ret;
}
void DataMatrix::print_Matrix() const {
    for(const std::string& name : header_) {
        std::cout << name << "\t";
    }
    std::cout << std::endl;
    for(int i = 0; i < eintraegeCount_; ++i) {
        for(int j = 0; j < spaltenCount_; ++j) {
            spalten_[j]->print_Element(i);
        }
        std::cout << std::endl;
    }
    std::cout << std::endl;
}
bool DataMatrix::add_Spalte_from_existing(const std::string& title, std::unique_ptr<Spalte>&& spalte_neu) {
    if(std::find(header_.begin(), header_.end(), title) != header_.end()) {
        std::cout << "Doppelter Spaltenname" << std::endl;
        return false;
    }
    header_indexes_.emplace(title,spaltenCount_);
    header_.push_back(title);
    spalten_.push_back(std::move(spalte_neu));
    spaltenCount_++;
    update_Matrix_Size();
    return true;
}
bool DataMatrix::only_Numbers() const {
    for(auto& spalte : spalten_) {
        if(!spalte->is_Number()) return false;
    }
    return true;
}

void DataMatrix::print_header_indexes() const {
    for(auto [text, index] : header_indexes_) {
        std::cout << text << " " << index << std::endl;
    }
}

int DataMatrix::get_Spaltencount() const {
    return spaltenCount_;
}

int DataMatrix::get_Eintraegecount() const {
    return eintraegeCount_;
}

void DataMatrix::remove_if(std::function<bool(int zeilenindex)> predicate) {
    for(int i = eintraegeCount_ -1; i >= 0; --i) {
        if(predicate(i)) {
            for(auto& spalte : spalten_) {
                spalte->remove_Element(i);
            }
            --eintraegeCount_;
        }
    }
    update_Matrix_Size();
}

const std::vector<std::string>& DataMatrix::get_Header() const {
    return header_;
}

void DataMatrix::update_Matrix_Size() {
    matrix_size_.rows = eintraegeCount_;
    matrix_size_.cols = spaltenCount_;
}
const std::vector<std::unique_ptr<Spalte>>& DataMatrix::get_Raw() const {
    return spalten_;
}

Matrix_Size DataMatrix::get_Size() const {
    return matrix_size_;
}

bool DataMatrix::is_Vector() const {
    return (matrix_size_.cols == 1 || matrix_size_.rows == 1);
}

DataMatrix DataMatrix::get_Spalte_as_Matrix_and_Drop(const std::string& name) {
    if(std::find(header_.begin(), header_.end(), name) == header_.end()) {
        std::cerr << "Spalte nicht gefunden" << std::endl;
        throw std::runtime_error("Spalte nicht gefunden");
    }
    std::vector<std::unique_ptr<Spalte>> temp_vec;
    std::size_t index = header_indexes_.at(name);
    temp_vec.push_back(std::move(spalten_.at(index)));
    spalten_.erase(spalten_.begin() + index);
    header_.erase(header_.begin() + index);
    header_indexes_.erase(name);
    spaltenCount_--;
    matrix_size_.cols--;
    for(auto& [key, val] : header_indexes_) {
        if(val > index) val--;
    }
    DataMatrix result({name}, std::move(temp_vec));
    return result;
}

std::vector<std::string> DataMatrix::get_Column_as_String_vec(const std::string& title) const {
    auto it = header_indexes_.find(title);
    if(it == header_indexes_.end()) {
        throw std::runtime_error("Spalte konnte nicht gefunden werden");
    }
    return get_Column_as_String_vec(it->second);
}

std::vector<std::string> DataMatrix::get_Column_as_String_vec(std::size_t index) const {
    if(index >= spalten_.size()) {
        throw std::out_of_range("Index war zu gross");
    }
    return spalten_[index]->get_Daten_as_String();
}

void DataMatrix::one_hot_encode(const std::string& column, const std::vector<std::string>& eligible_cols) {
    auto it = header_indexes_.find(column);
    if (it == header_indexes_.end()) throw std::runtime_error("Spalte konnte nicht gefunden werden");

    std::size_t index = it->second;
    std::vector<std::string> vec = get_Column_as_String_vec(index);
    std::set<std::string> found_cols(vec.begin(), vec.end());

    std::vector<std::string> categories = eligible_cols.empty()
        ? std::vector<std::string>(found_cols.begin(), found_cols.end())
        : eligible_cols;

    std::vector<std::vector<bool>> new_cols(categories.size(), std::vector<bool>(vec.size()));

    std::unordered_map<std::string, std::size_t> cat_idx;
    for (std::size_t j = 0; j < categories.size(); ++j) {
        cat_idx[categories[j]] = j;
    }

    for (std::size_t i = 0; i < vec.size(); ++i) {
        auto hit = cat_idx.find(vec[i]);
        if (hit != cat_idx.end()) {
            new_cols[hit->second][i] = true;
        }
    }

    categories = get_new_Headers(column, categories);
    remove_Spalte(column);
    add_Spalte(categories, std::move(get_new_cols_from_one_hot(std::move(new_cols))));
}

std::vector<std::string> DataMatrix::get_new_Headers(const std::string& column, std::vector<std::string>& new_headers) const {
    for(auto& title : new_headers) {
        title = column + " : " + title;
    }
    return new_headers;
}

std::vector<std::unique_ptr<Spalte>> DataMatrix::get_new_cols_from_one_hot(const std::vector<std::vector<bool>>&& new_cols) const {
    std::vector<std::unique_ptr<Spalte>> cols_to_add;
    cols_to_add.reserve(new_cols.size());
    for(auto& col : new_cols) {
        cols_to_add.push_back(std::make_unique<TypedSpalte<bool>>(std::move(col), Column_Type::Bool));
    }
    return cols_to_add;
}

void DataMatrix::print_Header() const {
    for(auto& col : header_) {
        std::cout << col << "\t";
    }
    std::cout << std::endl;
}

DataMatrix DataMatrix::combine(const std::vector<DataMatrix>& matricies, std::size_t skip) {
    if(matricies.empty()) throw std::runtime_error("Vektor beim Matrizenkombinieren war leer");
    if(matricies.size() < 2 || skip >= matricies.size()) throw std::logic_error("Ungültiger skip-Index");
    
    std::size_t first_index = skip == 0 ? 1 : 0;

    std::size_t cols = matricies[first_index].get_Spaltencount();
    std::vector<Column_Type> column_type_mat1(cols);
    
    for(std::size_t i = 0; i < cols; ++i) {
        column_type_mat1[i] = matricies[first_index].spalten_[i]->get_Type();
    }
    
    for(const DataMatrix& mat : matricies) {
        if(mat.get_Spaltencount() != cols) throw std::logic_error("Matrizen haben nicht dieselbe Anzahl an Spalten");
        if(mat.get_Header() != matricies[first_index].get_Header()) throw std::logic_error("Header passen nicht zusammen");
        for(std::size_t i = 0; i < cols; ++i) {
            if(column_type_mat1[i] != mat.spalten_[i]->get_Type()) throw std::logic_error("Matrizen haben unterschiedliche Spaltentypen");
        }
    }

    std::vector<std::size_t> alle(matricies[first_index].get_Eintraegecount());
    std::iota(alle.begin(), alle.end(), 0);

    std::vector<std::unique_ptr<Spalte>> result;
    for(std::size_t i = 0; i < cols; ++i) {
        auto spalte = matricies[first_index].spalten_[i]->select_rows(alle);
        for(std::size_t m = first_index + 1; m < matricies.size(); ++m) {
            if(m != skip) spalte->append(*matricies[m].spalten_[i]);
        }
        result.push_back(std::move(spalte));
    }

    return DataMatrix(matricies[first_index].get_Header(), std::move(result));
}


