#pragma once
#include <string>
#include <cstddef>
#include <typeinfo>
#include <vector>
#include <iostream>
#include <concepts>
#include <stdexcept>
#include "Column_Type.h"
#include <memory>
#include <functional>


template<typename T>
constexpr Column_Type get_Type_From_Datatype();

class Spalte {
    public:
        virtual ~Spalte() = default;
        virtual std::string typName() const = 0;
        virtual size_t size() const = 0;
        virtual void print_Spalte() const = 0;
        virtual bool is_Number() const = 0;
        virtual void print_Element(int pos) const = 0;
        virtual void remove_Element(int pos) = 0;
        virtual std::vector<double> get_Daten_as_Doubles() const = 0;
        virtual double get_Element_as_Double(std::size_t index) const = 0;
        virtual std::string get_Element_as_String(std::size_t index) const = 0;
        virtual std::vector<std::string> get_Daten_as_String() const = 0;
        virtual Column_Type get_Type() const = 0;
        virtual std::unique_ptr<Spalte> select_rows(const std::vector<size_t>& indicies) const = 0;
        virtual void append(const Spalte& other) = 0;
};

template<typename T>
class TypedSpalte : public Spalte {
    public:
        TypedSpalte() = default;
        explicit TypedSpalte(const std::vector<T>& daten, const Column_Type& type) : daten_(daten), column_type(type) {} 
        explicit TypedSpalte(std::vector<T>&& daten, const Column_Type& type) : daten_(std::move(daten)), column_type(type) {}
        explicit TypedSpalte(std::size_t size, const Column_Type& type) : daten_(size), column_type(type) {}
        explicit TypedSpalte(const std::vector<T>& daten) : daten_(daten) {
            column_type = get_Type_From_Datatype<T>();
        }
        std::string typName() const override { return typeid(T).name(); }
        size_t size() const override { return daten_.size(); }
        void add_data(const T& newValue) {
            daten_.push_back(newValue);
        }
        typename std::vector<T>::reference operator[](std::size_t index) {
            return daten_.at(index);
        }

        typename std::vector<T>::const_reference operator[](std::size_t index) const {
            return daten_.at(index);
        }
        void print_Spalte() const override {
            for (const T& item : daten_)
            {
                std::cout << item << std::endl;
            }
            
        }
        void change_Element(const T& el, int pos) {
            daten_[pos] = el;
        }
        std::vector<T>* get_Raw() {
            return daten_;
        }
        std::vector<T>& get_Raw_Vec() {
            return daten_;
        }
        bool is_Number() const override {
            if constexpr (std::is_arithmetic_v<T>) {
                return true;
            }
            return false;
        }
        void print_Element(int pos) const override {
            std::cout << daten_[pos] << "\t";
        }
        template<typename U>
        auto operator+(const TypedSpalte<U>& other) const -> TypedSpalte<std::common_type_t<T,U>> {
            if(other.size() != this->size()) {
                std::cerr << "Vectoren müssen gleich groß sein" << std::endl;
                return {}; 
            }
            using R = std::common_type_t<T,U>;
            TypedSpalte<R> result(this->size(), get_Type_From_Datatype<R>());
            for(std::size_t i = 0; i < this->size(); ++i) {
                result[i] = (*this)[i] + other[i];
            }
            return result;
        }
        template<typename U> 
        auto operator*(const TypedSpalte<U>& other) const -> TypedSpalte<std::common_type_t<T,U>> {
            if(other.size() != this->size()) {
                std::cerr << "Vectoren müssen gleich groß sein" << std::endl;
                return {}; 
            }
            using R = std::common_type_t<T,U>;
            TypedSpalte<R> result(this->size(), get_Type_From_Datatype<R>());
            for(std::size_t i = 0; i < this->size(); ++i) {
                result[i] = (*this)[i] * other[i];
            }
            return result;
        }
        template<typename U> 
        auto operator-(const TypedSpalte<U>& other) const -> TypedSpalte<std::common_type_t<T,U>> {
            if(other.size() != this->size()) {
                std::cerr << "Vectoren müssen gleich groß sein" << std::endl;
                return {}; 
            }
            using R = std::common_type_t<T,U>;
            TypedSpalte<R> result(this->size(), get_Type_From_Datatype<R>());
            for(std::size_t i = 0; i < this->size(); ++i) {
                result[i] = (*this)[i] - other[i];
            }
            return result;
        }
        template<typename U> 
        auto operator/(const TypedSpalte<U>& other) const -> TypedSpalte<std::common_type_t<T,U>> {
            if(other.size() != this->size()) {
                std::cerr << "Vectoren müssen gleich groß sein" << std::endl;
                return {}; 
            }
            using R = std::common_type_t<T,U>;
            TypedSpalte<R> result(this->size(), get_Type_From_Datatype<R>());
            for(std::size_t i = 0; i < this->size(); ++i) {
                if(other[i] == 0) {
                    std::cout << "Durch 0 teilen" << std::endl;
                    return {};
                }
                result[i] = (*this)[i] / other[i];
            }
            return result;
        }
        template<typename U>
        requires std::integral<U> || std::floating_point<U>
        auto operator*(U value) const -> TypedSpalte<std::common_type_t<T,U>> {
            using R = std::common_type_t<T,U>;
            TypedSpalte<R> result(this->size(), get_Type_From_Datatype<R>());
            for(std::size_t i = 0; i < this->size(); ++i) {
                result[i] = (*this)[i] * value;
            }
            return result;
        }
        template<typename U>
        requires std::integral<U> || std::floating_point<U>
        auto operator/(U value) const -> TypedSpalte<std::common_type_t<T,U>> {
            if(value == 0) {
                std::cout << "Durch 0 teilen" << std::endl;
                return {}; 
            }
            using R = std::common_type_t<T,U>;
            TypedSpalte<R> result(this->size(), get_Type_From_Datatype<R>());
            for(std::size_t i = 0; i < this->size(); ++i) {
                result[i] = (*this)[i] / value;
            }
            return result;
        }
        template<typename U>
        requires std::integral<U> || std::floating_point<U>
        auto operator+(U value) const -> TypedSpalte<std::common_type_t<T,U>> {
            using R = std::common_type_t<T,U>;
            TypedSpalte<R> result(this->size(), get_Type_From_Datatype<R>());
            for(std::size_t i = 0; i < this->size(); ++i) {
                result[i] = (*this)[i] + value;
            }
            return result;
        }
        template<typename U>
        requires std::integral<U> || std::floating_point<U>
        auto operator-(U value) const -> TypedSpalte<std::common_type_t<T,U>> {
            using R = std::common_type_t<T,U>;
            TypedSpalte<R> result(this->size(), get_Type_From_Datatype<R>());
            for(std::size_t i = 0; i < this->size(); ++i) {
                result[i] = (*this)[i] - value;
            }
            return result;
        }
        void remove_Element(int pos) override {
            daten_.erase(daten_.begin() + pos);
        }
        std::vector<double> get_Daten_as_Doubles() const override {
            std::vector<double> num_spalte(daten_.size());
            if constexpr (std::is_arithmetic_v<T>) {
            for(std::size_t i = 0; i < daten_.size(); ++i) {
                num_spalte[i] = static_cast<double>(daten_[i]);
            }
        }
            return num_spalte;
        }
        double get_Element_as_Double(std::size_t index) const override {
            if(index >= daten_.size()) {
                throw std::out_of_range("Index war groesser als die Spalte");
            }
            if constexpr (std::is_arithmetic_v<T>) {
                double ret;
                ret = static_cast<double>(daten_[index]);
                return ret;
            }
            else {
                throw std::runtime_error("Spalte konnte nicht zu double gecastet werden");
            }
        }

        std::string get_Element_as_String(std::size_t index) const override {
            if constexpr (std::is_same_v<T, std::string>) {
                return daten_[index];
            } else {
                return std::to_string(daten_[index]);
            }
        }

        std::vector<std::string> get_Daten_as_String() const {
            if constexpr (std::is_same_v<T, std::string>) {
                return daten_;
            } else {
                std::vector<std::string> ret;
                for(auto val : daten_) {
                    ret.push_back(std::to_string(val));
                }
                return ret;
            }
        }

        Column_Type get_Type() const override {
            return column_type;
        }
        
        std::unique_ptr<Spalte> select_rows(const std::vector<std::size_t>& indicies) const override {
            std::vector<T> result;
            result.reserve(indicies.size());
            for(std::size_t i : indicies) {
                result.push_back(daten_.at(i));
            }
            return std::make_unique<TypedSpalte<T>>(std::move(result), column_type);
        }

        void apply_all(std::function<void(T)> func) {
            for(T eintrag : daten_) {
                func(eintrag);
            }
        }

        void append(const Spalte& other) override {
            const auto& o = dynamic_cast<const TypedSpalte<T>&>(other);
            daten_.insert(daten_.end(), o.daten_.begin(), o.daten_.end());
        }


    private:
        std::vector<T> daten_;
        Column_Type column_type;
};

        


    template<typename T>
    constexpr Column_Type get_Type_From_Datatype() {
        if constexpr (std::is_same_v<T, int>) {
            return Column_Type::Int;
        }
        else if constexpr (std::is_same_v<T, bool>) {
            return Column_Type::Bool;
        }
        else if constexpr (std::is_same_v<T, float> ||std::is_same_v<T, double>) {
            return Column_Type::Double;
        }
        else if constexpr (std::is_same_v<T, std::string>) {
            return Column_Type::String;
        }
        else {
            static_assert(!sizeof(T), "Nicht unterstützer Datentyp");
        }
    }


