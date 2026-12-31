#pragma once

#include <vector>
#include <cmath>
#include <functional>

struct Activation {
    using Func = std::function<double(double)>;
    Func f;
    Func df;
};

namespace activations {

    inline double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

    inline const Activation Sigmoid {
        sigmoid,
        [](double x) { double s = sigmoid(x); return s * (1.0 - s); }
    };

    inline const Activation Relu {
        [](double x) { return std::max(0.0, x); },
        [](double x) { return x > 0.0 ? 1.0 : 0.0; }
    };

    inline const Activation LeakyRelu {
        [](double x) { return x < 0.0 ? 0.01 * x : x; },
        [](double x) { return x < 0.0 ? 0.01 : 1.0; }
    };

    inline const Activation Linear {
        [](double x) { return x; },
        [](double) { return 1.0; }
    };

    inline const Activation Gelu {
        [](double x) { return 0.5 * x * (1.0 + std::erf(x / std::sqrt(2.0))); },
        [](double x) {
            double cdf = 0.5 * (1.0 + std::erf(x / std::sqrt(2.0)));
            double pdf = std::exp(-0.5 * x * x) / std::sqrt(2.0 * std::numbers::pi); // C++20, <numbers>
            return cdf + x * pdf;
        }
    };

    inline const Activation Tanh {
        [](double x) { return std::tanh(x); },
        [](double x) { double t = std::tanh(x); return 1.0 - t * t; }
    };

}


