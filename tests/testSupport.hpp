#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <iomanip>
#include <initializer_list>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../rash/tensorMeta.hpp"

namespace rash_test {

inline void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

inline void expectNear(double actual, double expected, const std::string& context, double tolerance = 1e-9) {
    if (actual == expected || (std::isnan(actual) && std::isnan(expected))) return;
    if (std::isfinite(actual) && std::isfinite(expected) &&
        std::abs(actual - expected) <= tolerance * std::max(1.0, std::abs(expected))) {
        return;
    }
    std::ostringstream message;
    message << std::setprecision(17) << context << " expected " << expected << ", got " << actual;
    throw std::runtime_error(message.str());
}

inline void expect(const rash::TensorMeta& actual, const std::vector<int>& shape,
                   const std::vector<double>& values) {
    const auto actualShape = actual.shape();
    if (actualShape != shape) {
        const auto format = [](const std::vector<int>& dimensions) {
            std::string result = "{";
            for (std::size_t i = 0; i < dimensions.size(); ++i) {
                if (i) result += ", ";
                result += std::to_string(dimensions[i]);
            }
            return result + "}";
        };
        throw std::runtime_error("Expected shape " + format(shape) + ", got " + format(actualShape));
    }
    require(actual.rawData.size() == values.size(), "Unexpected payload size");
    for (std::size_t i = 0; i < values.size(); ++i) {
        expectNear(actual.rawData[i], values[i], "Element " + std::to_string(i));
    }
}

template <typename Error, typename Function>
void expectError(Function function, const char* message) {
    try {
        function();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error(message);
}

struct Case {
    const char* name;
    void (*run)();
};

inline int runCases(std::initializer_list<Case> cases) {
    std::size_t failed = 0;
    for (const auto& test : cases) {
        try {
            test.run();
        } catch (const std::exception& error) {
            ++failed;
            std::cerr << test.name << " failed. " << error.what() << '\n';
        }
    }
    std::cout << cases.size() - failed << " of " << cases.size() << " cases passed\n";
    return failed == 0 ? 0 : 1;
}

}  // namespace rash_test
