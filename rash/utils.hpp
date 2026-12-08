#pragma once

#include <cstddef>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

/**
 * @brief Generates a range of integers from startIndex to endIndex.
 */
inline std::vector<int> arange(int startIndex, int endIndex) {
    if (endIndex <= startIndex) return {};
    std::vector<int> v(static_cast<std::size_t>(static_cast<long long>(endIndex) - startIndex));
    std::iota(v.begin(), v.end(), startIndex);

    return v;
}

/**
 * @brief Prints a vector of integers.
 */
inline void printVec(const std::vector<int>& vec) {
    std::cout << "[ ";
    for (std::size_t i = 0; i < vec.size(); ++i) {
        if (i != 0) std::cout << ", ";
        std::cout << vec[i];
    }
    std::cout << " ]\n";
}

/// Format a vector of integers for use inside a larger message.
inline std::string formatVec(const std::vector<int>& vec) {
    std::string text = "[";
    for (std::size_t i = 0; i < vec.size(); ++i) {
        if (i != 0) text += ", ";
        text += std::to_string(vec[i]);
    }
    text += "]";
    return text;
}
