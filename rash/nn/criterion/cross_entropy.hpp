#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

#include "backward.hpp"

namespace rash::nn::criterion {

/// Mean cross-entropy for logits and one class index per row of the final axis.
inline Tensor crossEntropy(const Tensor& logits, const std::vector<int>& labels) {
    const auto& values = logits.impl->hostData();
    if (values.ndim() == 0 || values.size(-1) == 0 || values.rawData.empty()) {
        throw std::invalid_argument("Cross-entropy requires nonempty logits with a class axis");
    }
    const auto classes = static_cast<std::size_t>(values.size(-1));
    const auto rows = values.rawData.size() / classes;
    if (labels.size() != rows) throw std::invalid_argument("Expected one cross-entropy label per row");

    const bool track = detail::recordOperation(logits.impl->requiresGrad);
    TensorMeta gradient;
    if (track) gradient = TensorMeta(values.shape());
    double total = 0;
    for (std::size_t row = 0; row < rows; ++row) {
        if (labels[row] < 0 || static_cast<std::size_t>(labels[row]) >= classes) {
            throw std::out_of_range("Cross-entropy label is outside the class axis");
        }
        const auto target = static_cast<std::size_t>(labels[row]);
        const auto base = row * classes;
        const auto* scores = values.rawData.data() + base;
        const double maximum = *std::max_element(scores, scores + classes);
        double denominator = 0;
        for (std::size_t c = 0; c < classes; ++c) {
            const double exponential = std::exp(scores[c] - maximum);
            denominator += exponential;
            if (track) gradient.rawData[base + c] = exponential;
        }
        total += (maximum - scores[target]) + std::log(denominator);
        if (track) {
            for (std::size_t c = 0; c < classes; ++c) {
                auto& value = gradient.rawData[base + c];
                value = (value / denominator - (c == target)) / rows;
            }
        }
    }

    Tensor loss(total / rows, track, "cross entropy");
    if (track) criterion_detail::attachLossGradient(loss, logits, std::move(gradient));
    return loss;
}

}  // namespace rash::nn::criterion
