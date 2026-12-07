#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef RASH_ENABLE_CUDA
#include "../../backend/cuda_layers.hpp"
#endif
#include "backward.hpp"

namespace rash::nn::criterion {

namespace criterion_detail {

inline int crossEntropyClasses(const Tensor& logits, std::size_t labels) {
    const auto& values = *logits.impl;
    if (values.ndim() == 0 || values.elements() == 0) {
        throw std::invalid_argument("Cross-entropy requires nonempty logits with a class axis");
    }
    const int classes = values.size(-1);
    if (labels != values.elements() / classes) {
        throw std::invalid_argument("Expected one cross-entropy label per row");
    }
    return classes;
}

inline std::size_t classIndex(double label, int classes) {
    if (!(label >= 0.0 && label < classes) || std::trunc(label) != label) {
        throw std::out_of_range("Cross-entropy requires integer class indices within the class axis");
    }
    return static_cast<std::size_t>(label);
}

inline std::size_t classIndex(int label, int classes) {
    if (label < 0 || label >= classes) {
        throw std::out_of_range("Cross-entropy label is outside the class axis");
    }
    return static_cast<std::size_t>(label);
}

template <bool Validated = false, class Label>
Tensor crossEntropyHost(const Tensor& logits, const std::vector<Label>& labels, int classCount) {
    const auto& values = logits.impl->hostData();
    const auto classes = static_cast<std::size_t>(classCount);
    const auto rows = labels.size();
    const bool track = detail::recordOperation(logits.impl->requiresGrad);
    TensorMeta gradient;
    if (track) gradient = TensorMeta(values.shape());
    double total = 0.0;
    for (std::size_t row = 0; row < rows; ++row) {
        const auto target = Validated ? static_cast<std::size_t>(labels[row]) : classIndex(labels[row], classCount);
        const auto base = row * classes;
        const auto* scores = values.rawData.data() + base;
        const double maximum = *std::max_element(scores, scores + classes);
        double denominator = 0.0;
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
    if (track) attachLossGradient(loss, logits, std::move(gradient));
    return loss;
}

inline std::vector<double> encodeLabels(const std::vector<int>& labels, int classes) {
    std::vector<double> values;
    values.reserve(labels.size());
    for (int label : labels) values.push_back(static_cast<double>(classIndex(label, classes)));
    return values;
}

#ifdef RASH_ENABLE_CUDA
inline Tensor crossEntropyDevice(const Tensor& logits, const detail::cuda::Buffer& labels,
                                 int classes, bool validated) {
    return deviceLoss(logits, "cross entropy", [&](auto& output, auto* derivative) {
        detail::cuda::crossEntropy(logits.impl->deviceData(), labels, output, derivative, classes, validated);
    });
}
#endif

}  // namespace criterion_detail

/// Immutable class indices validated for a fixed class count and reusable across batches or steps.
class CrossEntropyLabels {
public:
    CrossEntropyLabels(const std::vector<int>& labels, int classes)
        : classes_(checkedClasses(classes)), indices_(makeIndices(labels, classes_)) {}

    CrossEntropyLabels& to_gpu(int index = 0) {
        indices_.to_gpu(index);
        return *this;
    }

    CrossEntropyLabels& to_cpu() {
        indices_.to_cpu();
        return *this;
    }

    int device_idx() const noexcept { return indices_.device_idx(); }

private:
    friend Tensor crossEntropy(const Tensor&, const CrossEntropyLabels&);

    static int checkedClasses(int classes) {
        if (classes <= 0) throw std::invalid_argument("Cross-entropy class count must be positive");
        return classes;
    }

    static Tensor makeIndices(const std::vector<int>& labels, int classes) {
        if (labels.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
            throw std::length_error("Cross-entropy labels exceed the range of int indexing");
        }
        return Tensor(criterion_detail::encodeLabels(labels, classes), {static_cast<int>(labels.size())},
                      false, "cross entropy labels");
    }

    int classes_;
    Tensor indices_;
};

/// Mean cross-entropy with one class index per row of the final axis.
inline Tensor crossEntropy(const Tensor& logits, const std::vector<int>& labels) {
    const int classes = criterion_detail::crossEntropyClasses(logits, labels.size());
#ifdef RASH_ENABLE_CUDA
    if (logits.device_idx() >= 0) {
        const auto values = criterion_detail::encodeLabels(labels, classes);
        detail::cuda::Buffer device(logits.device_idx(), values.size());
        device.upload(values.data());
        return criterion_detail::crossEntropyDevice(logits, device, classes, true);
    }
#endif
    return criterion_detail::crossEntropyHost(logits, labels, classes);
}

/// Prepared labels provide a resident, already validated path for repeated GPU steps.
inline Tensor crossEntropy(const Tensor& logits, const CrossEntropyLabels& labels) {
    const auto& indices = *labels.indices_.impl;
    const int classes = criterion_detail::crossEntropyClasses(logits, indices.elements());
    if (classes != labels.classes_) throw std::invalid_argument("Prepared labels use a different class count");
    if (logits.device_idx() != labels.device_idx()) {
        throw std::invalid_argument("Logits and prepared cross-entropy labels must use the same device");
    }
#ifdef RASH_ENABLE_CUDA
    if (logits.device_idx() >= 0) {
        return criterion_detail::crossEntropyDevice(logits, indices.deviceData(), classes, true);
    }
#endif
    return criterion_detail::crossEntropyHost<true>(logits, indices.hostData().rawData, classes);
}

/// Tensor labels are fixed data. Deduction preserves vector calls with braced class indices.
template <class Labels, std::enable_if_t<std::is_same_v<std::decay_t<Labels>, Tensor>, int> = 0>
Tensor crossEntropy(const Tensor& logits, const Labels& labels) {
    const int classes = criterion_detail::crossEntropyClasses(logits, labels.impl->elements());
    if (logits.device_idx() != labels.device_idx()) {
        throw std::invalid_argument("Logits and cross-entropy label tensors must use the same device");
    }
#ifdef RASH_ENABLE_CUDA
    if (logits.device_idx() >= 0) {
        return criterion_detail::crossEntropyDevice(logits, labels.impl->deviceData(), classes, false);
    }
#endif
    return criterion_detail::crossEntropyHost(logits, labels.impl->hostData().rawData, classes);
}

}  // namespace rash::nn::criterion
