#pragma once

#include <cmath>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <utility>

#include "backward.hpp"

namespace rash::nn::criterion {

namespace criterion_detail {

/// Average an elementwise loss and save only the prediction derivative needed by backward.
template <typename Evaluate>
inline Tensor meanPointwiseLoss(const Tensor& prediction, const Tensor& target, const char* name, Evaluate evaluate) {
    const auto& inputs = prediction.impl->hostData();
    const auto& targets = target.impl->hostData();
    const auto count = inputs.rawData.size();
    if (count == 0 || !inputs.hasSameShape(targets)) {
        throw std::invalid_argument("Loss requires nonempty prediction and target tensors of the same shape");
    }

    const bool track = detail::recordOperation(prediction.impl->requiresGrad);
    TensorMeta gradient;
    if (track) gradient = TensorMeta(inputs.shape());
    double total = 0;
    const double inverseCount = 1.0 / count;
    for (std::size_t i = 0; i < count; ++i) {
        double* derivative = track ? &gradient.rawData[i] : nullptr;
        total += evaluate(inputs.rawData[i], targets.rawData[i], derivative);
        if (derivative) *derivative *= inverseCount;
    }

    Tensor loss(total * inverseCount, track, name);
    if (track) criterion_detail::attachLossGradient(loss, prediction, std::move(gradient));
    return loss;
}

}  // namespace criterion_detail

/// Mean squared error over all elements. The target is treated as fixed data.
inline Tensor meanSquaredError(const Tensor& prediction, const Tensor& target) {
#ifdef RASH_ENABLE_CUDA
    if (prediction.device_idx() != target.device_idx()) {
        throw std::invalid_argument("Prediction and target must be on the same device");
    }
    if (prediction.device_idx() >= 0) {
        const auto& values = prediction.impl->deviceData();
        if (!values.size() || prediction.shape() != target.shape()) {
            throw std::invalid_argument("Loss requires nonempty prediction and target tensors of the same shape");
        }
        const bool track = detail::recordOperation(prediction.impl->requiresGrad);
        detail::cuda::Buffer output(values.device(), 1);
        auto derivative = track ? std::make_shared<detail::cuda::Buffer>(values.device(), values.size()) : nullptr;
        detail::cuda::meanSquaredError(values, target.impl->deviceData(), output, derivative.get());
        auto loss = Tensor::fromDevice({1}, std::move(output), track, "mean squared error");
        if (track) {
            loss.impl->prev = {prediction.impl};
            loss.impl->setCudaBackward([saved = std::move(derivative)](
                                           const TensorImpl& node, const detail::cuda::Buffer& incoming) {
                detail::cuda::Buffer gradient(saved->device(), saved->size());
                detail::cuda::scale(*saved, gradient, incoming);
                node.prev[0]->accumulateDeviceGradient(std::move(gradient));
            });
        }
        return loss;
    }
#endif
    return criterion_detail::meanPointwiseLoss(prediction, target, "mean squared error",
        [](double value, double expected, double* derivative) {
            const double error = value - expected;
            if (derivative) *derivative = 2.0 * error;
            return error * error;
        });
}

/// Mean absolute error over all elements, with a zero gradient at an exact match.
inline Tensor meanAbsoluteError(const Tensor& prediction, const Tensor& target) {
    return criterion_detail::meanPointwiseLoss(prediction, target, "mean absolute error",
        [](double value, double expected, double* derivative) {
            const double error = value - expected;
            if (derivative) *derivative = (error > 0.0) - (error < 0.0);
            return std::abs(error);
        });
}

/// Mean binary cross-entropy on raw logits and target probabilities in [0, 1].
inline Tensor binaryCrossEntropyWithLogits(const Tensor& logits, const Tensor& target) {
    return criterion_detail::meanPointwiseLoss(logits, target, "binary cross entropy with logits",
        [](double logit, double expected, double* derivative) {
            if (!(expected >= 0.0 && expected <= 1.0)) {
                throw std::invalid_argument("Binary cross-entropy targets must be in [0, 1]");
            }

            const double exponential = std::exp(-std::abs(logit));
            if (derivative) {
                const double tail = exponential / (1.0 + exponential);
                *derivative = logit >= 0.0 ? (1.0 - expected) - tail : tail - expected;
            }
            const double linear = logit >= 0.0 ? (1.0 - expected) * logit : -expected * logit;
            return linear + std::log1p(exponential);
        });
}

}  // namespace rash::nn::criterion
