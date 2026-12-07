#pragma once

#include <cstddef>
#include <memory>
#include <utility>

#include "../../tensor.hpp"

namespace rash::nn::criterion::criterion_detail {

inline void attachLossGradient(Tensor& loss, const Tensor& prediction, TensorMeta gradient) {
    loss.impl->prev = {prediction.impl};
    loss.impl->_backward = [gradient = std::move(gradient)](const TensorImpl& node, const TensorMeta& incoming) mutable {
        auto& parent = *node.prev[0];
        if (!parent.requiresGrad) return;

        const double scale = incoming.rawData[0];
        auto& saved = gradient.rawData;
        if (parent.hasGradient() && parent.grad.hasSameShape(gradient)) {
            parent.accumulateGradientValues([&](std::size_t i) { return saved[i] * scale; });
            return;
        }

        // Each loss callback runs once, so the saved buffer can become the parent's gradient.
        if (scale != 1.0) {
            for (double& value : saved) value *= scale;
        }
        parent.accumulateGrad(std::move(gradient));
    };
}

#ifdef RASH_ENABLE_CUDA
template <class Evaluate>
Tensor deviceLoss(const Tensor& prediction, const char* tag, Evaluate evaluate) {
    const auto& values = prediction.impl->deviceData();
    const bool track = detail::recordOperation(prediction.impl->requiresGrad);
    detail::cuda::Buffer output(values.device(), 1);
    auto derivative = track ? std::make_shared<detail::cuda::Buffer>(values.device(), values.size()) : nullptr;
    evaluate(output, derivative.get());
    auto loss = Tensor::fromDevice({1}, std::move(output), track, tag);
    if (track) {
        loss.impl->prev = {prediction.impl};
        loss.impl->setCudaBackward([saved = std::move(derivative)](const TensorImpl& node,
                                                                 const detail::cuda::Buffer& incoming) {
            auto& parent = *node.prev[0];
            if (parent.requiresGrad) parent.accumulateDeviceLossGradient(*saved, incoming);
        });
    }
    return loss;
}
#endif

}  // namespace rash::nn::criterion::criterion_detail
