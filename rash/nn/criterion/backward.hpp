#pragma once

#include <cstddef>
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
            auto& accumulated = parent.grad.rawData;
            for (std::size_t i = 0; i < saved.size(); ++i) {
                const double contribution = saved[i] * scale;
                accumulated[i] += contribution;
            }
            return;
        }

        // Each loss callback runs once, so the saved buffer can become the parent's gradient.
        if (scale != 1.0) {
            for (double& value : saved) value *= scale;
        }
        parent.accumulateGrad(std::move(gradient));
    };
}

}  // namespace rash::nn::criterion::criterion_detail
