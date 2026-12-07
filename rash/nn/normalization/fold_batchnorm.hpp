#pragma once

#include <cmath>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "../convolution/conv1d.hpp"
#include "../convolution/conv2d.hpp"
#include "../linear.hpp"
#include "batchnorm.hpp"

namespace rash::nn {
namespace normalization_detail {

struct BatchNormFold {
    template <typename Layer>
    static std::unique_ptr<Layer> snapshot(const Layer& layer, const BatchNorm& norm) {
        static_assert(std::is_same_v<Layer, Linear> || std::is_same_v<Layer, Conv1d> ||
                      std::is_same_v<Layer, Conv2d>, "BatchNorm folding requires Linear, Conv1d, or Conv2d");
        auto weight = layer.weight().fetchData();
        auto bias = layer.bias().fetchData();
        if (bias.size(0) != norm.channels_) {
            throw std::invalid_argument("BatchNorm channels must match the preceding layer's output features");
        }
        const auto& scale = norm.weight_.impl->hostData().rawData;
        const auto& offset = norm.bias_.impl->hostData().rawData;
        const auto& means = norm.runningMean_.impl->hostData().rawData;
        const auto& variances = norm.runningVariance_.impl->hostData().rawData;

        constexpr bool linear = std::is_same_v<Layer, Linear>;
        const auto channels = static_cast<std::size_t>(norm.channels_);
        const auto width = weight.rawData.size() / channels;
        for (std::size_t channel = 0; channel < channels; ++channel) {
            const double gain = scale[channel] / std::sqrt(variances[channel] + norm.epsilon_);
            bias.rawData[channel] = (bias.rawData[channel] - means[channel]) * gain + offset[channel];
            for (std::size_t i = 0; i < width; ++i) {
                weight.rawData[linear ? i * channels + channel : channel * width + i] *= gain;
            }
        }
        if constexpr (linear) {
            return std::unique_ptr<Layer>(new Layer(std::move(weight), std::move(bias)));
        } else {
            return std::unique_ptr<Layer>(new Layer(layer, std::move(weight), std::move(bias)));
        }
    }
};

}  // namespace normalization_detail

/// Build an inference-only snapshot for a channel-first layer followed immediately by BatchNorm.
/// Linear uses a rank-two [batch, features] tensor for compatibility with BatchNorm's channel axis.
template <typename Layer>
std::unique_ptr<Layer> foldBatchNorm(const Layer& layer, const BatchNorm& norm) {
    return normalization_detail::BatchNormFold::snapshot(layer, norm);
}

}  // namespace rash::nn
