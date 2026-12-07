#pragma once

#include <cstddef>
#include <stdexcept>
#include <vector>

#include "normalize.hpp"

namespace rash::nn {

/// Normalize each sample over groups of channels and their spatial dimensions.
class GroupNorm final : public normalization_detail::Normalization {
   public:
    GroupNorm(int groups, int channels, double epsilon = 1e-5, bool affine = true)
        : Normalization(epsilon, affine, {checkedChannels(groups, channels)}),
          groups_(groups), channels_(channels) {}

   private:
    int groups_;
    int channels_;

    static int checkedChannels(int groups, int channels) {
        if (groups <= 0 || channels <= 0 || channels % groups != 0) {
            throw std::invalid_argument("GroupNorm requires positive groups that divide the channel count");
        }
        return channels;
    }

    Tensor forwardImpl(const Tensor& input, bool) override {
        const auto& data = input.impl->hostData();
        if (data.ndim() < 2 || data.size(1) != channels_) {
            throw std::invalid_argument("GroupNorm expects [N, C, ...] with the configured channel count");
        }
        const auto spatial = data.rawData.empty() ? 1 : data.rawData.size() / data.size(0) / channels_;
        const auto width = static_cast<std::size_t>(channels_ / groups_) * spatial;
        return normalize(input, {width, spatial, static_cast<std::size_t>(channels_)}, "groupnorm");
    }
};

}  // namespace rash::nn
