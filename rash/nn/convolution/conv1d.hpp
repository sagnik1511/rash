#pragma once

#include "convolution.hpp"

namespace rash::nn {

/// Channel-first 1D cross-correlation with trainable filters and bias.
class Conv1d final : public convolution_detail::Convolution<true> {
   public:
    Conv1d(int inChannels, int outChannels, int kernelSize, int stride = 1, int padding = 0)
        : Convolution(inChannels, outChannels, {1, kernelSize}, {1, stride}, {0, padding}) {}
};

}  // namespace rash::nn
