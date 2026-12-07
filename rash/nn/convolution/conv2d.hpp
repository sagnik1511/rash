#pragma once

#include "convolution.hpp"

namespace rash::nn {

/// Channel-first 2D cross-correlation with trainable filters and bias.
class Conv2d final : public convolution_detail::Convolution<false> {
   public:
    Conv2d(int inChannels, int outChannels, int kernelSize, int stride = 1, int padding = 0)
        : Conv2d(inChannels, outChannels, {kernelSize, kernelSize}, {stride, stride}, {padding, padding}) {}

    Conv2d(int inChannels, int outChannels, Extent kernel, Extent stride = {1, 1}, Extent padding = {0, 0})
        : Convolution(inChannels, outChannels, kernel, stride, padding) {}
   private:
    friend struct normalization_detail::BatchNormFold;

    Conv2d(const Conv2d& source, TensorMeta weight, TensorMeta bias)
        : Convolution(source, std::move(weight), std::move(bias)) {}
};

}  // namespace rash::nn
