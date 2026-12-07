#pragma once

#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

#include "normalize.hpp"

namespace rash::nn {

/// Normalize each slice over the requested trailing dimensions.
class LayerNorm final : public normalization_detail::Normalization {
   public:
    explicit LayerNorm(int features, double epsilon = 1e-5, bool affine = true)
        : LayerNorm(std::vector<int>{features}, epsilon, affine) {}

    explicit LayerNorm(std::vector<int> normalizedShape, double epsilon = 1e-5, bool affine = true)
        : Normalization(epsilon, affine, checkedShape(normalizedShape)),
          shape_(std::move(normalizedShape)) {}

   private:
    std::vector<int> shape_;

    static const std::vector<int>& checkedShape(const std::vector<int>& shape) {
        if (shape.empty()) throw std::invalid_argument("LayerNorm requires a nonempty normalized shape");
        for (int extent : shape) {
            if (extent <= 0) throw std::invalid_argument("LayerNorm dimensions must be positive");
        }
        return shape;
    }

    Tensor forwardImpl(const Tensor& input, bool) override {
        const auto& data = input.impl->hostData();
        const int axes = static_cast<int>(shape_.size());
        const int start = data.ndim() - axes;
        if (start < 0) throw std::invalid_argument("LayerNorm normalized shape must match trailing input dimensions");
        std::size_t width = 1;
        for (int axis = 0; axis < axes; ++axis) {
            if (data.size(start + axis) != shape_[axis]) {
                throw std::invalid_argument("LayerNorm normalized shape must match trailing input dimensions");
            }
            width *= shape_[axis];
        }
        return normalize(input, {width, 1, width}, "layernorm");
    }
};

}  // namespace rash::nn
