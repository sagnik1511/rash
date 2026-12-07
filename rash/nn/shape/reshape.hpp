#pragma once

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "../network.hpp"

namespace rash::nn {

/// Change the shape while preserving the number and order of elements.
class Reshape final : public Network {
   public:
    explicit Reshape(std::vector<int> shape) : shape_(std::move(shape)), inferred_(shape_.size()) {
        bool hasZero = false;
        for (std::size_t axis = 0; axis < shape_.size(); ++axis) {
            const int size = shape_[axis];
            if (size == -1) {
                if (inferred_ != shape_.size()) throw std::invalid_argument("Reshape permits one inferred dimension");
                inferred_ = axis;
            } else if (size == 0) {
                hasZero = true;
            } else {
                if (size < 0) throw std::invalid_argument("Reshape dimensions must be nonnegative or -1");
                if (knownSize_ > std::numeric_limits<int>::max() / size) {
                    throw std::length_error("Reshape dimensions exceed the range of int indexing");
                }
                knownSize_ *= size;
            }
        }
        if (hasZero) {
            if (inferred_ != shape_.size()) {
                throw std::invalid_argument("Reshape cannot infer a dimension when another dimension is zero");
            }
            knownSize_ = 0;
        }
    }

   private:
    std::vector<int> shape_;
    std::size_t inferred_;
    int knownSize_ = 1;

    Tensor forwardImpl(const Tensor& input, bool) override {
        const auto count = input.impl->hostData().rawData.size();
        const auto knownSize = static_cast<std::size_t>(knownSize_);
        if (inferred_ == shape_.size()) {
            if (count != knownSize) throw std::invalid_argument("Reshape must preserve the element count");
            return input.reshape(shape_);
        }
        if (count % knownSize != 0) throw std::invalid_argument("Reshape cannot infer a whole number of elements");
        auto shape = shape_;
        shape[inferred_] = static_cast<int>(count / knownSize);
        return input.reshape(std::move(shape));
    }
};

}  // namespace rash::nn
