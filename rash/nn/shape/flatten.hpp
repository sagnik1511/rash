#pragma once

#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "../network.hpp"

namespace rash::nn {
namespace shape_detail {

inline int axisIndex(int axis, int rank) {
    if (axis < 0) axis += rank;
    if (axis < 0 || axis >= rank) throw std::out_of_range("Reshape layer axis is out of range");
    return axis;
}

template <typename Iterator>
int axisProduct(Iterator begin, Iterator end) {
    int product = 1;
    for (; begin != end; ++begin) {
        const int extent = *begin;
        if (extent < 0) throw std::invalid_argument("Reshape layer dimensions must be nonnegative");
        if (extent != 0 && product > std::numeric_limits<int>::max() / extent) {
            throw std::length_error("Reshape layer dimensions exceed the range of int indexing");
        }
        product *= extent;
    }
    return product;
}

}  // namespace shape_detail

class Flatten final : public Network {
   public:
    explicit Flatten(int startDim = 1, int endDim = -1) : startDim_(startDim), endDim_(endDim) {}

   private:
    int startDim_;
    int endDim_;

    Tensor forwardImpl(const Tensor& input, bool) override {
        auto shape = input.shape();
        if (shape.empty() && !input.impl->hostData().rawData.empty()) shape.push_back(1);
        const int rank = static_cast<int>(shape.size());
        const int start = shape_detail::axisIndex(startDim_, rank);
        const int end = shape_detail::axisIndex(endDim_, rank);
        if (start > end) throw std::invalid_argument("Flatten start axis must precede or equal its end axis");
        shape[start] = shape_detail::axisProduct(shape.begin() + start, shape.begin() + end + 1);
        shape.erase(shape.begin() + start + 1, shape.begin() + end + 1);
        return input.reshape(std::move(shape));
    }
};

class Unflatten final : public Network {
   public:
    Unflatten(int dim, std::vector<int> sizes)
        : dim_(dim), sizes_(std::move(sizes)), extent_(shape_detail::axisProduct(sizes_.begin(), sizes_.end())) {
        if (sizes_.empty()) throw std::invalid_argument("Unflatten requires at least one dimension");
    }

   private:
    int dim_;
    std::vector<int> sizes_;
    int extent_;

    Tensor forwardImpl(const Tensor& input, bool) override {
        auto shape = input.shape();
        const int axis = shape_detail::axisIndex(dim_, static_cast<int>(shape.size()));
        if (shape[axis] != extent_) throw std::invalid_argument("Unflatten dimensions must multiply to the axis size");
        shape.erase(shape.begin() + axis);
        shape.insert(shape.begin() + axis, sizes_.begin(), sizes_.end());
        return input.reshape(std::move(shape));
    }
};

}  // namespace rash::nn
