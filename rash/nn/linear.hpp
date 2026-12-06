#pragma once

#include <cmath>
#include <random>
#include <stdexcept>

#include "network.hpp"

namespace rash {

/// An affine layer over the last input axis.
class Linear final : public Network {
   public:
    Linear(int inFeatures, int outFeatures) : Linear(inFeatures, outFeatures, detail::defaultRandomEngine()) {}

    template <typename Engine>
    Linear(int inFeatures, int outFeatures, Engine& engine)
        : inFeatures_(positiveDimension(inFeatures)),
          weight_({inFeatures_, positiveDimension(outFeatures)}, true),
          bias_({outFeatures}, true) {
        const double limit = 1.0 / std::sqrt(static_cast<double>(inFeatures_));
        weight_.impl->data_.fillRandomData(engine, std::uniform_real_distribution<double>(-limit, limit));
        registerParameter("weight", weight_);
        registerParameter("bias", bias_);
    }

    Tensor weight() const { return weight_; }
    Tensor bias() const { return bias_; }

   private:
    int inFeatures_;
    Tensor weight_;
    Tensor bias_;

    Tensor forwardImpl(Inputs inputs, bool) override {
        if (inputs.size() != 1) throw std::invalid_argument("Linear expects one input tensor");
        const Tensor& input = *inputs.begin();
        const auto& data = input.impl->data_;
        if (data.ndim() == 0 || data.size(-1) != inFeatures_) {
            throw std::invalid_argument("Linear input feature dimension does not match");
        }
        return Tensor::matmul(input, weight_) + bias_;
    }

    static int positiveDimension(int size) {
        if (size <= 0) throw std::invalid_argument("Linear feature dimensions must be positive");
        return size;
    }
};

}  // namespace rash

namespace rash::nn {

using ::rash::Linear;

}  // namespace rash::nn
