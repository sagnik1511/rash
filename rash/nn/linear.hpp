#pragma once

#include <cmath>
#include <cstddef>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>

#include "network.hpp"

namespace rash::nn::normalization_detail { struct BatchNormFold; }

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
        weight_.impl->hostData().fillRandomData(engine, std::uniform_real_distribution<double>(-limit, limit));
        registerParameter("weight", weight_);
        registerParameter("bias", bias_);
    }

    Tensor weight() const { return weight_; }
    Tensor bias() const { return bias_; }

   private:
    friend struct nn::normalization_detail::BatchNormFold;

    Linear(TensorMeta weight, TensorMeta bias)
        : inFeatures_(weight.size(0)), weight_(std::move(weight), false, "weight"),
          bias_(std::move(bias), false, "bias"), inferenceOnly_(true) {
        registerBuffer("weight", weight_);
        registerBuffer("bias", bias_);
        infer();
    }

    int inFeatures_;
    Tensor weight_;
    Tensor bias_;
    bool inferenceOnly_ = false;

    Tensor forwardImpl(const Tensor& input, bool) override {
#ifdef RASH_ENABLE_CUDA
        if (input.device_idx() != weight_.device_idx() || input.device_idx() != bias_.device_idx()) {
            throw std::invalid_argument("Linear input, weight, and bias must be on the same device");
        }
        if (input.device_idx() >= 0) return cudaForward(input);
#endif
        const auto& data = input.impl->hostData();
        if (data.ndim() == 0 || data.size(-1) != inFeatures_) {
            throw std::invalid_argument("Linear input feature dimension does not match");
        }
        if (inferenceOnly_ && data.ndim() != 2) {
            throw std::invalid_argument("BatchNorm-folded Linear expects [batch, features]");
        }
        const int features = inFeatures_;
        const int outputs = bias_.impl->hostData().size(0);
        const int rows = static_cast<int>(data.rawData.size() / features);
        auto shape = data.shape();
        shape.back() = outputs;
        TensorMeta output(std::move(shape));
        TensorMeta::matmulAtomic(data.rawData, weight_.impl->hostData().rawData, output.rawData,
                                 0, 0, 0, rows, features, outputs);
        const auto& bias = bias_.impl->hostData().rawData;
        for (int row = 0; row < rows; ++row) {
            auto* values = output.rawData.data() + static_cast<std::size_t>(row) * outputs;
            for (int i = 0; i < outputs; ++i) values[i] += bias[i];
        }

        const bool track = !inferenceOnly_ && detail::recordOperation(input.impl->requiresGrad || weight_.impl->requiresGrad ||
                                                   bias_.impl->requiresGrad);
        Tensor result(std::move(output), track, "linear");
        if (track) {
            result.impl->prev = {input.impl, weight_.impl, bias_.impl};
            result.impl->_backward = [rows, features, outputs](const TensorImpl& node, const TensorMeta& incoming) {
                const auto& x = node.prev[0];
                const auto& w = node.prev[1];
                const auto& b = node.prev[2];
                if (x->requiresGrad) {
                    TensorMeta dx(x->hostData().shape());
                    TensorMeta::matmulAtomic(incoming.rawData, w->hostData().rawData, dx.rawData,
                                             0, 0, 0, rows, outputs, features, false, true);
                    x->accumulateGrad(std::move(dx));
                }
                if (w->requiresGrad) {
                    TensorMeta dw(w->hostData().shape());
                    TensorMeta::matmulAtomic(x->hostData().rawData, incoming.rawData, dw.rawData,
                                             0, 0, 0, features, rows, outputs, true);
                    w->accumulateGrad(std::move(dw));
                }
                if (b->requiresGrad) {
                    TensorMeta db(b->hostData().shape());
                    for (int row = 0; row < rows; ++row) {
                        const auto* gradient = incoming.rawData.data() + static_cast<std::size_t>(row) * outputs;
                        for (int i = 0; i < outputs; ++i) db.rawData[i] += gradient[i];
                    }
                    b->accumulateGrad(std::move(db));
                }
            };
        }
        return result;
    }

#ifdef RASH_ENABLE_CUDA
    Tensor cudaForward(const Tensor& input) {
        auto shape = input.shape();
        if (shape.empty() || shape.back() != inFeatures_) {
            throw std::invalid_argument("Linear input feature dimension does not match");
        }
        if (inferenceOnly_ && shape.size() != 2) {
            throw std::invalid_argument("BatchNorm-folded Linear expects [batch, features]");
        }
        const int device = input.device_idx();
        const int features = inFeatures_;
        const int outputs = bias_.size(0);
        const int rows = static_cast<int>(input.impl->deviceData().size() / features);
        if (static_cast<std::size_t>(rows) * outputs > std::numeric_limits<int>::max()) {
            throw std::length_error("Linear output exceeds the range of int indexing");
        }
        shape.back() = outputs;
        detail::cuda::Buffer values(device, static_cast<std::size_t>(rows) * outputs);
        detail::cuda::matmul(input.impl->deviceData(), weight_.impl->deviceData(), values, rows, features, outputs);
        detail::cuda::addBias(bias_.impl->deviceData(), values, outputs);
        const bool track = !inferenceOnly_ && detail::recordOperation(input.impl->requiresGrad ||
                                                       weight_.impl->requiresGrad || bias_.impl->requiresGrad);
        auto result = Tensor::fromDevice(std::move(shape), std::move(values), track, "linear");
        if (track) {
            result.impl->prev = {input.impl, weight_.impl, bias_.impl};
            result.impl->setCudaBackward([device, rows, features, outputs](
                                             const TensorImpl& node, const detail::cuda::Buffer& incoming) {
                const auto& x = node.prev[0];
                const auto& w = node.prev[1];
                const auto& b = node.prev[2];
                if (x->requiresGrad) {
                    detail::cuda::Buffer dx(device, x->deviceData().size());
                    detail::cuda::matmul(incoming, w->deviceData(), dx, rows, outputs, features, false, true);
                    x->accumulateDeviceGradient(std::move(dx));
                }
                if (w->requiresGrad) {
                    detail::cuda::Buffer dw(device, w->deviceData().size());
                    detail::cuda::matmul(x->deviceData(), incoming, dw, features, rows, outputs, true);
                    w->accumulateDeviceGradient(std::move(dw));
                }
                if (b->requiresGrad) {
                    detail::cuda::Buffer db(device, b->deviceData().size());
                    detail::cuda::sumRows(incoming, db, rows, outputs);
                    b->accumulateDeviceGradient(std::move(db));
                }
            });
        }
        return result;
    }
#endif

    static int positiveDimension(int size) {
        if (size <= 0) throw std::invalid_argument("Linear feature dimensions must be positive");
        return size;
    }
};

}  // namespace rash

namespace rash::nn {

using ::rash::Linear;

}  // namespace rash::nn
