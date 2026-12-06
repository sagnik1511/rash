#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>

#include "../network.hpp"

namespace rash::nn {

/// Channel-first 2D cross-correlation with trainable filters and bias.
class Conv2d final : public Network {
   public:
    using Extent = std::array<int, 2>;

    Conv2d(int inChannels, int outChannels, int kernelSize, int stride = 1, int padding = 0)
        : Conv2d(inChannels, outChannels, {kernelSize, kernelSize}, {stride, stride}, {padding, padding}) {}

    Conv2d(int inChannels, int outChannels, Extent kernel, Extent stride = {1, 1}, Extent padding = {0, 0})
        : inChannels_(positive(inChannels)), outChannels_(positive(outChannels)),
          kernel_{positive(kernel[0]), positive(kernel[1])},
          stride_{positive(stride[0]), positive(stride[1])},
          padding_{nonnegative(padding[0]), nonnegative(padding[1])},
          weight_({outChannels_, inChannels_, kernel_[0], kernel_[1]}, true),
          bias_({outChannels_}, true) {
        const double fanIn = static_cast<double>(inChannels_) * kernel_[0] * kernel_[1];
        const double limit = 1.0 / std::sqrt(fanIn);
        weight_.impl->data_.fillRandomData(detail::defaultRandomEngine(),
                                           std::uniform_real_distribution<double>(-limit, limit));
        registerParameter("weight", weight_);
        registerParameter("bias", bias_);
    }

    Tensor weight() const { return weight_; }
    Tensor bias() const { return bias_; }

   private:
    struct Geometry {
        int batches;
        int inputs;
        int outputs;
        int height;
        int width;
        int outHeight;
        int outWidth;
        Extent kernel;
        Extent stride;
        Extent padding;

        template <class Visit>
        void eachOutput(Visit visit) const {
            for (int n = 0; n < batches; ++n) {
                for (int oc = 0; oc < outputs; ++oc) {
                    for (int y = 0; y < outHeight; ++y) {
                        const auto top = static_cast<std::int64_t>(y) * stride[0] - padding[0];
                        for (int x = 0; x < outWidth; ++x) {
                            const auto left = static_cast<std::int64_t>(x) * stride[1] - padding[1];
                            const auto out = ((static_cast<std::size_t>(n) * outputs + oc) * outHeight + y) * outWidth + x;
                            visit(n, oc, top, left, out);
                        }
                    }
                }
            }
        }

        template <class Visit>
        void eachInput(int n, int oc, std::int64_t top, std::int64_t left, Visit visit) const {
            // Clip just the kernel window. The inner loop reads contiguous row segments.
            const auto beginY = std::max<std::int64_t>(0, -top);
            const auto endY = std::min<std::int64_t>(kernel[0], height - top);
            const auto beginX = std::max<std::int64_t>(0, -left);
            const auto endX = std::min<std::int64_t>(kernel[1], width - left);
            if (beginY >= endY || beginX >= endX) return;
            for (int ic = 0; ic < inputs; ++ic) {
                const auto image = (static_cast<std::size_t>(n) * inputs + ic) * height * width;
                const auto filter = (static_cast<std::size_t>(oc) * inputs + ic) * kernel[0] * kernel[1];
                for (auto ky = beginY; ky < endY; ++ky) {
                    const auto row = image + static_cast<std::size_t>(top + ky) * width + (left + beginX);
                    const auto weights = filter + static_cast<std::size_t>(ky) * kernel[1] + beginX;
                    visit(row, weights, static_cast<std::size_t>(endX - beginX));
                }
            }
        }
    };

    int inChannels_;
    int outChannels_;
    Extent kernel_;
    Extent stride_;
    Extent padding_;
    Tensor weight_;
    Tensor bias_;

    static int positive(int value) {
        if (value <= 0) throw std::invalid_argument("Conv2d channels, kernel and stride must be positive");
        return value;
    }

    static int nonnegative(int value) {
        if (value < 0) throw std::invalid_argument("Conv2d padding must be nonnegative");
        return value;
    }

    int outputSize(int input, int axis) const {
        const auto available = static_cast<std::int64_t>(input) + 2LL * padding_[axis] - kernel_[axis];
        if (input <= 0 || available < 0) throw std::invalid_argument("Conv2d kernel does not fit the padded input");
        const auto output = available / stride_[axis] + 1;
        if (output > std::numeric_limits<int>::max()) throw std::length_error("Conv2d output dimension is too large");
        return static_cast<int>(output);
    }

    Tensor forwardImpl(Inputs inputs, bool) override {
        if (inputs.size() != 1) throw std::invalid_argument("Conv2d expects one input tensor");
        const auto& input = inputs.begin()->impl;
        const auto& source = input->data_;
        if (source.ndim() != 4 || source.size(1) != inChannels_) {
            throw std::invalid_argument("Conv2d expects [batch, channels, height, width]");
        }
        const Geometry g{source.size(0), inChannels_, outChannels_, source.size(2), source.size(3),
                         outputSize(source.size(2), 0), outputSize(source.size(3), 1), kernel_, stride_, padding_};
        TensorMeta values({g.batches, g.outputs, g.outHeight, g.outWidth});
        const auto& weights = weight_.impl->data_.rawData;
        g.eachOutput([&](int n, int oc, auto top, auto left, std::size_t out) {
            double sum = bias_.impl->data_.rawData[oc];
            g.eachInput(n, oc, top, left, [&](std::size_t image, std::size_t filter, std::size_t count) {
                for (std::size_t i = 0; i < count; ++i) sum += source.rawData[image + i] * weights[filter + i];
            });
            values.rawData[out] = sum;
        });

        Tensor result(std::move(values), detail::recordOperation(input->requiresGrad || weight_.impl->requiresGrad ||
                                                                 bias_.impl->requiresGrad), "conv2d");
        if (result.impl->requiresGrad) {
            result.impl->prev = {input, weight_.impl, bias_.impl};
            result.impl->_backward = [g](const TensorImpl& node, const TensorMeta& incoming) {
                const auto& x = node.prev[0];
                const auto& w = node.prev[1];
                const auto& b = node.prev[2];
                TensorMeta dx, dw, db;
                if (x->requiresGrad) dx = TensorMeta(x->data_.shape());
                if (w->requiresGrad) dw = TensorMeta(w->data_.shape());
                if (b->requiresGrad) db = TensorMeta(b->data_.shape());

                g.eachOutput([&](int n, int oc, auto top, auto left, std::size_t out) {
                    const double gradient = incoming.rawData[out];
                    if (b->requiresGrad) db.rawData[oc] += gradient;
                    if (!x->requiresGrad && !w->requiresGrad) return;
                    g.eachInput(n, oc, top, left, [&](std::size_t image, std::size_t filter, std::size_t count) {
                        if (x->requiresGrad) {
                            for (std::size_t i = 0; i < count; ++i) dx.rawData[image + i] += gradient * w->data_.rawData[filter + i];
                        }
                        if (w->requiresGrad) {
                            for (std::size_t i = 0; i < count; ++i) dw.rawData[filter + i] += gradient * x->data_.rawData[image + i];
                        }
                    });
                });

                if (x->requiresGrad) x->accumulateGrad(std::move(dx));
                if (w->requiresGrad) w->accumulateGrad(std::move(dw));
                if (b->requiresGrad) b->accumulateGrad(std::move(db));
            };
        }
        return result;
    }
};

}  // namespace rash::nn
