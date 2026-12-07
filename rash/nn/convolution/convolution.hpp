#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include "../network.hpp"

namespace rash::nn::normalization_detail { struct BatchNormFold; }

namespace rash::nn::convolution_detail {

/// Shared direct cross-correlation for channel-first spatial tensors.
template <bool OneDimensional>
class Convolution : public Network {
   public:
    using Extent = std::array<int, 2>;

    Tensor weight() const { return weight_; }
    Tensor bias() const { return bias_; }

   protected:
    Convolution(int inChannels, int outChannels, Extent kernel, Extent stride, Extent padding)
        : inChannels_(positive(inChannels)), outChannels_(positive(outChannels)),
          kernel_{positive(kernel[0]), positive(kernel[1])},
          stride_{positive(stride[0]), positive(stride[1])},
          padding_{nonnegative(padding[0]), nonnegative(padding[1])},
          weight_(spatialShape(outChannels_, inChannels_, kernel_[0], kernel_[1]), true),
          bias_({outChannels_}, true) {
        const double fanIn = static_cast<double>(inChannels_) * kernel_[0] * kernel_[1];
        const double limit = 1.0 / std::sqrt(fanIn);
        weight_.impl->hostData().fillRandomData(detail::defaultRandomEngine(),
                                           std::uniform_real_distribution<double>(-limit, limit));
        registerParameter("weight", weight_);
        registerParameter("bias", bias_);
    }

    Convolution(const Convolution& source, TensorMeta weight, TensorMeta bias)
        : inChannels_(source.inChannels_), outChannels_(source.outChannels_), kernel_(source.kernel_),
          stride_(source.stride_), padding_(source.padding_), weight_(std::move(weight), false, "weight"),
          bias_(std::move(bias), false, "bias"), inferenceOnly_(true) {
        registerBuffer("weight", weight_);
        registerBuffer("bias", bias_);
        infer();
    }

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

    struct Tile {
        static constexpr int rows = 64;
        const Geometry& geometry;
        int columns;
        int positions;

        bool eligible() const {
            // Cap each scratch matrix at 512 KiB and leave narrow jobs on the direct kernel.
            return geometry.batches > 0 && positions >= 16 && geometry.outputs >= 8 &&
                   columns >= 16 && columns <= 1024 && geometry.outputs <= 1024;
        }

        template <class Visit>
        void each(Visit visit) const {
            for (int batch = 0; batch < geometry.batches; ++batch) {
                for (int start = 0; start < positions;) {
                    const int count = std::min(rows, positions - start);
                    visit(batch, start, count);
                    start += count;
                }
            }
        }

        template <class Visit>
        void window(int batch, int position, Visit visit) const {
            const auto top = static_cast<std::int64_t>(position / geometry.outWidth) *
                             geometry.stride[0] - geometry.padding[0];
            const auto left = static_cast<std::int64_t>(position % geometry.outWidth) *
                              geometry.stride[1] - geometry.padding[1];
            geometry.eachInput(batch, 0, top, left, visit);
        }

        void pack(int batch, int start, int count, const double* source, double* packed) const {
            std::fill_n(packed, static_cast<std::size_t>(count) * columns, 0.0);
            for (int row = 0; row < count; ++row) {
                auto* destination = packed + static_cast<std::size_t>(row) * columns;
                window(batch, start + row, [&](std::size_t image, std::size_t filter, std::size_t width) {
                    std::copy_n(source + image, width, destination + filter);
                });
            }
        }

        std::size_t index(int batch, int channel, int position) const {
            return (static_cast<std::size_t>(batch) * geometry.outputs + channel) * positions + position;
        }

        void forward(const double* source, const double* weights, const double* bias, double* output) const {
            const int outputs = geometry.outputs;
            std::vector<double> packed(rows * columns), result(rows * outputs);
            each([&](int batch, int start, int count) {
                pack(batch, start, count, source, packed.data());
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, count, outputs, columns,
                            1.0, packed.data(), columns, weights, columns, 0.0, result.data(), outputs);
                for (int channel = 0; channel < outputs; ++channel) {
                    auto* destination = output + index(batch, channel, start);
                    for (int row = 0; row < count; ++row) {
                        destination[row] = result[row * outputs + channel] + bias[channel];
                    }
                }
            });
        }

        void backward(const double* source, const double* weights, const double* incoming,
                      double* dx, double* dw, double* db) const {
            const int outputs = geometry.outputs;
            std::vector<double> packed(dx || dw ? rows * columns : 0), gradient(rows * outputs);
            each([&](int batch, int start, int count) {
                for (int channel = 0; channel < outputs; ++channel) {
                    const auto* values = incoming + index(batch, channel, start);
                    for (int row = 0; row < count; ++row) {
                        gradient[row * outputs + channel] = values[row];
                        if (db) db[channel] += values[row];
                    }
                }
                if (dw) {
                    pack(batch, start, count, source, packed.data());
                    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, outputs, columns, count,
                                1.0, gradient.data(), outputs, packed.data(), columns, 1.0, dw, columns);
                }
                if (dx) {
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, count, columns, outputs,
                                1.0, gradient.data(), outputs, weights, columns, 0.0, packed.data(), columns);
                    for (int row = 0; row < count; ++row) {
                        const auto* values = packed.data() + row * columns;
                        window(batch, start + row, [&](std::size_t image, std::size_t filter, std::size_t width) {
                            for (std::size_t i = 0; i < width; ++i) dx[image + i] += values[filter + i];
                        });
                    }
                }
            });
        }
    };

    static bool finite(const std::vector<double>& values) {
        return std::all_of(values.begin(), values.end(), [](double value) { return std::isfinite(value); });
    }

    int inChannels_;
    int outChannels_;
    Extent kernel_;
    Extent stride_;
    Extent padding_;
    Tensor weight_;
    Tensor bias_;
    bool inferenceOnly_ = false;

    static std::vector<int> spatialShape(int leading, int channels, int height, int width) {
        if constexpr (OneDimensional) return {leading, channels, width};
        return {leading, channels, height, width};
    }

    static int positive(int value) {
        if (value <= 0) throw std::invalid_argument(OneDimensional ? "Conv1d channels, kernel and stride must be positive"
                                                                          : "Conv2d channels, kernel and stride must be positive");
        return value;
    }

    static int nonnegative(int value) {
        if (value < 0) throw std::invalid_argument(OneDimensional ? "Conv1d padding must be nonnegative"
                                                                         : "Conv2d padding must be nonnegative");
        return value;
    }

    int outputSize(int input, int axis) const {
        const auto available = static_cast<std::int64_t>(input) + 2LL * padding_[axis] - kernel_[axis];
        if (input <= 0 || available < 0) throw std::invalid_argument(OneDimensional ? "Conv1d kernel does not fit the padded input"
                                                                                            : "Conv2d kernel does not fit the padded input");
        const auto output = available / stride_[axis] + 1;
        if (output > std::numeric_limits<int>::max()) throw std::length_error(OneDimensional ? "Conv1d output dimension is too large"
                                                                                                  : "Conv2d output dimension is too large");
        return static_cast<int>(output);
    }

    Tensor forwardImpl(const Tensor& batch, bool) override {
        const auto& input = batch.impl;
        const auto& dimensions = *input;
        constexpr int rank = OneDimensional ? 3 : 4;
        if (dimensions.ndim() != rank || dimensions.size(1) != inChannels_) {
            throw std::invalid_argument(OneDimensional ? "Conv1d expects [batch, channels, length]"
                                                     : "Conv2d expects [batch, channels, height, width]");
        }
        const int height = OneDimensional ? 1 : dimensions.size(2);
        const int width = dimensions.size(rank - 1);
        const Geometry g{dimensions.size(0), inChannels_, outChannels_, height, width,
                         OneDimensional ? 1 : outputSize(height, 0), outputSize(width, 1),
                         kernel_, stride_, padding_};
#ifdef RASH_ENABLE_CUDA
        device_detail::requireDevice(batch.device_idx(), {&weight_, &bias_});
        if (batch.device_idx() >= 0) {
            const device_detail::cuda::Spatial spatial{g.height, g.width, g.outHeight, g.outWidth,
                                                       kernel_[0], kernel_[1], stride_[0], stride_[1],
                                                       padding_[0], padding_[1]};
            device_detail::Parents parents;
            if (!inferenceOnly_) parents = {input, weight_.impl, bias_.impl};
            return device_detail::layer(spatialShape(g.batches, g.outputs, g.outHeight, g.outWidth),
                                        batch.device_idx(), OneDimensional ? "conv1d" : "conv2d", std::move(parents),
                                        [&](auto& values, bool) {
                device_detail::cuda::convolution(input->deviceData(), weight_.impl->deviceData(), bias_.impl->deviceData(),
                                                 values, spatial, g.inputs, g.outputs);
            }, [spatial, inputs = g.inputs, outputs = g.outputs](const TensorImpl& node, const auto& incoming) {
                device_detail::Gradients gradients(node.prev);
                device_detail::cuda::convolutionBackward(node.prev[0]->deviceData(), node.prev[1]->deviceData(),
                                                         incoming, gradients[0], gradients[1], gradients[2],
                                                         spatial, inputs, outputs);
                gradients.accumulate();
            });
        }
#endif
        const auto& source = input->hostData();
        TensorMeta values(spatialShape(g.batches, g.outputs, g.outHeight, g.outWidth));
        const auto& weights = weight_.impl->hostData().rawData;
        const auto& bias = bias_.impl->hostData().rawData;
        const int columns = static_cast<int>(weights.size() / g.outputs);
        const Tile tile{g, columns, g.outHeight * g.outWidth};
        const bool tiled = tile.eligible() && finite(weights);
        if (tiled) {
            tile.forward(source.rawData.data(), weights.data(), bias.data(), values.rawData.data());
        } else {
            g.eachOutput([&](int n, int oc, auto top, auto left, std::size_t out) {
                double sum = bias[oc];
                g.eachInput(n, oc, top, left, [&](std::size_t image, std::size_t filter, std::size_t count) {
                    for (std::size_t i = 0; i < count; ++i) sum += source.rawData[image + i] * weights[filter + i];
                });
                values.rawData[out] = sum;
            });
        }

        Tensor result(std::move(values), !inferenceOnly_ && detail::recordOperation(input->requiresGrad || weight_.impl->requiresGrad ||
                                                                 bias_.impl->requiresGrad), OneDimensional ? "conv1d" : "conv2d");
        if (result.impl->requiresGrad) {
            result.impl->prev = {input, weight_.impl, bias_.impl};
            result.impl->_backward = [g, tiled, columns](const TensorImpl& node, const TensorMeta& incoming) {
                const auto& x = node.prev[0];
                const auto& w = node.prev[1];
                const auto& b = node.prev[2];
                TensorMeta dx, dw, db;
                if (x->requiresGrad) dx = TensorMeta(x->hostData().shape());
                if (w->requiresGrad) dw = TensorMeta(w->hostData().shape());
                if (b->requiresGrad) db = TensorMeta(b->hostData().shape());

                if (tiled && finite(incoming.rawData)) {
                    const Tile backwardTile{g, columns, g.outHeight * g.outWidth};
                    backwardTile.backward(x->hostData().rawData.data(), w->hostData().rawData.data(), incoming.rawData.data(),
                                          x->requiresGrad ? dx.rawData.data() : nullptr,
                                          w->requiresGrad ? dw.rawData.data() : nullptr,
                                          b->requiresGrad ? db.rawData.data() : nullptr);
                } else {
                    g.eachOutput([&](int n, int oc, auto top, auto left, std::size_t out) {
                        const double gradient = incoming.rawData[out];
                        if (b->requiresGrad) db.rawData[oc] += gradient;
                        if (!x->requiresGrad && !w->requiresGrad) return;
                        g.eachInput(n, oc, top, left, [&](std::size_t image, std::size_t filter, std::size_t count) {
                            if (x->requiresGrad) {
                                for (std::size_t i = 0; i < count; ++i) dx.rawData[image + i] += gradient * w->hostData().rawData[filter + i];
                            }
                            if (w->requiresGrad) {
                                for (std::size_t i = 0; i < count; ++i) dw.rawData[filter + i] += gradient * x->hostData().rawData[image + i];
                            }
                        });
                    });
                }

                if (x->requiresGrad) x->accumulateGrad(std::move(dx));
                if (w->requiresGrad) w->accumulateGrad(std::move(dw));
                if (b->requiresGrad) b->accumulateGrad(std::move(db));
            };
        }
        return result;
    }
};

}  // namespace rash::nn::convolution_detail
