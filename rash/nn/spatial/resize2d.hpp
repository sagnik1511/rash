#pragma once

#include <array>
#include <cstddef>
#include <stdexcept>
#include <utility>

#include "../../detail/resize_coordinates.hpp"
#include "../network.hpp"

namespace rash::nn {

/// Resize each spatial plane of a channel-first batch.
class Resize2d final : public Network {
   public:
    enum class Mode { Nearest, Bilinear };

    explicit Resize2d(std::array<int, 2> size, Mode mode = Mode::Bilinear)
        : size_(size), mode_(mode) {
        if (size_[0] <= 0 || size_[1] <= 0) throw std::invalid_argument("Resize2d output dimensions must be positive");
        if (mode != Mode::Nearest && mode != Mode::Bilinear) throw std::invalid_argument("Unsupported Resize2d mode");
    }

   private:
    using Coordinate = detail::ResizeCoordinate;

    struct Layout {
        int height;
        int width;
        int outHeight;
        int outWidth;
        std::size_t planes;

        template <bool Nearest, typename Visit>
        void eachOutput(Visit visit) const {
            if (planes == 0) return;
            const auto rows = detail::resizeCoordinates(height, outHeight, Nearest);
            const auto columns = detail::resizeCoordinates(width, outWidth, Nearest);
            const auto sourceSize = static_cast<std::size_t>(height) * width;
            std::size_t index = 0;
            for (std::size_t plane = 0; plane < planes; ++plane) {
                const auto base = plane * sourceSize;
                for (const auto& y : rows) {
                    const auto top = base + static_cast<std::size_t>(y.first) * width;
                    const auto bottom = base + static_cast<std::size_t>(y.second) * width;
                    for (const auto& x : columns) visit(index++, top, bottom, y, x);
                }
            }
        }
    };

    std::array<int, 2> size_;
    Mode mode_;

    static double mix(double a, double b, double fraction) {
        return fraction == 0.0 ? a : (1.0 - fraction) * a + fraction * b;
    }

    static void addRow(double* row, const Coordinate& x, double incoming) {
        if (x.fraction == 0.0) {
            row[x.first] += incoming;
        } else {
            row[x.first] += (1.0 - x.fraction) * incoming;
            row[x.second] += x.fraction * incoming;
        }
    }

    Tensor forwardImpl(const Tensor& input, bool) override {
        const auto& source = *input.impl;
        if (source.ndim() != 4 || source.size(2) <= 0 || source.size(3) <= 0) {
            throw std::invalid_argument("Resize2d expects [N, C, H, W] with positive spatial dimensions");
        }
        if (source.size(2) == size_[0] && source.size(3) == size_[1]) return input.reshape(source.shape());
#ifdef RASH_ENABLE_CUDA
        if (input.device_idx() >= 0) {
            const auto kind = mode_ == Mode::Nearest ? device_detail::cuda::SpatialTransform::nearest
                                                    : device_detail::cuda::SpatialTransform::bilinear;
            return device_detail::spatial(input, {source.size(0), source.size(1), size_[0], size_[1]},
                                         {source.size(2), source.size(3), size_[0], size_[1], 0, 0, 0, 0, 0, 0}, kind, "resize2d");
        }
#endif
        const auto& values = source.hostData();
        return mode_ == Mode::Nearest ? resize<true>(input, values) : resize<false>(input, values);
    }

    template <bool Nearest>
    Tensor resize(const Tensor& input, const TensorMeta& source) const {
        const Layout layout{source.size(2), source.size(3), size_[0], size_[1],
                            static_cast<std::size_t>(source.size(0)) * source.size(1)};
        TensorMeta values({source.size(0), source.size(1), size_[0], size_[1]});
        layout.eachOutput<Nearest>([&](std::size_t index, std::size_t top, std::size_t bottom,
                              const Coordinate& y, const Coordinate& x) {
            const auto& data = source.rawData;
            if constexpr (Nearest) {
                values.rawData[index] = data[top + x.first];
            } else {
                const double upper = mix(data[top + x.first], data[top + x.second], x.fraction);
                values.rawData[index] = y.fraction == 0.0 ? upper
                    : mix(upper, mix(data[bottom + x.first], data[bottom + x.second], x.fraction), y.fraction);
            }
        });

        const bool track = detail::recordOperation(input.impl->requiresGrad);
        Tensor result(std::move(values), track, "resize2d");
        if (track) {
            result.impl->prev = {input.impl};
            result.impl->_backward = [layout](const TensorImpl& node, const TensorMeta& incoming) {
                const auto& parent = node.prev[0];
                if (!parent->requiresGrad) return;
                TensorMeta gradient(parent->hostData().shape());
                layout.eachOutput<Nearest>([&](std::size_t index, std::size_t top, std::size_t bottom,
                                      const Coordinate& y, const Coordinate& x) {
                    const double value = incoming.rawData[index];
                    auto* data = gradient.rawData.data();
                    if constexpr (Nearest) {
                        data[top + x.first] += value;
                    } else if (y.fraction == 0.0) {
                        addRow(data + top, x, value);
                    } else {
                        addRow(data + top, x, (1.0 - y.fraction) * value);
                        addRow(data + bottom, x, y.fraction * value);
                    }
                });
                parent->accumulateGrad(std::move(gradient));
            };
        }
        return result;
    }
};

}  // namespace rash::nn
