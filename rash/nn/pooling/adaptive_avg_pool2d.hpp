#pragma once

#include <array>
#include <cstdint>
#include <stdexcept>
#include <utility>

#include "../network.hpp"

namespace rash::nn {

class AdaptiveAvgPool2d final : public Network {
   public:
    using Extent = std::array<int, 2>;

    explicit AdaptiveAvgPool2d(int outputSize) : AdaptiveAvgPool2d(Extent{outputSize, outputSize}) {}

    explicit AdaptiveAvgPool2d(Extent outputSize) : output_(outputSize) {
        if (output_[0] <= 0 || output_[1] <= 0) {
            throw std::invalid_argument("AdaptiveAvgPool2d output dimensions must be positive");
        }
    }

   private:
    struct Window {
        int begin;
        int end;
    };

    struct Geometry {
        int height;
        int width;
        Extent output;
        std::size_t planes;

        static Window window(int index, int input, int count) {
            const auto start = static_cast<std::int64_t>(index) * input;
            return {static_cast<int>(start / count),
                    static_cast<int>((start + input + count - 1) / count)};
        }

        template <typename Visit>
        void eachBin(Visit visit) const {
            std::size_t index = 0;
            const auto planeSize = static_cast<std::size_t>(height) * width;
            for (std::size_t plane = 0; plane < planes; ++plane) {
                for (int y = 0; y < output[0]; ++y) {
                    const auto rows = window(y, height, output[0]);
                    for (int x = 0; x < output[1]; ++x) {
                        const auto columns = window(x, width, output[1]);
                        visit(index++, plane * planeSize, rows, columns);
                    }
                }
            }
        }

        template <typename Visit>
        void eachValue(std::size_t base, Window rows, Window columns, Visit visit) const {
            for (int row = rows.begin; row < rows.end; ++row) {
                const auto start = base + static_cast<std::size_t>(row) * width;
                for (int column = columns.begin; column < columns.end; ++column) visit(start + column);
            }
        }
    };

    Extent output_;

    static double elements(Window rows, Window columns) {
        return static_cast<double>(rows.end - rows.begin) * (columns.end - columns.begin);
    }

    Tensor forwardImpl(const Tensor& input, bool) override {
        const auto& dimensions = *input.impl;
        if (dimensions.ndim() != 4 || dimensions.size(2) <= 0 || dimensions.size(3) <= 0) {
            throw std::invalid_argument("AdaptiveAvgPool2d expects [N, C, H, W] with positive spatial dimensions");
        }
        const Geometry geometry{dimensions.size(2), dimensions.size(3), output_,
                                static_cast<std::size_t>(dimensions.size(0)) * dimensions.size(1)};
#ifdef RASH_ENABLE_CUDA
        if (input.device_idx() >= 0) {
            return device_detail::spatial(input, {dimensions.size(0), dimensions.size(1), output_[0], output_[1]},
                                          {geometry.height, geometry.width, output_[0], output_[1], 0, 0, 0, 0, 0, 0}, device_detail::cuda::SpatialTransform::adaptiveAvgPool, "adaptive_avg_pool2d");
        }
#endif
        const auto& data = input.impl->hostData();
        TensorMeta values({data.size(0), data.size(1), output_[0], output_[1]});
        geometry.eachBin([&](std::size_t index, std::size_t base, Window rows, Window columns) {
            double sum = 0.0;
            geometry.eachValue(base, rows, columns, [&](std::size_t i) { sum += data.rawData[i]; });
            values.rawData[index] = sum / elements(rows, columns);
        });

        const bool track = detail::recordOperation(input.impl->requiresGrad);
        Tensor result(std::move(values), track, "adaptive_avg_pool2d");
        if (track) {
            result.impl->prev = {input.impl};
            result.impl->_backward = [geometry](const TensorImpl& node, const TensorMeta& incoming) {
                const auto& input = node.prev[0];
                if (!input->requiresGrad) return;
                TensorMeta gradient(input->hostData().shape());
                geometry.eachBin([&](std::size_t index, std::size_t base, Window rows, Window columns) {
                    const double share = incoming.rawData[index] / elements(rows, columns);
                    geometry.eachValue(base, rows, columns, [&](std::size_t i) { gradient.rawData[i] += share; });
                });
                input->accumulateGrad(std::move(gradient));
            };
        }
        return result;
    }
};

}  // namespace rash::nn
