#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "../network.hpp"

namespace rash::nn {
namespace pooling_detail {

struct Window {
    int begin;
    int end;
};

struct Axis {
    int input;
    int output;
    int kernel;
    int stride;
    int padding;

    Window window(int index) const {
        const auto start = static_cast<std::int64_t>(index) * stride - padding;
        return {static_cast<int>(std::max<std::int64_t>(start, 0)),
                static_cast<int>(std::min<std::int64_t>(start + kernel, input))};
    }
};

struct Layout {
    Axis rows;
    Axis columns;
    std::size_t planes;

    template <typename Visit>
    void eachWindow(Visit visit) const {
        if (planes == 0) return;
        std::vector<Window> columnWindows;
        columnWindows.reserve(columns.output);
        for (int x = 0; x < columns.output; ++x) columnWindows.push_back(columns.window(x));
        const auto planeSize = static_cast<std::size_t>(rows.input) * columns.input;
        std::size_t output = 0;
        for (std::size_t plane = 0; plane < planes; ++plane) {
            const auto base = plane * planeSize;
            for (int y = 0; y < rows.output; ++y) {
                const auto row = rows.window(y);
                for (const auto column : columnWindows) {
                    visit(output++, base, row, column);
                }
            }
        }
    }

    template <typename Visit>
    void eachValue(std::size_t base, Window row, Window column, Visit visit) const {
        for (int y = row.begin; y < row.end; ++y) {
            const auto start = base + static_cast<std::size_t>(y) * columns.input;
            for (int x = column.begin; x < column.end; ++x) visit(start + x);
        }
    }
};

template <bool Max>
class Pool2d final : public Network {
   public:
    using Extent = std::array<int, 2>;

    explicit Pool2d(int kernel) : Pool2d(kernel, kernel) {}

    Pool2d(int kernel, int stride, int padding = 0)
        : Pool2d({kernel, kernel}, {stride, stride}, {padding, padding}) {}

    explicit Pool2d(Extent kernel) : Pool2d(kernel, kernel) {}

    Pool2d(Extent kernel, Extent stride, Extent padding = {0, 0})
        : kernel_(kernel), stride_(stride), padding_(padding) {
        for (std::size_t axis = 0; axis < kernel_.size(); ++axis) {
            if (kernel_[axis] <= 0 || stride_[axis] <= 0 ||
                padding_[axis] < 0 || padding_[axis] >= kernel_[axis]) {
                throw std::invalid_argument("Pooling requires positive kernel and stride, and padding in [0, kernel)");
            }
        }
    }

   private:
    Extent kernel_;
    Extent stride_;
    Extent padding_;

    Axis makeAxis(int input, std::size_t axis) const {
        const auto available = static_cast<std::int64_t>(input) + 2LL * padding_[axis] - kernel_[axis];
        if (input <= 0 || available < 0) throw std::invalid_argument("Pooling kernel does not fit the padded input");
        const auto output = available / stride_[axis] + 1;
        if (output > std::numeric_limits<int>::max()) throw std::length_error("Pooling output dimension is too large");
        return {input, static_cast<int>(output), kernel_[axis], stride_[axis], padding_[axis]};
    }

    static std::size_t count(Window row, Window column) {
        return static_cast<std::size_t>(row.end - row.begin) * (column.end - column.begin);
    }

    Tensor forwardImpl(const Tensor& input, bool) override {
        const auto& dimensions = *input.impl;
        if (dimensions.ndim() != 4) throw std::invalid_argument("Pooling expects [batch, channels, height, width]");
        const Layout layout{makeAxis(dimensions.size(2), 0), makeAxis(dimensions.size(3), 1),
                            static_cast<std::size_t>(dimensions.size(0)) * dimensions.size(1)};
#ifdef RASH_ENABLE_CUDA
        if (input.device_idx() >= 0) {
            return device_detail::spatial(input, {dimensions.size(0), dimensions.size(1), layout.rows.output, layout.columns.output},
                                          {layout.rows.input, layout.columns.input, layout.rows.output, layout.columns.output,
                                           layout.rows.kernel, layout.columns.kernel, layout.rows.stride, layout.columns.stride,
                                           layout.rows.padding, layout.columns.padding}, Max ? device_detail::cuda::SpatialTransform::maxPool : device_detail::cuda::SpatialTransform::avgPool,
                                          Max ? "maxpool2d" : "avgpool2d");
        }
#endif
        const auto& source = input.impl->hostData();
        TensorMeta values({source.size(0), source.size(1), layout.rows.output, layout.columns.output});
        const bool track = detail::recordOperation(input.impl->requiresGrad);
        std::vector<int> winners(Max && track ? values.rawData.size() : 0);

        layout.eachWindow([&](std::size_t output, std::size_t base, Window row, Window column) {
            if constexpr (Max) {
                auto best = base + static_cast<std::size_t>(row.begin) * layout.columns.input + column.begin;
                layout.eachValue(base, row, column, [&](std::size_t index) {
                    if (source.rawData[index] > source.rawData[best]) best = index;
                });
                values.rawData[output] = source.rawData[best];
                if (track) winners[output] = static_cast<int>(best);
            } else {
                double sum = 0;
                layout.eachValue(base, row, column, [&](std::size_t index) { sum += source.rawData[index]; });
                values.rawData[output] = sum / static_cast<double>(count(row, column));
            }
        });

        Tensor result(std::move(values), track, Max ? "maxpool2d" : "avgpool2d");
        if (track) {
            result.impl->prev = {input.impl};
            if constexpr (Max) {
                result.impl->_backward = [winners = std::move(winners)](const TensorImpl& node, const TensorMeta& incoming) {
                    const auto& parent = node.prev[0];
                    if (!parent->requiresGrad) return;
                    TensorMeta gradient(parent->hostData().shape());
                    for (std::size_t i = 0; i < winners.size(); ++i) {
                        gradient.rawData[winners[i]] += incoming.rawData[i];
                    }
                    parent->accumulateGrad(std::move(gradient));
                };
            } else {
                result.impl->_backward = [layout](const TensorImpl& node, const TensorMeta& incoming) {
                    const auto& parent = node.prev[0];
                    if (!parent->requiresGrad) return;
                    TensorMeta gradient(parent->hostData().shape());
                    layout.eachWindow([&](std::size_t output, std::size_t base, Window row, Window column) {
                        const double share = incoming.rawData[output] / static_cast<double>(count(row, column));
                        layout.eachValue(base, row, column, [&](std::size_t index) { gradient.rawData[index] += share; });
                    });
                    parent->accumulateGrad(std::move(gradient));
                };
            }
        }
        return result;
    }
};

}  // namespace pooling_detail

using MaxPool2d = pooling_detail::Pool2d<true>;
using AvgPool2d = pooling_detail::Pool2d<false>;

}  // namespace rash::nn
