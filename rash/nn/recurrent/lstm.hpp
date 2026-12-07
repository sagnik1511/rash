#pragma once

#include "recurrent.hpp"

namespace rash::nn {

/// Single-layer long short-term memory over batch-first sequences.
class Lstm final : public recurrent_detail::Recurrent<recurrent_detail::Cell::lstm> {
   public:
    struct Result {
        Tensor sequence;
        Tensor hidden;
        Tensor cell;
    };

    Lstm(int inputSize, int hiddenSize) : Recurrent(inputSize, hiddenSize) {}

    Result forwardWithState(const Tensor& input) {
        return withState(input, nullptr, nullptr);
    }

    Result forwardWithState(const Tensor& input, const Tensor& hidden, const Tensor& cell) {
        return withState(input, &hidden, &cell);
    }

   private:
    Result withState(const Tensor& input, const Tensor* hidden, const Tensor* cell) {
        auto packed = runForward(trainingMode(), [&](bool) { return runSequence(input, hidden, cell, true); });
        const auto& data = *packed.impl;
        const int steps = data.size(1) - 1;
        const std::vector<int> stateShape{data.size(0), data.size(2)};
#ifdef RASH_ENABLE_CUDA
        if (packed.device_idx() >= 0) {
            const int batch = data.size(0), width = data.size(2), rows = data.size(1);
            const auto slice = [&](int first, int length, std::vector<int> shape) {
                return device_detail::unary(packed, std::move(shape), "lstm state", [&](auto& output, bool) {
                    device_detail::cuda::sliceRows(data.deviceData(), output, rows, first, length, width);
                }, [=](const TensorImpl&, const auto& incoming, auto& dx) {
                    device_detail::cuda::sliceRows(incoming, dx, rows, first, length, width, true);
                });
            };
            return {slice(0, steps, {batch, steps, width}), slice(steps - 1, 1, stateShape),
                    slice(steps, 1, stateShape)};
        }
#endif
        auto finalHidden = packed.slice(1, steps - 1, steps).reshape(stateShape);
        auto finalCell = packed.slice(1, steps, steps + 1).reshape(stateShape);
        return {packed.slice(1, 0, steps), std::move(finalHidden), std::move(finalCell)};
    }
};

}  // namespace rash::nn
