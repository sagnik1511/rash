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
        const auto& data = packed.impl->hostData();
        const int steps = data.size(1) - 1;
        const std::vector<int> stateShape{data.size(0), data.size(2)};
        auto finalHidden = packed.slice(1, steps - 1, steps).reshape(stateShape);
        auto finalCell = packed.slice(1, steps, steps + 1).reshape(stateShape);
        return {packed.slice(1, 0, steps), std::move(finalHidden), std::move(finalCell)};
    }
};

}  // namespace rash::nn
