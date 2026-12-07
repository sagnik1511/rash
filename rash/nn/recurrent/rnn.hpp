#pragma once

#include "recurrent.hpp"

namespace rash::nn {

/// Single-layer tanh recurrence over batch-first sequences.
class Rnn final : public recurrent_detail::Recurrent<recurrent_detail::Cell::rnn> {
   public:
    Rnn(int inputSize, int hiddenSize) : Recurrent(inputSize, hiddenSize) {}
};

}  // namespace rash::nn
