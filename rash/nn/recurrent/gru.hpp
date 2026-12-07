#pragma once

#include "recurrent.hpp"

namespace rash::nn {

/// Single-layer gated recurrent unit with reset, update, and candidate gates.
class Gru final : public recurrent_detail::Recurrent<recurrent_detail::Cell::gru> {
   public:
    Gru(int inputSize, int hiddenSize) : Recurrent(inputSize, hiddenSize) {}
};

}  // namespace rash::nn
