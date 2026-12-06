#include "rash/nn/activations/activation.hpp"

rash::Tensor activationFromAnotherSource() {
    return rash::nn::Sigmoid{}(rash::Tensor(0.0, false, "logit"));
}

bool squareRecordsInAnotherSource(const rash::Tensor& input) {
    return static_cast<bool>(input.pow(2).impl->_backward);
}
