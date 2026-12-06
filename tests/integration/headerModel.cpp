#include "rash/nn/activation.hpp"

rash::Tensor activationFromAnotherSource() {
    return rash::Sigmoid{}(rash::Tensor(0.0, false, "logit"));
}
