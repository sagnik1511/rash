#include "rash/rash.hpp"

rash::Tensor activationFromAnotherSource();
bool squareRecordsInAnotherSource(const rash::Tensor& input);

class CrossSourceNetwork final : public rash::Network {
    rash::Tensor forwardImpl(Inputs inputs, bool) override {
        return rash::Tensor(squareRecordsInAnotherSource(*inputs.begin()) ? 1.0 : 0.0, false, "recorded");
    }
};

int main() {
    if (static_cast<double>(activationFromAnotherSource().fetchData()) != 0.5) return 1;

    CrossSourceNetwork model;
    rash::Tensor input(2.0, true, "input");
    const auto evaluation = model.forward({input}, false);
    const auto training = model.forward({input}, true);
    return static_cast<double>(evaluation.fetchData()) == 0.0 &&
                   static_cast<double>(training.fetchData()) == 1.0
               ? 0 : 1;
}
