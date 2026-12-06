#include <cmath>
#include <limits>

#include "../rash/nn/optimizers/optimizer.hpp"
#include "testSupport.hpp"

namespace {

using rash::nn::Adam;
using rash::nn::SGD;
using rash::Tensor;
using rash::TensorMeta;
using rash_test::expect;
using rash_test::expectError;

void plainSgdUsesStoredGradientsOncePerParameter() {
    Tensor weight({3.0, -2.0}, {2}, true, "weight");
    Tensor alias = weight;
    Tensor direct({3.0, -2.0}, {2}, true, "direct");
    const TensorMeta gradient({4.0, -2.0}, {2});
    SGD optimizer({weight, alias}, 0.25);
    optimizer.step();
    expect(weight.fetchData(), {2}, {3.0, -2.0});

    weight.updateGrad(gradient);
    direct.updateGrad(gradient);
    const auto snapshot = weight.fetchData();
    optimizer.step();
    direct.applyGradient(0.25);
    expect(alias.fetchData(), {2}, direct.fetchData().rawData);
    expect(alias.fetchData(), {2}, {2.0, -1.5});
    expect(weight.fetchGrad(), {2}, {4.0, -2.0});
    expect(snapshot, {2}, {3.0, -2.0});

    optimizer.zeroGrad();
    expect(weight.fetchGrad(), {2}, {0.0, 0.0});
    optimizer.step();
    expect(weight.fetchData(), {2}, {2.0, -1.5});
}

void momentumCarriesEachParameterHistoryAcrossSteps() {
    Tensor first(1.0, true, "first");
    Tensor second(10.0, true, "second");
    SGD optimizer({first, second}, 0.1, 0.5);

    (first * Tensor(2.0, false, "constant")).backward();
    optimizer.step();
    expect(first.fetchData(), {1}, {0.8});
    expect(second.fetchData(), {1}, {10.0});

    optimizer.zeroGrad();
    (first + second * Tensor(3.0, false, "constant")).backward();
    optimizer.step();
    expect(first.fetchData(), {1}, {0.6});
    expect(second.fetchData(), {1}, {9.7});

    optimizer.zeroGrad();
    optimizer.step();
    expect(first.fetchGrad(), {1}, {0.0});
    expect(first.fetchData(), {1}, {0.5});
    expect(second.fetchData(), {1}, {9.55});
}

void adamUsesBiasCorrectionAndIndependentElementHistories() {
    Tensor weight({3.0, -1.0}, {2}, true, "weight");
    Tensor untouched(8.0, true, "untouched");
    Adam optimizer({weight, untouched, weight}, 0.1, 0.5, 0.5, 0.25);
    optimizer.zeroGrad();
    optimizer.step();

    weight.updateGrad(TensorMeta({2.0, -4.0}, {2}));
    optimizer.step();
    const double firstValue = 3.0 - 0.2 / 2.25;
    const double secondValue = -1.0 + 0.4 / 4.25;
    expect(weight.fetchData(), {2}, {firstValue, secondValue});
    expect(untouched.fetchData(), {1}, {8.0});
    expect(weight.fetchGrad(), {2}, {2.0, -4.0});

    optimizer.zeroGrad();
    expect(weight.fetchGrad(), {2}, {0.0, 0.0});
    weight.updateGrad(TensorMeta({0.0, 2.0}, {2}));
    untouched.updateGrad(TensorMeta(2.0));
    optimizer.step();
    expect(weight.fetchData(), {2},
           {firstValue - 0.1 * (2.0 / 3.0) / (std::sqrt(4.0 / 3.0) + 0.25), secondValue});
    expect(untouched.fetchData(), {1}, {8.0 - 0.2 / 2.25});
}

void invalidOptionsAreRejected() {
    Tensor weight(1.0, true, "weight");
    Tensor frozen(1.0, false, "frozen");
    const auto expectInvalid = [](auto construct) {
        expectError<std::invalid_argument>(construct, "Expected invalid optimizer configuration");
    };
    expectInvalid([&] { SGD optimizer({frozen}); });
    expectInvalid([&] { Adam optimizer({frozen}); });
    expectInvalid([&] { SGD optimizer({weight}, 0.0); });
    expectInvalid([&] { Adam optimizer({weight}, std::numeric_limits<double>::infinity()); });
    expectInvalid([&] { SGD optimizer({weight}, 0.1, 1.0); });
    expectInvalid([&] { Adam optimizer({weight}, 0.1, -0.1); });
    expectInvalid([&] { Adam optimizer({weight}, 0.1, 0.9, 1.0); });
    expectInvalid([&] { Adam optimizer({weight}, 0.1, 0.9, 0.999, 0.0); });
}

}  // namespace

int main() {
    return rash_test::runCases({
        {"plain SGD and aliased parameters", plainSgdUsesStoredGradientsOncePerParameter},
        {"momentum across backward steps", momentumCarriesEachParameterHistoryAcrossSteps},
        {"Adam moments and bias correction", adamUsesBiasCorrectionAndIndependentElementHistories},
        {"invalid optimizer options", invalidOptionsAreRejected},
    });
}
