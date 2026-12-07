#include <cmath>
#include <limits>

#include "../rash/nn/optimizers/gradient_clipping.hpp"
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

void globalNormUsesEachActiveParameterOnce() {
    Tensor first(2.0, true, "first"), second(1.0, true, "second");
    Tensor missing(0.0, true, "missing"), cleared(0.0, true, "cleared");
    first.updateGrad(TensorMeta(3.0));
    second.updateGrad(TensorMeta(-4.0));
    cleared.updateGrad(TensorMeta(100.0));
    cleared.zeroGrad();

    const auto parameters = std::vector<Tensor>{first, first, second, missing, cleared};
    const double original = rash::nn::clipGradNorm(parameters, 2.5);
    rash_test::expectNear(original, 5.0, "global norm");
    expect(first.fetchGrad(), {1}, {1.5});
    expect(second.fetchGrad(), {1}, {-2.0});
    expect(first.detach(), {1}, {2.0});
    rash_test::require(!missing.impl->hasGradient() && !cleared.impl->hasActiveGradient(),
                       "Clipping should skip missing and lazily cleared gradients");

    SGD optimizer(parameters, 0.1);
    optimizer.step();
    expect(first.detach(), {1}, {1.85});
    expect(second.detach(), {1}, {1.2});
    rash_test::expectNear(rash::nn::clipGradNorm(parameters, 3.0), 2.5, "norm below limit");
    expect(first.fetchGrad(), {1}, {1.5});

    rash::nn::clipGradNorm(parameters, 0.0);
    expect(first.fetchGrad(), {1}, {0.0});
    expect(second.fetchGrad(), {1}, {0.0});
    rash_test::expectNear(rash::nn::clipGradNorm({}, 1.0), 0.0, "empty norm");
}

void normHandlesExtremeAndInvalidGradients() {
    Tensor values({2}, true);
    values.updateGrad(TensorMeta({3e300, -4e300}, {2}));
    rash_test::expectNear(rash::nn::clipGradNorm({values}, 2.0), 5e300, "large norm");
    expect(values.fetchGrad(), {2}, {1.2, -1.6});

    values.updateGrad(TensorMeta({1e308, 0.0}, {2}));
    rash::nn::clipGradNorm({values}, 1e-308);
    rash_test::require(std::abs(values.fetchGrad().rawData[0] / 1e-308 - 1.0) < 1e-12,
                       "Subnormal norm limit lost the clipped magnitude");

    values.updateGrad(TensorMeta({3e-300, 4e-300}, {2}));
    rash_test::require(std::abs(rash::nn::clipGradNorm({values}, 1.0) / 5e-300 - 1.0) < 1e-12,
                       "Tiny gradients underflowed during the reduction");

    const double largest = std::numeric_limits<double>::max();
    values.updateGrad(TensorMeta({largest, -largest}, {2}));
    rash_test::require(std::isinf(rash::nn::clipGradNorm({values}, 2.0)),
                       "The reported norm should be infinite when it exceeds double range");
    expect(values.fetchGrad(), {2}, {std::sqrt(2.0), -std::sqrt(2.0)});

    Tensor first(0.0, true, "first");
    first.updateGrad(TensorMeta(3.0));
    for (const double bad : {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
        values.updateGrad(TensorMeta({bad, -1.0}, {2}));
        expectError<std::domain_error>([&] { rash::nn::clipGradNorm({first, values}, 1.0); },
                                       "Expected nonfinite gradients to throw");
        expect(first.fetchGrad(), {1}, {3.0});
        expect(values.fetchGrad(), {2}, {bad, -1.0});
    }
}

void valueClippingAndInvalidLimits() {
    const double infinity = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    Tensor values({6}, true);
    values.updateGrad(TensorMeta({3.0, -4.0, 0.5, infinity, -infinity, nan}, {6}));
    rash::nn::clipGradValue({values, values}, 2.0);
    expect(values.fetchGrad(), {6}, {2.0, -2.0, 0.5, 2.0, -2.0, nan});
    rash::nn::clipGradValue({values}, 0.0);
    expect(values.fetchGrad(), {6}, {0.0, 0.0, 0.0, 0.0, 0.0, nan});

    for (double bad : {-1.0, infinity, nan}) {
        expectError<std::invalid_argument>([&] { rash::nn::clipGradNorm({values}, bad); }, "Invalid norm limit");
        expectError<std::invalid_argument>([&] { rash::nn::clipGradValue({values}, bad); }, "Invalid value limit");
    }
    Tensor fixed(0.0, false, "fixed");
    expectError<std::invalid_argument>([&] { rash::nn::clipGradValue({values, fixed}, 1.0); },
                                       "Clipping requires trainable parameters");
}

}  // namespace

int main() {
    return rash_test::runCases({
        {"plain SGD and aliased parameters", plainSgdUsesStoredGradientsOncePerParameter},
        {"momentum across backward steps", momentumCarriesEachParameterHistoryAcrossSteps},
        {"Adam moments and bias correction", adamUsesBiasCorrectionAndIndependentElementHistories},
        {"invalid optimizer options", invalidOptionsAreRejected},
        {"global clipping across unique active gradients", globalNormUsesEachActiveParameterOnce},
        {"extreme and nonfinite gradient norms", normHandlesExtremeAndInvalidGradients},
        {"value clipping and invalid limits", valueClippingAndInvalidLimits},
    });
}
