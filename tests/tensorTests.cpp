// make tests/tensorTests.cpp
#include <cmath>
#include <cstddef>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "../rash/rash.hpp"
#include "testSupport.hpp"

using rash::Tensor;
using rash_test::expect;
using rash_test::expectError;
using rash_test::expectNear;
using rash_test::require;

namespace {

template <typename Objective>
void checkFiniteDifferences(const std::vector<double>& values, const std::vector<int>& shape,
                            const rash::TensorMeta& gradient, Objective objective, const char* name) {
    require(gradient.shape() == shape, "Gradient shape differs from the operand shape");
    require(gradient.rawData.size() == values.size(), "Gradient payload size differs from the operand size");
    constexpr double step = 1e-5;
    auto perturbed = values;
    for (std::size_t i = 0; i < values.size(); ++i) {
        perturbed[i] = values[i] + step;
        const double above = objective(perturbed);
        perturbed[i] = values[i] - step;
        const double below = objective(perturbed);
        perturbed[i] = values[i];
        const double numerical = (above - below) / (2.0 * step);
        expectNear(gradient.rawData[i], numerical, std::string(name) + " gradient element " + std::to_string(i),
                   1e-7);
    }
}

template <typename Objective>
void checkTwoGradients(const std::vector<double>& leftValues, const std::vector<int>& leftShape,
                       const std::vector<double>& rightValues, const std::vector<int>& rightShape,
                       Objective objective) {
    Tensor left(leftValues, leftShape, true, "left");
    Tensor right(rightValues, rightShape, true, "right");
    objective(left, right).backward();

    const auto evaluate = [&](const auto& leftInput, const auto& rightInput) {
        Tensor lhs(leftInput, leftShape, false, "left");
        Tensor rhs(rightInput, rightShape, false, "right");
        return static_cast<double>(objective(lhs, rhs).fetchData().sum());
    };
    checkFiniteDifferences(leftValues, leftShape, left.fetchGrad(),
                           [&](const auto& values) { return evaluate(values, rightValues); }, "left");
    checkFiniteDifferences(rightValues, rightShape, right.fetchGrad(),
                           [&](const auto& values) { return evaluate(leftValues, values); }, "right");
}

void seededTensorInitialization() {
    Tensor weights({2, 3}, true);
    expect(weights.fetchData(), {2, 3}, {0, 0, 0, 0, 0, 0});
    auto alias = weights;
    const auto* storage = weights.impl->hostData().rawData.data();

    std::mt19937 engine(42);
    std::mt19937 reference(42);
    std::uniform_real_distribution<double> uniform;
    weights.init("uniform", engine);
    std::vector<double> expected(6);
    for (double& value : expected) value = uniform(reference);
    require(weights.fetchData().rawData == expected, "Seeded uniform output differs from the reference");
    require(alias.fetchData().rawData == expected, "Initialization did not update a tensor alias");
    require(weights.impl->hostData().rawData.data() == storage, "Initialization replaced tensor storage");
    require(weights.impl->requiresGrad && !weights.impl->hasGradient(), "Initialization changed gradient tracking");

    weights.pow(2).backward();
    weights.init("random", engine);
    for (double& value : expected) value = uniform(reference);
    require(weights.fetchData().rawData == expected && engine == reference,
            "Random mode did not continue the supplied engine stream");
    expect(weights.fetchGrad(), {2, 3}, {0, 0, 0, 0, 0, 0});
    (weights + weights).backward();
    expect(weights.fetchGrad(), {2, 3}, {2, 2, 2, 2, 2, 2});

    rash_test::expectError<std::invalid_argument>([&] { weights.init("unknown", engine); },
                                                "Initialization accepted an unknown mode");
    require(weights.fetchData().rawData == expected && engine == reference,
            "Rejected initialization changed values or consumed the engine");
    expect(weights.fetchGrad(), {2, 3}, {2, 2, 2, 2, 2, 2});
}

void unseededAndEmptyInitialization() {
    Tensor weights({4, 5});
    weights.init("normal");
    require(weights.shape() == std::vector<int>{4, 5}, "Initialization changed the tensor shape");
    for (double value : weights.fetchData().rawData) {
        require(std::isfinite(value), "Normal initialization produced a nonfinite value");
    }

    Tensor direct = Tensor::rand({3});
    for (double value : direct.fetchData().rawData) {
        require(value >= 0.0 && value < 1.0, "Legacy random initialization left the uniform range");
    }

    Tensor empty({2, 0});
    std::mt19937 engine(17);
    const auto reference = engine;
    empty.init("skewed", engine);
    expect(empty.fetchData(), {2, 0}, {});
    require(engine == reference, "An empty tensor consumed random numbers");
}

void freshGraphsAndConstants() {
    Tensor x(2.0, true, "x");
    Tensor constant(1.0, false, "constant");

    auto loss = (x - constant).pow(2);
    loss.backward();
    expect(x.fetchGrad(), {1}, {2});
    loss.backward();
    expect(x.fetchGrad(), {1}, {2});

    x.pow(2).backward();
    expect(x.fetchGrad(), {1}, {6});
    x.zeroGrad();
    expect(x.fetchGrad(), {1}, {0});
    (constant / x).backward();
    expect(x.fetchGrad(), {1}, {-0.25});
    expect(constant.fetchGrad(), {1}, {0});

    const auto mask = x > constant;
    expect(mask.fetchData(), {1}, {1});
    require(!mask.impl->requiresGrad && mask.impl->prev.empty(), "Comparison recorded a gradient path");
}

void transposeWithWeightedGradient() {
    Tensor input({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, {2, 2, 3}, true, "input");
    const Tensor weights({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, {3, 2, 2}, false, "weights");
    auto transposed = input.T();

    expect(transposed.fetchData(), {3, 2, 2}, {1, 7, 4, 10, 2, 8, 5, 11, 3, 9, 6, 12});
    (transposed * weights).backward();
    expect(input.fetchGrad(), {2, 2, 3}, {1, 5, 9, 3, 7, 11, 2, 6, 10, 4, 8, 12});
}

void permuteAndSliceGradients() {
    Tensor input({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, {2, 2, 3}, true, "input");
    const auto permuted = input.permute({-1, 0, 1});
    expect(permuted.fetchData(), {3, 2, 2}, {0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11});
    const Tensor weights({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, {3, 2, 2}, false, "weights");
    (permuted * weights).backward();
    expect(input.fetchGrad(), {2, 2, 3}, {1, 5, 9, 2, 6, 10, 3, 7, 11, 4, 8, 12});

    input.zeroGrad();
    const auto cut = input.permute({2, 0, 1}).slice({{std::nullopt, std::nullopt, -2}, {}, {1, 2}});
    expect(cut.fetchData(), {2, 2, 1}, {5, 11, 3, 9});
    const Tensor cutWeights({2, 4, 8, 16}, {2, 2, 1}, false, "slice weights");
    (cut * cutWeights + cut).backward();
    expect(input.fetchGrad(), {2, 2, 3}, {0, 0, 0, 9, 0, 3, 0, 0, 0, 17, 0, 5});

    input.zeroGrad();
    input.slice(1, 0, 0).backward();
    expect(input.fetchGrad(), {2, 2, 3}, std::vector<double>(12, 0));
    expectError<std::invalid_argument>([&] { input.permute({0, 1, 1}); }, "Accepted duplicate axes");
    expectError<std::invalid_argument>([&] { input.permute({1, 0}); }, "Accepted mismatched rank");
    expectError<std::out_of_range>([&] { input.permute({0, 1, -4}); }, "Accepted an invalid axis");

    const Tensor plain({0, 1, 2, 3}, {2, 2}, false, "plain");
    const auto reshaped = plain.slice(1, 0, 1).permute({1, 0});
    expect(reshaped.fetchData(), {1, 2}, {0, 2});
    require(!reshaped.impl->requiresGrad && reshaped.impl->prev.empty(), "Layout operation recorded a graph");
}

void elementwiseGradientMatchesFiniteDifference() {
    const Tensor weights({0.4, -0.6, 0.8}, {3}, false, "weights");
    checkTwoGradients({0.6, 1.2}, {2, 1}, {1.1, 0.9, 1.4}, {1, 3},
                      [&](Tensor& left, Tensor& right) {
        auto difference = left * weights - right;
        return ((left + right).pow(3) - (difference / right).exp()) * weights;
    });
}

void repeatedBinaryGradients() {
    Tensor left({2, -4}, {2}, true, "left");
    Tensor right({4, 2}, {2}, true, "right");
    const auto train = [&] { (left * right + left / right).backward(); };

    train();
    expect(left.fetchGrad(), {2}, {4.25, 2.5});
    expect(right.fetchGrad(), {2}, {1.875, -3.0});
    train();
    expect(left.fetchGrad(), {2}, {8.5, 5.0});
    expect(right.fetchGrad(), {2}, {3.75, -6.0});

    left.zeroGrad();
    right.zeroGrad();
    train();
    expect(left.fetchGrad(), {2}, {4.25, 2.5});
    expect(right.fetchGrad(), {2}, {1.875, -3.0});

    Tensor rows({2, 4}, {2, 1}, true, "rows");
    Tensor columns({2, 4}, {1, 2}, true, "columns");
    (rows / columns).backward();
    (rows / columns).backward();
    expect(rows.fetchGrad(), {2, 1}, {1.5, 1.5});
    expect(columns.fetchGrad(), {1, 2}, {-3.0, -0.75});
}

void unaryMathGradientsMatchFiniteDifferences() {
    const std::vector<int> shape{2, 2};
    const std::vector<double> values{0.15, 0.4, 0.65, 0.85};
    const Tensor weights({1.2, -0.3, 0.8, -1.1}, shape, false, "weights");
    const auto check = [&](const auto& unary, const char* name) {
        Tensor input(values, shape, true, "input");
        (unary(input) * weights).backward();
        checkFiniteDifferences(values, shape, input.fetchGrad(), [&](const auto& perturbed) {
            Tensor constant(perturbed, shape, false, "constant");
            auto output = unary(constant);
            require(!output.impl->requiresGrad && output.impl->prev.empty() && !output.impl->_backward,
                    "Inference unary operation recorded a graph");
            return static_cast<double>((output * weights).fetchData().sum());
        }, name);
    };
    check([](Tensor& x) { return x.pow(0.5); }, "fractional pow");
    check([](Tensor& x) { return x.pow(-1.5); }, "negative fractional pow");
    check([](Tensor& x) { return x.sqrt(); }, "sqrt");
    check([](Tensor& x) { return x.log(); }, "log");
    check([](Tensor& x) { return x.log1p(); }, "log1p");
    check([](Tensor& x) { return x.exp2(); }, "exp2");
    check([](Tensor& x) { return x.expm1(); }, "expm1");
    check([](Tensor& x) { return x.log2(); }, "log2");
    check([](Tensor& x) { return x.log10(); }, "log10");
    check([](Tensor& x) { return x.sin(); }, "sin");
    check([](Tensor& x) { return x.cos(); }, "cos");
    check([](Tensor& x) { return x.tan(); }, "tan");
    check([](Tensor& x) { return x.asin(); }, "asin");
    check([](Tensor& x) { return x.acos(); }, "acos");
    check([](Tensor& x) { return x.atan(); }, "atan");
    check([](Tensor& x) { return x.sinh(); }, "sinh");
    check([](Tensor& x) { return x.cosh(); }, "cosh");
}

void unaryMathDomainsAndShapes() {
    const double infinity = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    Tensor input({-1, 0, 4}, {3}, true, "input");

    auto power = input.pow(0.5);
    expect(power.fetchData(), {3}, {nan, 0, 2});
    power.backward();
    expect(input.fetchGrad(), {3}, {nan, infinity, 0.25});

    input.zeroGrad();
    auto root = input.sqrt();
    expect(root.fetchData(), {3}, {nan, 0, 2});
    root.backward();
    expect(input.fetchGrad(), {3}, {nan, infinity, 0.25});

    input.zeroGrad();
    auto logarithm = input.log();
    expect(logarithm.fetchData(), {3}, {nan, -infinity, std::log(4.0)});
    logarithm.backward();
    expect(input.fetchGrad(), {3}, {nan, infinity, 0.25});

    Tensor shifted({-2, -1, 0, 3}, {2, 2}, true, "shifted");
    auto shiftedLog = shifted.log1p();
    expect(shiftedLog.fetchData(), {2, 2}, {nan, -infinity, 0, std::log(4.0)});
    shiftedLog.backward();
    expect(shifted.fetchGrad(), {2, 2}, {nan, infinity, 1, 0.25});

    Tensor empty(std::vector<double>{}, {2, 0}, true, "empty");
    auto emptyResult = empty.sqrt() + empty.pow(0.5);
    emptyResult.backward();
    expect(emptyResult.fetchData(), {2, 0}, {});
    expect(empty.fetchGrad(), {2, 0}, {});
}

void exponentialAndLogarithmBoundaries() {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double infinity = std::numeric_limits<double>::infinity();

    Tensor exponents({-40, 1e-20}, {2}, true, "exponents");
    auto increments = exponents.expm1();
    const auto values = increments.fetchData();
    expectNear(values.rawData[0], -1.0, "expm1 large negative input");
    expectNear(values.rawData[1] / 1e-20, 1.0, "expm1 small input");
    increments.backward();
    expectNear(exponents.fetchGrad().rawData[0] / std::exp(-40.0), 1.0,
               "expm1 derivative after saturation");

    Tensor large(1024.0, true, "large");
    auto exponential = large.exp2();
    expect(exponential.fetchData(), {1}, {infinity});
    exponential.backward();
    expect(large.fetchGrad(), {1}, {std::ldexp(std::log(2.0), 1024)});

    Tensor input({-1, 0, 1, 8}, {2, 2}, true, "input");
    auto binaryLogarithm = input.log2();
    expect(binaryLogarithm.fetchData(), {2, 2}, {nan, -infinity, 0, 3});
    binaryLogarithm.backward();
    expect(input.fetchGrad(), {2, 2}, {nan, infinity, 1.0 / std::log(2.0), 1.0 / (8.0 * std::log(2.0))});

    Tensor decimalInput({-1, 0, 1, 100}, {2, 2}, true, "decimal input");
    auto decimalLogarithm = decimalInput.log10();
    expect(decimalLogarithm.fetchData(), {2, 2}, {nan, -infinity, 0, 2});
    decimalLogarithm.backward();
    expect(decimalInput.fetchGrad(), {2, 2},
           {nan, infinity, 1.0 / std::log(10.0), 1.0 / (100.0 * std::log(10.0))});

    Tensor extreme({5e-309, 1e308}, {2}, true, "extreme");
    extreme.log10().backward();
    const auto extremeGrad = extreme.fetchGrad();
    expectNear(extremeGrad.rawData[0] * 5e-309, 1.0 / std::log(10.0), "log10 tiny input");
    expectNear(extremeGrad.rawData[1] * 1e308, 1.0 / std::log(10.0), "log10 large input");
}

void inverseTrigDomains() {
    const double pi = std::acos(-1.0);
    const double infinity = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    Tensor input({-2, -1, 0, 1, 2}, {5}, true, "input");
    auto arcsine = input.asin();
    expect(arcsine.fetchData(), {5}, {nan, -pi / 2, 0, pi / 2, nan});
    arcsine.backward();
    expect(input.fetchGrad(), {5}, {nan, infinity, 1, infinity, nan});

    input.zeroGrad();
    auto arccosine = input.acos();
    expect(arccosine.fetchData(), {5}, {nan, pi, pi / 2, 0, nan});
    arccosine.backward();
    expect(input.fetchGrad(), {5}, {nan, -infinity, -1, -infinity, nan});

    Tensor large(1e155, true, "large");
    large.atan().backward();
    const double gradient = static_cast<double>(large.fetchGrad());
    expectNear((gradient * 1e155) * 1e155, 1.0, "atan large input");
}

void atan2GradientsMatchFiniteDifferences() {
    const Tensor weights({1.2, -0.3, 0.8, -1.1, 0.6, 0.2}, {2, 3}, false, "weights");
    checkTwoGradients({0.6, -1.2}, {2, 1}, {1.1, -0.9, 1.4}, {1, 3},
                      [&](Tensor& y, Tensor& x) { return Tensor::atan2(y, x) * weights; });
}

void atan2BoundariesAndAliases() {
    const double pi = std::acos(-1.0);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    Tensor y({1e-200, 1e200, 0}, {3}, true, "y");
    Tensor x({1e-200, 1e200, 0}, {3}, true, "x");
    auto angle = Tensor::atan2(y, x);
    expect(angle.fetchData(), {3}, {pi / 4, pi / 4, 0});
    angle.backward();
    const auto dy = y.fetchGrad();
    const auto dx = x.fetchGrad();
    expectNear(dy.rawData[0] * 1e-200, 0.5, "atan2 tiny y gradient");
    expectNear(dx.rawData[0] * 1e-200, -0.5, "atan2 tiny x gradient");
    expectNear(dy.rawData[1] * 1e200, 0.5, "atan2 large y gradient");
    expectNear(dx.rawData[1] * 1e200, -0.5, "atan2 large x gradient");
    expectNear(dy.rawData[2], nan, "atan2 y gradient at origin");
    expectNear(dx.rawData[2], nan, "atan2 x gradient at origin");

    Tensor finite(1.0, true, "finite");
    Tensor infinite(std::numeric_limits<double>::infinity(), true, "infinite");
    auto infiniteAngle = Tensor::atan2(finite, infinite);
    expect(infiniteAngle.fetchData(), {1}, {0});
    infiniteAngle.backward();
    expect(finite.fetchGrad(), {1}, {nan});
    expect(infinite.fetchGrad(), {1}, {nan});

    Tensor shared(2.0, true, "shared");
    Tensor::atan2(shared, shared).backward();
    expect(shared.fetchGrad(), {1}, {0});
    Tensor frozen(-1.0, false, "frozen");
    Tensor::atan2(frozen, shared).backward();
    expect(shared.fetchGrad(), {1}, {0.2});
    expect(frozen.fetchGrad(), {1}, {0});
    require(!frozen.impl->hasGradient(), "atan2 recorded a gradient for a frozen coordinate");

    Tensor empty(std::vector<double>{}, {2, 0}, true, "empty");
    Tensor::atan2(empty, shared).backward();
    expect(empty.fetchGrad(), {2, 0}, {});
    expect(shared.fetchGrad(), {1}, {0.2});
    require(!Tensor::atan2(frozen, frozen).impl->_backward, "Inference atan2 recorded a graph");
}

void batchedMatmulGradientMatchesFiniteDifference() {
    const std::vector<int> leftShape{2, 1, 2, 3};
    const std::vector<int> rightShape{1, 3, 3, 2};
    const std::vector<double> left{1, 2, -1, 0, 1, 3, 2, 0, 1, -2, 1, 2};
    const std::vector<double> right{1, -1, 2, 0, 0, 1, 1, 2, -1, 0, 3, 1, 0, 1, 1, -2, 2, 1};
    const Tensor weights({1, 2, 3, -1, 0, 1, -2, 1, 1, 1, 0, 2, 2, 1, -1, 0, 3, -2, 2, 1, -1, 1, 3, -2},
                         {2, 3, 2, 2}, false, "weights");

    checkTwoGradients(left, leftShape, right, rightShape, [&](Tensor& lhs, Tensor& rhs) {
        return Tensor::matmul(lhs, rhs) * weights;
    });
}

void softmaxGradientMatchesFiniteDifference() {
    const std::vector<int> shape{2, 3, 2};
    const std::vector<double> values{1, -1, 0.5, 0, -0.5, 1, 2, 1, 0, -1, 1.5, 0.5};
    const Tensor weights({1, 0, -1, 2, 0, 1, 2, -2, 0, 1, 1, 0}, shape, false, "weights");
    rash::Softmax softmax(1);
    Tensor input(values, shape, true, "logits");

    (softmax(input) * weights).backward();
    checkFiniteDifferences(values, shape, input.fetchGrad(), [&](const auto& perturbed) {
        Tensor logits(perturbed, shape, false, "logits");
        return static_cast<double>((softmax(logits) * weights).fetchData().sum());
    }, "Softmax");
}

}  // namespace

namespace {

void reshapeGradients() {
    Tensor input({1, 2, 3, 4, 5, 6}, {2, 3}, true, "reshape input");
    const Tensor weights({2, -4, 3, 0, 7, -2}, {3, 2}, false, "reshape weights");
    const auto out = input.reshape({3, 2});
    expect(out.fetchData(), {3, 2}, {1, 2, 3, 4, 5, 6});
    (out * weights + input.reshape({3, 2})).backward();
    expect(input.fetchGrad(), {2, 3}, {3, -3, 4, 1, 8, -1});

    input.reshape({1, 6}).backward();
    expect(input.fetchGrad(), {2, 3}, {4, -2, 5, 2, 9, 0});

    Tensor empty(std::vector<int>{0, 3}, true);
    empty.reshape({2, 0}).backward();
    expect(empty.fetchGrad(), {0, 3}, {});
    const auto plain = Tensor(2.0, false, "plain").reshape({1, 1});
    require(!plain.impl->requiresGrad && plain.impl->prev.empty(), "Plain reshape recorded a graph");
}

void cpuDeviceAndDetachedSnapshot() {
    Tensor tensor({1, 2}, {2}, true, "tensor");
    auto alias = tensor;
    require(&tensor.to_cpu() == &tensor && alias.device_idx() == -1, "CPU transfer changed the tensor");
    auto snapshot = tensor.detach();
    snapshot.rawData[0] = 7;
    expect(tensor.detach(), {2}, {1, 2});
    expectError<std::invalid_argument>([&] { tensor.to_gpu(-1); }, "A negative GPU index was accepted");
#ifndef RASH_ENABLE_CUDA
    expectError<std::runtime_error>([&] { tensor.to_gpu(); }, "The CPU build silently accepted a CUDA device");
#endif
}

}  // namespace

int main() {
    return rash_test::runCases({
        {"CPU device and detached snapshot", cpuDeviceAndDetachedSnapshot},
        {"seeded tensor initialization", seededTensorInitialization},
        {"unseeded and empty initialization", unseededAndEmptyInitialization},
        {"fresh graphs and constants", freshGraphsAndConstants},
        {"transpose with a weighted gradient", transposeWithWeightedGradient},
        {"permute and slice gradients", permuteAndSliceGradients},
        {"reshape gradients", reshapeGradients},
        {"elementwise finite differences", elementwiseGradientMatchesFiniteDifference},
        {"repeated binary gradient accumulation", repeatedBinaryGradients},
        {"unary math finite differences", unaryMathGradientsMatchFiniteDifferences},
        {"unary math domains and shapes", unaryMathDomainsAndShapes},
        {"exponential and logarithm boundaries", exponentialAndLogarithmBoundaries},
        {"inverse trig domains", inverseTrigDomains},
        {"broadcasted atan2 finite differences", atan2GradientsMatchFiniteDifferences},
        {"atan2 boundaries and aliased operands", atan2BoundariesAndAliases},
        {"batched matmul finite differences", batchedMatmulGradientMatchesFiniteDifference},
        {"Softmax finite differences", softmaxGradientMatchesFiniteDifference},
    });
}
