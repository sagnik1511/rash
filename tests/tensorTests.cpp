// make tests/tensorTests.cpp
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

#include "../rash/rash.hpp"
#include "testSupport.hpp"

using rash::Tensor;
using rash_test::expect;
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

void elementwiseGradientMatchesFiniteDifference() {
    const Tensor weights({0.4, -0.6, 0.8}, {3}, false, "weights");
    checkTwoGradients({0.6, 1.2}, {2, 1}, {1.1, 0.9, 1.4}, {1, 3},
                      [&](Tensor& left, Tensor& right) {
        auto difference = left * weights - right;
        return ((left + right).pow(3) - (difference / right).exp()) * weights;
    });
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

int main() {
    return rash_test::runCases({
        {"fresh graphs and constants", freshGraphsAndConstants},
        {"transpose with a weighted gradient", transposeWithWeightedGradient},
        {"elementwise finite differences", elementwiseGradientMatchesFiniteDifference},
        {"batched matmul finite differences", batchedMatmulGradientMatchesFiniteDifference},
        {"Softmax finite differences", softmaxGradientMatchesFiniteDifference},
    });
}
