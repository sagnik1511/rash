// make tests/tensorMetaTests.cpp
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include "../rash/tensorMeta.hpp"
#include "testSupport.hpp"

using rash::TensorMeta;
using rash_test::expect;
using rash_test::expectError;
using rash_test::expectNear;
using rash_test::require;

namespace {

void constructionAndStorage() {
    TensorMeta values(std::vector<int>{2, 3});
    expect(values, {2, 3}, {0, 0, 0, 0, 0, 0});
    require(values.ndim() == 2, "Incorrect rank");
    values.updateAll(4);
    expect(values, {2, 3}, {4, 4, 4, 4, 4, 4});

    auto copy = values;
    copy.rawData[0] = 9;
    expect(values, {2, 3}, {4, 4, 4, 4, 4, 4});
    expect(copy, {2, 3}, {9, 4, 4, 4, 4, 4});

    const auto* storage = copy.rawData.data();
    TensorMeta moved = std::move(copy);
    require(moved.rawData.data() == storage, "Move failed to transfer storage");
    expect(moved, {2, 3}, {9, 4, 4, 4, 4, 4});

    expectNear(static_cast<double>(TensorMeta(3).squeeze()), 3, "Rank-zero scalar");
    expectError<std::runtime_error>([&] { static_cast<void>(static_cast<double>(values)); },
                                    "Matrix was converted to a scalar");
    expectError<std::runtime_error>([] { TensorMeta({1, 2}, {2, 2}); },
                                    "Constructor accepted an incorrect payload length");
}

void randomInitialization() {
    TensorMeta values(std::vector<int>{3});
    std::minstd_rand engine(19);
    std::minstd_rand reference(19);
    std::normal_distribution<double> normal;
    values.init("normal", engine);
    std::vector<double> expected(3);
    for (double& value : expected) value = normal(reference);
    require(values.rawData == expected && engine == reference, "Normal initialization differs from the reference");

    std::mt19937_64 skewedEngine(42);
    auto skewedReference = skewedEngine;
    std::lognormal_distribution<double> lognormal;
    values.init("skewed", skewedEngine);
    for (double& value : expected) value = lognormal(skewedReference);
    require(values.rawData == expected && skewedEngine == skewedReference,
            "Skewed initialization differs from the log-normal reference");

    std::normal_distribution<double> custom(3.0, 0.25);
    auto customReference = custom;
    for (int fill = 0; fill < 2; ++fill) {
        values.fillRandomData(engine, custom);
        for (double& value : expected) value = customReference(reference);
        require(values.rawData == expected && engine == reference,
                "Filling copied or reset a caller-owned distribution");
    }
}

void elementwiseAndComparisons() {
    const TensorMeta input({-4, -1, 0, 2}, {2, 2});
    const TensorMeta row({2, 4}, {2});
    expect(input + row, {2, 2}, {-2, 3, 2, 6});
    expect(input - row, {2, 2}, {-6, -5, -2, -2});
    expect(input * row, {2, 2}, {-8, -4, 0, 8});
    expect(input / row, {2, 2}, {-2, -0.25, 0, 0.5});
    expect(-input, {2, 2}, {4, 1, 0, -2});
    expect(input / 2.0, {2, 2}, {-2, -0.5, 0, 1});
    expect(TensorMeta::abs(input), {2, 2}, {4, 1, 0, 2});
    expect(TensorMeta::pow(input, 3), {2, 2}, {-64, -1, 0, 8});
    expect(TensorMeta::exp(TensorMeta({0, std::log(2.0)}, {2})), {2}, {1, 2});

    const TensorMeta nonnegative({0, 1, 4, 9}, {2, 2});
    expect(TensorMeta::pow(nonnegative, 0.5), {2, 2}, {0, 1, 2, 3});
    expect(TensorMeta::sqrt(nonnegative), {2, 2}, {0, 1, 2, 3});
    expect(TensorMeta::log(TensorMeta({1, std::exp(2.0)}, {2})), {2}, {0, 2});
    expect(TensorMeta::log1p(TensorMeta({-0.5, 0}, {2})), {2}, {-std::log(2.0), 0});
    const double tiny = 1e-20;
    require(TensorMeta::log1p(TensorMeta(tiny)).rawData.front() == std::log1p(tiny),
            "log1p lost precision near zero");
    expect(TensorMeta::exp2(TensorMeta({-2, 0, 3, 4}, {2, 2})), {2, 2}, {0.25, 1, 8, 16});
    expect(TensorMeta::log2(TensorMeta({0.5, 8}, {2})), {2}, {-1, 3});
    expect(TensorMeta::log10(TensorMeta({0.01, 1000}, {2})), {2}, {-2, 3});
    require(TensorMeta::expm1(TensorMeta(tiny)).rawData.front() == std::expm1(tiny),
            "expm1 lost precision near zero");

    const double rightAngle = std::acos(-1.0) / 2.0;
    const TensorMeta angles({-rightAngle, 0, rightAngle}, {3});
    expect(TensorMeta::sin(angles), {3}, {-1, 0, 1});
    expect(TensorMeta::cos(angles), {3}, {0, 1, 0});

    const TensorMeta trigInput({-1, 0, 1}, {3});
    expect(TensorMeta::tan(trigInput), {3}, {-std::tan(1.0), 0, std::tan(1.0)});
    expect(TensorMeta::asin(trigInput), {3}, {-rightAngle, 0, rightAngle});
    expect(TensorMeta::acos(trigInput), {3}, {2 * rightAngle, rightAngle, 0});
    expect(TensorMeta::atan(trigInput), {3}, {-rightAngle / 2, 0, rightAngle / 2});
    expect(TensorMeta::sinh(trigInput), {3}, {-std::sinh(1.0), 0, std::sinh(1.0)});
    expect(TensorMeta::cosh(trigInput), {3}, {std::cosh(1.0), 1, std::cosh(1.0)});

    const TensorMeta y({1, -1}, {2, 1});
    const TensorMeta x({1, -1}, {1, 2});
    expect(TensorMeta::atan2(y, x), {2, 2},
           {rightAngle / 2, 3 * rightAngle / 2, -rightAngle / 2, -3 * rightAngle / 2});
    expectError<std::length_error>([&] { TensorMeta::atan2(y, TensorMeta({1, 2, 3}, {3, 1})); },
                                   "atan2 accepted incompatible shapes");

    const TensorMeta threshold({-4, 2}, {2});
    expect(input > threshold, {2, 2}, {0, 0, 1, 0});
    expect(input >= threshold, {2, 2}, {1, 0, 1, 1});
    expect(input < threshold, {2, 2}, {0, 1, 0, 0});
    expect(input <= threshold, {2, 2}, {1, 1, 0, 1});
    expect(input >= 0.0, {2, 2}, {0, 0, 1, 1});
    expectError<std::length_error>([&] { input + TensorMeta({1, 2, 3}, {3}); },
                                   "Accepted incompatible broadcast shapes");
}

void layoutAndReductions() {
    TensorMeta input({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, {2, 2, 3});
    auto permuted = input.permute({2, 0, 1});
    expect(permuted, {3, 2, 2}, {0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11});
    expect(permuted.permute({1, 2, 0}), {2, 2, 3}, input.rawData);

    const TensorMeta withSingleton({1, 2, 3, 4, 5, 6}, {2, 1, 3});
    auto storageOrder = withSingleton.permute({0, -1, 1});
    expect(storageOrder, {2, 3, 1}, withSingleton.rawData);
    storageOrder.rawData.front() = -1;
    expect(withSingleton, {2, 1, 3}, {1, 2, 3, 4, 5, 6});
    expect(withSingleton.permute({-1, 0, 1}), {3, 2, 1}, {1, 4, 2, 5, 3, 6});
    expect(input.transpose(), {2, 3, 2}, {0, 3, 1, 4, 2, 5, 6, 9, 7, 10, 8, 11});
    require(TensorMeta::fetchStride(input) == std::vector<int>{6, 3, 1}, "Incorrect row-major strides");
    expect(input.unsqueeze(0).unsqueeze(-1).squeeze({0, -1}), {2, 2, 3}, input.rawData);

    expect(input.sum({1}), {2, 3}, {3, 5, 7, 15, 17, 19});
    expect(input.mean({0, 2}, true), {1, 2, 1}, {4, 7});
    expect(input.min({1}), {2, 3}, {0, 1, 2, 6, 7, 8});
    expect(input.max({1}), {2, 3}, {3, 4, 5, 9, 10, 11});

    TensorMeta empty(std::vector<int>{2, 0, 3});
    const double infinity = std::numeric_limits<double>::infinity();
    expect(empty.sum({1}), {2, 3}, {0, 0, 0, 0, 0, 0});
    expect(empty.min({1}), {2, 3}, std::vector<double>(6, infinity));
    expect(empty.max({1}), {2, 3}, std::vector<double>(6, -infinity));
}

void slicesAcrossAxes() {
    const TensorMeta input({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
                            12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23}, {2, 3, 4});
    expect(input.slice(0, 1, 2), {1, 3, 4}, {12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23});
    expect(input.slice({{}, {1, 3}, {std::nullopt, std::nullopt, -2}}), {2, 2, 2},
           {7, 5, 11, 9, 19, 17, 23, 21});
    expect(input.slice({{1, 2}, {-5, -1}}), {1, 2, 4}, {12, 13, 14, 15, 16, 17, 18, 19});
    expect(input.slice(-1, std::nullopt, -1, -1), {2, 3, 0}, {});
    expect(input.slice(-1, std::nullopt, std::nullopt, (std::numeric_limits<int>::min)()),
           {2, 3, 1}, {3, 7, 11, 15, 19, 23});
    expect(input.slice({}), input.shape(), input.rawData);
    expect(TensorMeta(std::vector<int>{2, 0, 4}).slice(1, std::nullopt, std::nullopt, -1),
           {2, 0, 4}, {});
    expect(TensorMeta({7.0}, std::vector<int>{}).slice({}), {}, {7.0});
    expect(TensorMeta().slice({}), {}, {});
    expectError<std::invalid_argument>([&] { input.slice(0, 0, 1, 0); }, "Accepted a zero step");
    expectError<std::out_of_range>([&] { input.slice(-4, 0, 1); }, "Accepted an invalid axis");
    expectError<std::invalid_argument>([&] { input.slice({{}, {}, {}, {}}); }, "Accepted excess ranges");
}

void independentlyBroadcastMatrixBatches() {
    // Each left matrix broadcasts across the right batch axis and vice versa.
    const TensorMeta left({1, 2, 3, 4, 2, 0, 0, 2}, {2, 1, 2, 2});
    const TensorMeta right({1, 0, 0, 1, 0, 1, 1, 0, 2, 1, 0, 3}, {1, 3, 2, 2});
    const std::vector<int> shape{2, 3, 2, 2};
    require(TensorMeta::fetchMatmulSize(left, right) == shape, "Incorrect broadcasted matmul shape");
    expect(TensorMeta::matmul(left, right), shape,
           {1, 2, 3, 4, 2, 1, 4, 3, 2, 7, 6, 15, 2, 0, 0, 2, 0, 2, 2, 0, 4, 2, 0, 6});

    const TensorMeta emptyLeft(std::vector<int>{2, 0});
    const TensorMeta emptyRight(std::vector<int>{0, 3});
    expect(TensorMeta::matmul(emptyLeft, emptyRight), {2, 3}, {0, 0, 0, 0, 0, 0});

    const TensorMeta incompatible(std::vector<int>{4, 3, 2, 2});
    require(!TensorMeta::validateMatmul(left, incompatible), "Unexpected batch compatibility");
    expectError<std::logic_error>([&] { TensorMeta::matmul(left, incompatible); },
                                   "Accepted incompatible batch dimensions");
}

}  // namespace

namespace {

void reshapeStorage() {
    TensorMeta input({1, 2, 3, 4, 5, 6}, {2, 3});
    auto reshaped = input.reshape({3, 1, 2});
    expect(reshaped, {3, 1, 2}, {1, 2, 3, 4, 5, 6});
    reshaped.rawData[0] = 10;
    expect(input, {2, 3}, {1, 2, 3, 4, 5, 6});
    expect(TensorMeta(3.0).reshape({}), {}, {3});
    expect(TensorMeta(std::vector<int>{0, 2}).reshape({1, 0}), {1, 0}, {});
    expectError<std::runtime_error>([&] { input.reshape({2, 2}); }, "Reshape accepted a different element count");
    expectError<std::invalid_argument>([&] { input.reshape({-1, 3}); }, "Reshape accepted an inferred dimension");
}

}  // namespace

int main() {
    return rash_test::runCases({
        {"construction and storage", constructionAndStorage},
        {"random initialization", randomInitialization},
        {"elementwise operations and comparisons", elementwiseAndComparisons},
        {"layout and reductions", layoutAndReductions},
        {"slices across axes", slicesAcrossAxes},
        {"reshape storage", reshapeStorage},
        {"independently broadcast matrix batches", independentlyBroadcastMatrixBatches},
    });
}
