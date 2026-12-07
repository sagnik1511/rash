#include "rash/nn.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "testSupport.hpp"

namespace {

using rash::Tensor;
using rash::TensorMeta;
namespace criterion = rash::nn::criterion;
using rash_test::expect;
using rash_test::expectError;
using rash_test::expectNear;
using rash_test::require;

void convolution() {
    rash::nn::Conv2d conv(1, 1, 2);
    conv.weight().updateData(TensorMeta({1, 0, 0, 1}, {1, 1, 2, 2}));
    conv.bias().updateData(TensorMeta(1.0));
    Tensor x({1, 2, 3, 4, 5, 6, 7, 8, 9}, {1, 1, 3, 3}, true, "x");
    auto y = conv(x, true);
    expect(y.fetchData(), {1, 1, 2, 2}, {7, 9, 13, 15});
    y.backward();
    expect(x.fetchGrad(), {1, 1, 3, 3}, {1, 1, 0, 1, 2, 1, 0, 1, 1});
    expect(conv.weight().fetchGrad(), {1, 1, 2, 2}, {12, 16, 24, 28});
    expect(conv.bias().fetchGrad(), {1}, {4});

    rash::nn::Conv2d padded(1, 1, {1, 2}, {1, 2}, {0, 1});
    padded.weight().updateData(TensorMeta({10, 1}, {1, 1, 1, 2}));
    const auto result = padded(Tensor({1, 2, 3}, {1, 1, 1, 3}, true, "row"), false);
    expect(result.fetchData(), {1, 1, 1, 2}, {1, 23});
    require(!result.impl->requiresGrad && result.impl->prev.empty(), "Conv2d inference recorded gradients");
    expectError<std::invalid_argument>([&] { conv(Tensor({1, 1, 1, 3}, false), true); },
                                       "Conv2d accepted oversized kernel");
    expectError<std::invalid_argument>([] { rash::nn::Conv2d bad(1, 1, 2, 0); }, "Conv2d accepted zero stride");
}

template <class Forward>
void checkInputDerivative(Tensor& input, const TensorMeta& weights, Forward forward) {
    const auto function = [&](bool train) {
        return forward(input, train) * Tensor(weights, false, "weights");
    };
    function(true).backward();
    const auto gradient = input.fetchGrad();
    auto data = input.fetchData();
    constexpr double step = 1e-5;
    for (std::size_t i = 0; i < data.rawData.size(); ++i) {
        const double original = data.rawData[i];
        data.rawData[i] = original + step;
        input.updateData(data);
        const auto plus = static_cast<double>(function(true).fetchData().sum());
        data.rawData[i] = original - step;
        input.updateData(data);
        const auto minus = static_cast<double>(function(true).fetchData().sum());
        data.rawData[i] = original;
        expectNear(gradient.rawData[i], (plus - minus) / (2 * step), "Layer derivative", 1e-5);
    }
    input.updateData(std::move(data));
}

void convolutionDerivative() {
    rash::nn::Conv2d conv(2, 2, {2, 2}, {1, 2}, {1, 0});
    conv.weight().updateData(TensorMeta({0.1, 0.2, -0.3, 0.4, 0.5, 0.6, -0.7, 0.8,
                                       -0.1, 0.4, 0.3, 0.2, -0.5, 0.8, 0.7, -0.6}, {2, 2, 2, 2}));
    Tensor input({1, 0, -1, 2, 0.5, 4, -3, 2}, {1, 2, 2, 2}, true, "image");
    checkInputDerivative(input, TensorMeta({0.5, -0.1, 0.6, 0.7, -0.8, 0.9}, {1, 2, 3, 1}),
                         [&](const Tensor& value, bool train) { return conv(value, train); });
}

void batchNorm() {
    rash::nn::BatchNorm norm(2, 1e-5, 1.0);
    Tensor x({1, 2, 3, 6}, {2, 2}, true, "x");
    const double a = 1.0 / std::sqrt(1.0 + 1e-5);
    const double b = 2.0 / std::sqrt(4.0 + 1e-5);
    auto train = norm(x, true);
    expect(train.fetchData(), {2, 2}, {-a, -b, a, b});
    expect(norm.runningMean(), {2}, {2, 4});
    expect(norm.runningVariance(), {2}, {2, 8});
    train.backward();
    expect(x.fetchGrad(), {2, 2}, {0, 0, 0, 0});
    expect(norm.bias().fetchGrad(), {2}, {2, 2});
    expect(norm.weight().fetchGrad(), {2}, {0, 0});
    auto evaluation = norm(x, false);
    expect(evaluation.fetchData(), {2, 2}, {-1.0 / std::sqrt(2.0 + 1e-5), -2.0 / std::sqrt(8.0 + 1e-5),
                                          1.0 / std::sqrt(2.0 + 1e-5), 2.0 / std::sqrt(8.0 + 1e-5)});
    require(!evaluation.impl->requiresGrad && norm.parameters().size() == 2, "BatchNorm evaluation or parameter count");
    expect(norm.runningVariance(), {2}, {2, 8});
    expectError<std::invalid_argument>([&] { norm(Tensor({0, 2}, false), true); }, "BatchNorm accepted empty batch");

    rash::nn::BatchNorm single(1, 1e-5, 1.0);
    expect(single(Tensor({3.0}, {1, 1, 1}, false, "single"), true).fetchData(), {1, 1, 1}, {0});
    expect(single.runningVariance(), {1}, {0});
}

void batchNormDerivative() {
    rash::nn::BatchNorm norm(2, 0.02, 0.0);
    norm.weight().updateData(TensorMeta({0.7, -1.2}, {2}));
    Tensor input({1, 2, 5, 4, 3, 2, -2, 0}, {2, 2, 2}, true, "features");
    checkInputDerivative(input, TensorMeta({0.5, -0.1, 0.6, 0.7, -0.8, 0.9, 0.2, -0.3}, {2, 2, 2}),
                         [&](const Tensor& value, bool train) { return norm(value, train); });
    expect(norm.runningMean(), {2}, {0, 0});
}

void dropout() {
    const std::vector<double> ones(64, 1.0);
    Tensor x(ones, {8, 8}, true, "x");
    rash::nn::Dropout layer(0.5, 42), reference(0.5, 42);
    auto evaluation = layer(x, false);
    expect(evaluation.fetchData(), {8, 8}, ones);
    require(!evaluation.impl->requiresGrad && layer.parameters().empty(), "Dropout evaluation or parameter count");
    auto result = layer(x, true);
    auto values = result.fetchData();
    expect(reference(x, true).fetchData(), {8, 8}, values.rawData);
    const auto kept = std::count(values.rawData.begin(), values.rawData.end(), 2.0);
    require(kept > 0 && kept < 64 && std::count(values.rawData.begin(), values.rawData.end(), 0.0) == 64 - kept,
            "Dropout did not apply inverted scaling");
    const auto second = layer(x, true);
    require(second.fetchData().rawData != values.rawData, "Dropout reused a previous mask");
    result.backward();
    expect(x.fetchGrad(), {8, 8}, values.rawData);

    x.zeroGrad();
    rash::nn::Dropout all(1.0), none(0.0);
    all(x, true).backward();
    expect(x.fetchGrad(), {8, 8}, std::vector<double>(64, 0.0));
    require(none(x, true).impl == x.impl, "Zero Dropout should return its input");
    expectError<std::invalid_argument>([] { rash::nn::Dropout bad(std::numeric_limits<double>::quiet_NaN()); },
                                       "Dropout accepted NaN probability");
}

void setAttentionWeights(rash::nn::MultiheadAttention& layer, bool zeroScores) {
    const TensorMeta identity({1, 0, 0, 1}, {2, 2});
    for (auto [name, parameter] : layer.namedParameters()) {
        if (name.find(".bias") != std::string::npos) continue;
        if (zeroScores && (name == "query.weight" || name == "key.weight")) {
            parameter.updateData(TensorMeta({0, 0, 0, 0}, {2, 2}));
        } else {
            parameter.updateData(identity);
        }
    }
}

void attention() {
    rash::nn::MultiheadAttention attention(2, 2), masked(2, 2, true);
    setAttentionWeights(attention, true);
    setAttentionWeights(masked, true);
    const Tensor seq({1, 10, 3, 30}, {1, 2, 2}, true, "tokens");
    const auto full = attention(seq, false);
    expect(full.fetchData(), {1, 2, 2}, {2, 20, 2, 20});
    require(!full.impl->requiresGrad && attention.namedParameters().size() == 8, "Attention inference or projections");
    expect(masked(seq, false).fetchData(), {1, 2, 2}, {1, 10, 2, 20});
    Tensor q({0, 0}, {1, 1, 2}, true, "query");
    Tensor k({0, 0, 0, 0}, {1, 2, 2}, true, "key");
    Tensor v({2, 8, 4, 10}, {1, 2, 2}, true, "value");
    auto cross = attention.forward({q, k, v}, true);
    expect(cross.fetchData(), {1, 1, 2}, {3, 9});
    cross.backward();
    expect(v.fetchGrad(), {1, 2, 2}, {0.5, 0.5, 0.5, 0.5});
    auto causal = masked(seq, true) * Tensor({1, 1, 0, 0}, {1, 2, 2}, false, "first token only");
    causal.backward();
    expect(seq.fetchGrad(), {1, 2, 2}, {1, 1, 0, 0});
    expectError<std::invalid_argument>([&] { masked.forward({q, k, v}, false); },
                                       "Causal attention accepted different query and key lengths");
    expectError<std::invalid_argument>([] { rash::nn::MultiheadAttention invalid(3, 2); },
                                       "Attention accepted fractional head size");
}

void attentionDerivative() {
    for (const int heads : {1, 2}) {
        rash::nn::MultiheadAttention model(2, heads);
        setAttentionWeights(model, false);
        Tensor input({0.3, -0.2, 0.5, 0.7, -0.4, 0.1, 0.2, 0.9}, {2, 2, 2}, true, "tokens");
        const TensorMeta weights({0.4, -0.1, 0.6, 0.2, 0.5, -0.3, 0.1, 0.9}, {2, 2, 2});
        checkInputDerivative(input, weights, [&](const Tensor& x, bool train) { return model(x, train); });
        auto projection = model.namedParameters().front();
        require(projection.first == "query.weight", "Attention query projection was not registered");
        projection.second.zeroGrad();
        checkInputDerivative(projection.second, weights,
                             [&](const Tensor&, bool train) { return model(input, train); });
    }
}

void crossEntropyLoss() {
    Tensor logits({1000, 1000, 1000, 999}, {2, 1, 2}, true, "logits");
    auto loss = criterion::crossEntropy(logits, {0, 1});
    expect(loss.fetchData(), {1}, {(std::log(2.0) + 1.0 + std::log1p(std::exp(-1.0))) / 2});
    (loss * Tensor(2.0, false, "scale")).backward();
    const double p = 1.0 / (1.0 + std::exp(-1.0));
    expect(logits.fetchGrad(), {2, 1, 2}, {-0.5, 0.5, p, -p});

    const auto single = criterion::crossEntropy(Tensor(1200.0, false, "single class"), {0});
    expect(single.fetchData(), {1}, {0});
    expect(rash::nn::crossEntropy(Tensor(1200.0, false, "legacy cross entropy"), {0}).fetchData(), {1}, {0});
    require(!single.impl->requiresGrad, "Untracked loss recorded a graph");
    expectError<std::invalid_argument>([&] { criterion::crossEntropy(logits, {0}); },
                                       "Cross-entropy accepted missing row labels");
    expectError<std::out_of_range>([&] { criterion::crossEntropy(logits, {0, 2}); },
                                  "Cross-entropy accepted an invalid label");
    expectError<std::out_of_range>([&] { criterion::crossEntropy(logits, {-1, 0}); },
                                  "Cross-entropy accepted a negative label");
    expectError<std::invalid_argument>(
        [] { criterion::crossEntropy(Tensor(std::vector<int>{0, 2}, false), {}); },
        "Cross-entropy accepted an empty batch");
}

void regressionLosses() {
    Tensor prediction({3, -1, 2, 0}, {2, 2}, true, "prediction");
    Tensor target({1, 1, 2, -1}, {2, 2}, true, "target");
    const auto squared = criterion::meanSquaredError(prediction, target);
    auto absolute = criterion::meanAbsoluteError(prediction, target);
    expect(squared.fetchData(), {1}, {2.25});
    expect(absolute.fetchData(), {1}, {1.25});

    target.updateData(TensorMeta({0, 0, 0, 0}, {2, 2}));
    (squared * Tensor(2.0, false, "scale")).backward();
    expect(prediction.fetchGrad(), {2, 2}, {2, -2, 0, 1});
    prediction.zeroGrad();
    absolute.backward();
    expect(prediction.fetchGrad(), {2, 2}, {0.25, -0.25, 0, 0.25});
    require(!target.impl->hasGradient(), "Loss differentiated a fixed target");

    const rash::detail::InferenceGuard guard;
    const auto inference = criterion::meanSquaredError(prediction, target);
    require(!inference.impl->requiresGrad && inference.impl->prev.empty(), "Loss recorded an inference graph");
    expect(inference.fetchData(), {1}, {3.5});
}

void binaryLoss() {
    Tensor logits({1000, -1000, 1000, -1000, 0}, {5}, true, "logits");
    const Tensor target({0, 1, 1, 0, 0.25}, {5}, false, "target");
    const auto loss = criterion::binaryCrossEntropyWithLogits(logits, target);
    expect(loss.fetchData(), {1}, {(2000.0 + std::log(2.0)) / 5});
    (loss * Tensor(5.0, false, "scale")).backward();
    expect(logits.fetchGrad(), {5}, {1, -1, 0, 0, 0.25});

    Tensor confident({40, -40}, {2}, true, "confident logits");
    const Tensor matched({1, 0}, {2}, false, "matched targets");
    criterion::binaryCrossEntropyWithLogits(confident, matched).backward();
    const auto tail = confident.fetchGrad();
    require(tail.rawData[0] < 0.0 && tail.rawData[1] > 0.0, "Confident logits lost their gradient tails");

    Tensor moderate({-1.2, 0.0, 0.7}, {3}, true, "moderate logits");
    const Tensor soft({0.2, 0.8, 1.0}, {3}, false, "soft targets");
    checkInputDerivative(moderate, TensorMeta(2.0), [&](const Tensor& input, bool) {
        return criterion::binaryCrossEntropyWithLogits(input, soft);
    });
}

void chainedLosses() {
    Tensor input({1.5, -0.5}, {2}, true, "input");
    const Tensor half(0.5, false, "half");
    const Tensor two(2.0, false, "two");
    const Tensor target({1, 1}, {2}, false, "target");

    (input * Tensor(1.0, false, "seed contribution")).backward();
    const auto logits = input * two;
    const auto squared = criterion::meanSquaredError(logits, target);
    const auto cross = criterion::crossEntropy(logits, {1});
    auto objective = squared * half + squared * half + cross * two;
    objective.backward();

    const double p = 1.0 / (1.0 + std::exp(-4.0));
    expect(logits.fetchGrad(), {2}, {2 + 2 * p, -2 - 2 * p});
    expect(input.fetchGrad(), {2}, {5 + 4 * p, -3 - 4 * p});
}

void rejectInvalidLossInputs() {
    const Tensor input({0.5, 1.0}, {2}, false, "input");
    const Tensor wrongShape({0.5, 1.0}, {1, 2}, false, "target");
    expectError<std::invalid_argument>([&] { criterion::meanSquaredError(input, wrongShape); },
                                       "MSE accepted mismatched shapes");
    const Tensor empty(std::vector<int>{0}, false);
    expectError<std::invalid_argument>([&] { criterion::meanAbsoluteError(empty, empty); },
                                       "MAE accepted empty tensors");
    const Tensor invalid({0.0, 1.1}, {2}, false, "target");
    expectError<std::invalid_argument>([&] { criterion::binaryCrossEntropyWithLogits(input, invalid); },
                                       "Binary cross-entropy accepted a target greater than one");
    const Tensor nanTarget({std::numeric_limits<double>::quiet_NaN(), 0.0}, {2}, false, "target");
    expectError<std::invalid_argument>([&] { criterion::binaryCrossEntropyWithLogits(input, nanTarget); },
                                       "Binary cross-entropy accepted a NaN target");
}

}  // namespace

int main() {
    return rash_test::runCases({
        {"Conv2d forward and backward", convolution},
        {"Conv2d finite differences", convolutionDerivative},
        {"BatchNorm running statistics and modes", batchNorm},
        {"BatchNorm finite differences", batchNormDerivative},
        {"Dropout training and inference", dropout},
        {"Attention shapes, causal and cross attention", attention},
        {"Attention finite differences", attentionDerivative},
        {"Stable cross-entropy and gradients", crossEntropyLoss},
        {"Regression losses and gradients", regressionLosses},
        {"Stable binary cross-entropy and gradients", binaryLoss},
        {"Chained losses with shared inputs and accumulated gradients", chainedLosses},
        {"Invalid loss inputs", rejectInvalidLossInputs},
    });
}
