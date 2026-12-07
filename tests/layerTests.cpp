#include "rash/nn.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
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

void fusedLinear() {
    rash::nn::Linear layer(2, 3);
    layer.weight().updateData(TensorMeta({1, 2, 3, 4, 5, 6}, {2, 3}));
    layer.bias().updateData(TensorMeta({-1, 0, 1}, {3}));
    Tensor input({1, 2, 3, 4, 5, 6, 7, 8}, {2, 2, 2}, true, "input");
    auto result = layer(input);
    expect(result.fetchData(), {2, 2, 3}, {8, 12, 16, 18, 26, 34, 28, 40, 52, 38, 54, 70});
    result.backward();
    expect(input.fetchGrad(), {2, 2, 2}, {6, 15, 6, 15, 6, 15, 6, 15});
    expect(layer.weight().fetchGrad(), {2, 3}, {16, 16, 16, 20, 20, 20});
    expect(layer.bias().fetchGrad(), {3}, {4, 4, 4});
    expect(layer(Tensor({1., 2.}, {2}, false, "vector"), false).fetchData(), {3}, {8, 12, 16});
    expect(layer(Tensor({2, 0, 2}), false).fetchData(), {2, 0, 3}, {});
}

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

void tiledConvolution() {
    constexpr int side = 9;
    constexpr int filterCount = 8;
    rash::nn::Conv2d layer(2, filterCount, 3, 1, 1);
    layer.weight().updateData(TensorMeta(std::vector<double>(filterCount * 18, 1.0), {filterCount, 2, 3, 3}));
    Tensor input(std::vector<double>(2 * side * side, 1.0), {1, 2, side, side}, true, "input");
    auto result = layer(input);

    std::vector<double> imageCounts;
    for (int y = 0; y < side; ++y) {
        for (int x = 0; x < side; ++x) {
            imageCounts.push_back((y == 0 || y == side - 1 ? 2 : 3) * (x == 0 || x == side - 1 ? 2 : 3));
        }
    }
    std::vector<double> output, dx, dw;
    for (int i = 0; i < filterCount; ++i) {
        for (double count : imageCounts) output.push_back(count * 2);
        for (int channel = 0; channel < 2; ++channel) {
            for (int y = 0; y < 3; ++y) {
                for (int x = 0; x < 3; ++x) dw.push_back((side - (y != 1)) * (side - (x != 1)));
            }
        }
    }
    for (int channel = 0; channel < 2; ++channel) {
        for (double count : imageCounts) dx.push_back(count * filterCount);
    }
    expect(result.fetchData(), {1, filterCount, side, side}, output);
    result.backward();
    expect(input.fetchGrad(), {1, 2, side, side}, dx);
    expect(layer.weight().fetchGrad(), {filterCount, 2, 3, 3}, dw);
    expect(layer.bias().fetchGrad(), {filterCount}, std::vector<double>(filterCount, side * side));
}

void convolution1d() {
    rash::nn::Conv1d layer(1, 1, 2, 2, 1);
    layer.weight().updateData(TensorMeta({2, 3}, {1, 1, 2}));
    layer.bias().updateData(TensorMeta(1.0));
    Tensor input({1, 2, 3, 4, 5, 6}, {2, 1, 3}, true, "signal");
    auto output = layer(input);
    expect(output.fetchData(), {2, 1, 2}, {4, 14, 13, 29});
    output.backward();
    expect(input.fetchGrad(), {2, 1, 3}, {3, 2, 3, 3, 2, 3});
    expect(layer.weight().fetchGrad(), {1, 1, 2}, {7, 14});
    expect(layer.bias().fetchGrad(), {1}, {4});
    require(!layer(input, false).impl->requiresGrad, "Conv1d inference recorded gradients");
    expectError<std::invalid_argument>([&] { layer(Tensor({1, 1, 4, 4})); }, "Conv1d accepted incorrect rank");
    expectError<std::invalid_argument>([&] { layer(Tensor({1, 2, 3})); }, "Conv1d accepted incorrect channels");
    expectError<std::invalid_argument>([] { rash::nn::Conv1d bad(1, 1, 2, 0); }, "Conv1d accepted zero stride");
}

void recurrentValues() {
    const Tensor sequence({0.2, 0.3}, {1, 2, 1}, false, "sequence");
    const Tensor initial({0.4}, {1, 1}, false, "initial");
    rash::nn::Rnn rnn(1, 1);
    rnn.inputWeight().updateData(TensorMeta({2.0}, {1, 1}));
    rnn.hiddenWeight().updateData(TensorMeta({0.5}, {1, 1}));
    const double first = std::tanh(0.6);
    expect(rnn.forward({sequence, initial}).fetchData(), {1, 2, 1}, {first, std::tanh(0.6 + 0.5 * first)});

    rash::nn::Lstm lstm(1, 1);
    lstm.inputWeight().updateData(TensorMeta({0, 0, 1, 0}, {1, 4}));
    lstm.hiddenWeight().updateData(TensorMeta({1, 4}));
    const double c1 = 0.5 * 0.4 + 0.5 * std::tanh(0.2);
    const double c2 = 0.5 * c1 + 0.5 * std::tanh(0.3);
    const auto state = lstm.forwardWithState(sequence, initial, initial);
    expect(state.sequence.fetchData(), {1, 2, 1}, {0.5 * std::tanh(c1), 0.5 * std::tanh(c2)});
    expect(state.hidden.fetchData(), {1, 1}, {0.5 * std::tanh(c2)});
    expect(state.cell.fetchData(), {1, 1}, {c2});
    lstm.infer();
    const auto begin = lstm.forwardWithState(sequence.slice(1, 0, 1), initial, initial);
    const auto end = lstm.forwardWithState(sequence.slice(1, 1, 2), begin.hidden, begin.cell);
    expect(end.hidden.fetchData(), {1, 1}, {0.5 * std::tanh(c2)});
    expect(end.cell.fetchData(), {1, 1}, {c2});
    require(!end.cell.impl->requiresGrad && end.cell.impl->prev.empty(), "Lstm recorded inference");

    rash::nn::Gru gru(1, 1);
    gru.inputWeight().updateData(TensorMeta({0, 0, 1}, {1, 3}));
    gru.hiddenWeight().updateData(TensorMeta({0, 0, 0.5}, {1, 3}));
    gru.hiddenBias().updateData(TensorMeta({0, 0, 0.2}, {3}));
    const double h1 = 0.5 * std::tanh(0.2 + 0.5 * (0.5 * 0.4 + 0.2)) + 0.5 * 0.4;
    const double h2 = 0.5 * std::tanh(0.3 + 0.5 * (0.5 * h1 + 0.2)) + 0.5 * h1;
    expect(gru.forward({sequence, initial}).fetchData(), {1, 2, 1}, {h1, h2});
    expectError<std::invalid_argument>([&] { gru.forward({sequence, initial, initial}); }, "Gru accepted a cell state");
    expectError<std::invalid_argument>([&] { rnn.forward({sequence, Tensor({2, 1})}); }, "Rnn accepted mismatched batch size");
    expectError<std::invalid_argument>([&] { lstm(Tensor({1, 0, 1})); }, "Lstm accepted zero steps");
    expectError<std::invalid_argument>([] { rash::nn::Rnn invalid(0, 1); }, "Rnn accepted zero features");
}

template <typename Objective>
void recurrentFiniteDifferences(Objective objective, const std::vector<Tensor>& leaves) {
    objective(true).backward();
    for (auto leaf : leaves) {
        const auto gradient = leaf.fetchGrad();
        auto values = leaf.fetchData();
        constexpr double step = 1e-5;
        for (std::size_t i = 0; i < values.rawData.size(); ++i) {
            const double original = values.rawData[i];
            values.rawData[i] = original + step;
            leaf.updateData(values);
            const auto plus = static_cast<double>(objective(false).fetchData().sum());
            values.rawData[i] = original - step;
            leaf.updateData(values);
            const auto minus = static_cast<double>(objective(false).fetchData().sum());
            values.rawData[i] = original;
            expectNear(gradient.rawData[i], (plus - minus) / (2 * step), "Recurrent derivative", 1e-6);
        }
        leaf.updateData(std::move(values));
        leaf.zeroGrad();
    }
}

void recurrentDerivatives() {
    rash::detail::defaultRandomEngine().seed(157);
    const Tensor input({0.1, 0.2, 0.3, 0, -0.1, 0.2, 0.4, 0.5, -0.4, 0.8, 0.2, -0.2}, {2, 3, 2}, true, "x");
    const Tensor initial({-0.2, 0.3, 0.4, -0.3}, {2, 2}, true, "h");
    const Tensor cell({0.3, -0.4, -0.2, 0.1}, {2, 2}, true, "c");
    const Tensor weights({0, -0.2, 0.3, -0.4, 0.1, 0.2, -0.3, 0.4, -0.5, 0.6, 0.7, -0.8}, {2, 3, 2}, false, "w");
    rash::nn::Rnn rnn(2, 2);
    rash::nn::Gru gru(2, 2);
    for (auto* layer : std::vector<rash::nn::Network*>{&rnn, &gru}) {
        auto leaves = layer->parameters();
        leaves.insert(leaves.end(), {input, initial});
        recurrentFiniteDifferences([&](bool train) { return layer->forward({input, initial}, train) * weights; }, leaves);
    }

    rash::nn::Lstm lstm(2, 2);
    auto leaves = lstm.parameters();
    leaves.insert(leaves.end(), {input, initial, cell});
    const Tensor scale(0.3, false, "state weight");
    recurrentFiniteDifferences([&](bool train) {
        if (train) lstm.train();
        else lstm.infer();
        const auto result = lstm.forwardWithState(input, initial, cell);
        return result.sequence * weights +
               (result.hidden + result.cell).reshape({2, 1, 2}) * scale;
    }, leaves);
}

void recurrentTiles() {
    rash::nn::Rnn layer(1, 1);
    layer.inputWeight().updateData(TensorMeta({2.0}, {1, 1}));
    layer.hiddenWeight().updateData(TensorMeta({1, 1}));
    constexpr int samplesCount = 9 * 19;
    std::vector<double> samples(samplesCount), expected(samplesCount), derivative(samplesCount);
    for (std::size_t i = 0; i < samples.size(); ++i) {
        samples[i] = static_cast<double>(i) / samplesCount - 0.5;
        expected[i] = std::tanh(2.0 * samples[i]);
        derivative[i] = 2.0 * (1.0 - expected[i] * expected[i]);
    }
    Tensor input(samples, {9, 19, 1}, true, "tiled");
    auto output = layer(input);
    expect(output.fetchData(), {9, 19, 1}, expected);
    output.backward();
    expect(input.fetchGrad(), {9, 19, 1}, derivative);
}

void recurrentLifetime() {
    rash::nn::Gru layer(2, 3);
    const Tensor input({1, 4, 2}, true);
    std::weak_ptr<rash::TensorImpl> abandoned;
    {
        auto output = layer(input);
        abandoned = output.impl;
    }
    require(abandoned.expired(), "Abandoned recurrence retained its output");
    auto trained = layer(input);
    trained.backward();
    require(trained.impl->prev.empty() && !trained.impl->_backward, "Backward retained recurrent tape");
    const auto evaluated = layer(input, false);
    require(evaluated.impl->prev.empty() && !evaluated.impl->requiresGrad, "Gru inference recorded gradients");
    expect(layer(Tensor({0, 4, 2}), false).fetchData(), {0, 4, 3}, {});
    require(layer.namedParameters().size() == 4, "Recurrent weights and biases were not registered");
}

void maxPooling() {
    rash::nn::MaxPool2d pool(2, 1);
    Tensor input({0, 9, 0, 1, 1, 1}, {1, 1, 2, 3}, true, "image");
    auto output = pool(input);
    expect(output.fetchData(), {1, 1, 1, 2}, {9, 9});
    output.backward();
    expect(input.fetchGrad(), {1, 1, 2, 3}, {0, 2, 0, 0, 0, 0});

    Tensor tied({-2, -2, -3, -4}, {1, 1, 2, 2}, true, "tied");
    auto maximum = rash::nn::MaxPool2d(2)(tied);
    expect(maximum.fetchData(), {1, 1, 1, 1}, {-2});
    tied.updateData(TensorMeta({-4, -3, -2, -1}, {1, 1, 2, 2}));
    maximum.backward();
    expect(tied.fetchGrad(), {1, 1, 2, 2}, {1, 0, 0, 0});

    rash::nn::MaxPool2d padded(2, 1, 1);
    padded.infer();
    const auto negative = padded(Tensor({-3.0}, {1, 1, 1, 1}, true, "negative"));
    expect(negative.fetchData(), {1, 1, 2, 2}, {-3, -3, -3, -3});
    require(!negative.impl->requiresGrad && negative.impl->prev.empty(), "MaxPool2d inference recorded gradients");
    require(padded.parameters().empty(), "MaxPool2d has learnable parameters");
}

void averagePooling() {
    rash::nn::AvgPool2d pool(2, 1, 1);
    Tensor input({1, 2, 3, 4}, {1, 1, 2, 2}, true, "image");
    auto output = pool(input);
    expect(output.fetchData(), {1, 1, 3, 3}, {1, 1.5, 2, 2, 2.5, 3, 3, 3.5, 4});
    output.backward();
    expect(input.fetchGrad(), {1, 1, 2, 2}, {2.25, 2.25, 2.25, 2.25});
    require(pool.parameters().empty(), "AvgPool2d has learnable parameters");

    Tensor empty(std::vector<int>{0, 1, 2, 2}, true);
    auto emptyOutput = pool(empty);
    expect(emptyOutput.fetchData(), {0, 1, 3, 3}, {});
    emptyOutput.backward();
    expect(empty.fetchGrad(), {0, 1, 2, 2}, {});
}

void poolingDerivatives() {
    rash::nn::MaxPool2d maximum({2, 3}, {1, 2}, {0, 1});
    rash::nn::AvgPool2d average({2, 3}, {1, 2}, {0, 1});
    Tensor input({1, 2, 3, 6, 5, 4, 6, 5, 4, 1, 2, 3,
                  -3, -2, -1, -6, -5, -4, 4, 1, 5, 6, 3, 2}, {2, 2, 2, 3}, true, "images");
    const TensorMeta weights({0.5, -0.2, 1, 0.7, -0.1, 0.6, 0.9, -1.5}, {2, 2, 1, 2});
    checkInputDerivative(input, weights, [&](const Tensor& value, bool train) { return maximum(value, train); });
    input.zeroGrad();
    checkInputDerivative(input, weights, [&](const Tensor& value, bool train) { return average(value, train); });
}

void invalidPooling() {
    rash::nn::MaxPool2d pool(2);
    expectError<std::invalid_argument>([&] { pool(Tensor({1, 2, 2}, false)); }, "Pooling accepted rank three");
    expectError<std::invalid_argument>([&] { pool(Tensor({1, 1, 1, 2}, false)); }, "Pooling accepted oversized kernel");
    expectError<std::invalid_argument>([] { rash::nn::AvgPool2d bad(2, 0); }, "Pooling accepted zero stride");
    expectError<std::invalid_argument>([] { rash::nn::AvgPool2d bad(2, 1, 2); }, "Pooling accepted excessive padding");
}

void adaptivePooling() {
    rash::nn::AdaptiveAvgPool2d pool(2);
    Tensor input({1, 2, 3, 4, 5, 6, 7, 8, 9}, {1, 1, 3, 3}, true, "image");
    auto output = pool(input);
    expect(output.fetchData(), {1, 1, 2, 2}, {3, 4, 6, 7});
    output.backward();
    expect(input.fetchGrad(), {1, 1, 3, 3}, {0.25, 0.5, 0.25, 0.5, 1, 0.5, 0.25, 0.5, 0.25});

    Tensor pixels({2, 5}, {1, 2, 1, 1}, true, "pixels");
    rash::nn::AdaptiveAvgPool2d larger({2, 3});
    auto expanded = larger(pixels);
    expect(expanded.fetchData(), {1, 2, 2, 3}, {2, 2, 2, 2, 2, 2, 5, 5, 5, 5, 5, 5});
    expanded.backward();
    expect(pixels.fetchGrad(), {1, 2, 1, 1}, {6, 6});
    require(!larger(pixels, false).impl->requiresGrad, "Adaptive pooling recorded inference");
    expectError<std::invalid_argument>([] { rash::nn::AdaptiveAvgPool2d invalid(0); }, "Pooling accepted empty output size");
    expectError<std::invalid_argument>([&] { pool(Tensor({1, 1, 0, 2})); }, "Pooling accepted empty spatial input");
}

void shapeLayers() {
    rash::nn::Flatten flatten(1, -2);
    rash::nn::Unflatten unflatten(-2, {2, 2});
    const std::vector<double> values{1, 2, 3, 4, 5, 6, 7, 8};
    Tensor input(values, {1, 2, 2, 2}, true, "input");
    auto flat = flatten(input);
    expect(flat.fetchData(), {1, 4, 2}, values);
    auto restored = unflatten(flat);
    expect(restored.fetchData(), {1, 2, 2, 2}, values);
    (restored * Tensor(values, {1, 2, 2, 2}, false, "weights")).backward();
    expect(input.fetchGrad(), {1, 2, 2, 2}, values);

    Tensor scalar({5.0}, {}, true, "scalar");
    auto scalarFlat = rash::nn::Flatten(0)(scalar);
    expect(scalarFlat.fetchData(), {1}, {5});
    scalarFlat.backward();
    expect(scalar.fetchGrad(), {}, {1});

    const Tensor empty(std::vector<int>{2, 0, 3}, true);
    auto emptyFlat = rash::nn::Flatten()(empty, false);
    expect(emptyFlat.fetchData(), {2, 0}, {});
    require(!emptyFlat.impl->requiresGrad, "Flatten recorded inference");
    expect(rash::nn::Unflatten(1, {0, 3})(emptyFlat).fetchData(), {2, 0, 3}, {});
    expectError<std::out_of_range>([&] { rash::nn::Flatten(4)(input); }, "Flatten accepted invalid axis");
    expectError<std::invalid_argument>([&] { rash::nn::Flatten(2, 1)(input); }, "Flatten accepted reversed dimensions");
    expectError<std::invalid_argument>([&] { unflatten(input); }, "Unflatten accepted a mismatched product");
}

void reshapeLayer() {
    rash::nn::Reshape layer({-1, 2, 2});
    const std::vector<double> values{1, 2, 3, 4, 5, 6, 7, 8};
    Tensor input(values, {4, 2}, true, "input");
    auto output = layer(input);
    expect(output.fetchData(), {2, 2, 2}, values);
    (output * Tensor(values, {2, 2, 2}, false, "weights")).backward();
    expect(input.fetchGrad(), {4, 2}, values);
    require(layer.parameters().empty(), "Reshape has parameters");
    require(!layer(input, false).impl->requiresGrad, "Reshape tracked inference");
    expect(layer(Tensor(std::vector<int>{0, 4})).fetchData(), {0, 2, 2}, {});

    const Tensor scalar(4.0, false, "scalar");
    expect(rash::nn::Reshape(std::vector<int>{})(scalar).fetchData(), {}, {4.0});
    expect(rash::nn::Reshape({2, 4})(input).fetchData(), {2, 4}, values);
    expectError<std::invalid_argument>([&] { layer(Tensor({3, 1})); }, "Reshape accepted nonintegral inference");
    expectError<std::invalid_argument>([&] { rash::nn::Reshape({2, 5})(input); }, "Reshape accepted mismatched size");
    expectError<std::invalid_argument>([] { rash::nn::Reshape bad({-1, -1}); }, "Reshape accepted two inferred axes");
    expectError<std::invalid_argument>([] { rash::nn::Reshape bad({0, -1}); }, "Reshape accepted ambiguous inference");
    expectError<std::invalid_argument>([] { rash::nn::Reshape bad({1, -2}); }, "Reshape accepted invalid negative axes");
}

void resizeValues() {
    Tensor input({1, 2, 3, 4}, {1, 1, 2, 2}, true, "image");
    rash::nn::Resize2d bilinear({3, 3});
    auto smooth = bilinear(input);
    expect(smooth.fetchData(), {1, 1, 3, 3}, {1, 1.5, 2, 2, 2.5, 3, 3, 3.5, 4});
    smooth.backward();
    expect(input.fetchGrad(), {1, 1, 2, 2}, {2.25, 2.25, 2.25, 2.25});

    input.zeroGrad();
    rash::nn::Resize2d nearest({3, 3}, rash::nn::Resize2d::Mode::Nearest);
    auto discrete = nearest(input);
    expect(discrete.fetchData(), {1, 1, 3, 3}, {1, 2, 2, 3, 4, 4, 3, 4, 4});
    discrete.backward();
    expect(input.fetchGrad(), {1, 1, 2, 2}, {1, 2, 2, 4});
    nearest.infer();
    require(!nearest(input).impl->requiresGrad, "Resize2d inference tracked gradients");
    require(nearest.parameters().empty(), "Resize2d has learnable parameters");

    expect(rash::nn::Resize2d({1, 1})(input).fetchData(), {1, 1, 1, 1}, {2.5});
    const Tensor empty(std::vector<int>{0, 1, 2, 2}, true);
    expect(bilinear(empty).fetchData(), {0, 1, 3, 3}, {});
    expectError<std::invalid_argument>([&] { bilinear(Tensor({1, 0, 2})); }, "Resize2d accepted rank three");
    expectError<std::invalid_argument>([&] { bilinear(Tensor({1, 1, 0, 2})); }, "Resize2d accepted an empty spatial axis");
    expectError<std::invalid_argument>([] { rash::nn::Resize2d bad({0, 2}); }, "Resize2d accepted zero output size");
}

void resizeDerivatives() {
    Tensor input({1, 2, 3, 0, 1, 2, -2, -1, 3, 2, 1, 0}, {2, 2, 1, 3}, true, "image");
    const TensorMeta weights({0, -1, 0.1, 3, 4, 0.2, -3, 2, 0.4, 0.5, 2, -4, 0, 1, -0.2, 2}, {2, 2, 2, 2});
    for (const auto mode : {rash::nn::Resize2d::Mode::Nearest, rash::nn::Resize2d::Mode::Bilinear}) {
        rash::nn::Resize2d layer({2, 2}, mode);
        checkInputDerivative(input, weights, [&](const Tensor& value, bool train) { return layer(value, train); });
        input.zeroGrad();
    }

    const double infinity = std::numeric_limits<double>::infinity();
    Tensor identity({2.0, infinity}, {1, 1, 1, 2}, true, "identity");
    auto same = rash::nn::Resize2d({1, 2})(identity);
    expect(same.fetchData(), {1, 1, 1, 2}, {2, infinity});
    same.backward();
    expect(identity.fetchGrad(), {1, 1, 1, 2}, {1, 1});
}

void embedding() {
    rash::nn::Embedding layer(3, 2, 0);
    const auto initial = layer.weight().fetchData();
    require(initial.rawData[0] == 0 && initial.rawData[1] == 0, "Embedding padding must start at zero");
    layer.weight().updateData(TensorMeta({9, 8, 1, 2, 3, 4}, {3, 2}));
    Tensor tokens({1, 0, 1, 2}, {2, 2}, true, "indices");
    auto output = layer(tokens);
    expect(output.fetchData(), {2, 2, 2}, {1, 2, 9, 8, 1, 2, 3, 4});
    // The lookup saves its forward rows even if the input token tensor is reused.
    tokens.updateData(TensorMeta({2, 0, 2, 1}, {2, 2}));
    const Tensor scale({2, 3, 7, 9, -3, 1, 4, -2}, {2, 2, 2}, false, "weights");
    (output * scale).backward();
    expect(layer.weight().fetchGrad(), {3, 2}, {0, 0, -1, 4, 4, -2});
    require(!tokens.impl->hasGradient(), "Embedding tracked discrete indices");
    require(layer.namedParameters().size() == 1 && layer.namedParameters()[0].first == "weight",
            "Embedding did not register its weight");
    expect(layer(Tensor(std::vector<int>{0}), false).fetchData(), {0, 2}, {});
    expect(layer(Tensor({2.0}, {}, false, "scalar index"), false).fetchData(), {2}, {3, 4});
    require(!layer(tokens, false).impl->requiresGrad, "Embedding recorded inference");
    for (double invalid : {-1.0, 3.0, 1.25, std::numeric_limits<double>::quiet_NaN()}) {
        expectError<std::invalid_argument>([&] { layer(Tensor(invalid, false, "index")); }, "Embedding accepted invalid index");
    }
    expectError<std::out_of_range>([] { rash::nn::Embedding invalid(3, 2, -4); }, "Embedding accepted invalid padding index");
}

void layerNormalization() {
    constexpr double epsilon = 0.25;
    rash::nn::LayerNorm layer(2, epsilon);
    layer.weight().updateData(TensorMeta({2, -1}, {2}));
    layer.bias().updateData(TensorMeta({1, 3}, {2}));
    Tensor input({1, 3, 8, 6}, {2, 2}, true, "input");
    const double a = 1.0 / std::sqrt(1.0 + epsilon);
    auto output = layer(input);
    expect(output.fetchData(), {2, 2}, {1 - 2 * a, 3 - a, 1 + 2 * a, 3 + a});
    const TensorMeta incoming({1, 2, 3, 4}, {2, 2});
    (output * Tensor(incoming, false, "incoming")).backward();
    expect(layer.weight().fetchGrad(), {2}, {2 * a, -2 * a});
    expect(layer.bias().fetchGrad(), {2}, {4, 6});
    layer.infer();
    const auto evaluated = layer(input);
    expect(evaluated.fetchData(), {2, 2}, {1 - 2 * a, 3 - a, 1 + 2 * a, 3 + a});
    require(!evaluated.impl->requiresGrad && evaluated.impl->prev.empty(), "LayerNorm inference recorded gradients");

    rash::nn::LayerNorm multiple({2, 2}, epsilon, false);
    Tensor image({1, 3, 2, 4, -2, 3, 8, 0}, {2, 2, 2}, true, "features");
    const TensorMeta weights({1, 2, -3, 4, -1, 3, 2, -2}, {2, 2, 2});
    checkInputDerivative(image, weights, [&](const Tensor& tensor, bool train) { return multiple(tensor, train); });
    require(multiple.namedState().empty(), "Non-affine LayerNorm has checkpoint state");
    auto empty = layer(Tensor(std::vector<int>{0, 2}, true), true);
    expect(empty.fetchData(), {0, 2}, {});
    empty.backward();
    expectError<std::invalid_argument>([&] { multiple(Tensor({2, 3, 2})); }, "LayerNorm accepted wrong trailing dimensions");
}

void groupNormalization() {
    rash::nn::GroupNorm layer(2, 4, 0.25);
    layer.weight().updateData(TensorMeta({1, 2, 3, 4}, {4}));
    Tensor input({1, 3, 5, 7, -8, -6, -4, -2, 7, 5, 3, 1, 2, 4, 6, 8}, {2, 4, 2}, true, "features");
    const double a = 1.0 / std::sqrt(5.25);
    expect(layer(input, false).fetchData(), {2, 4, 2},
           {-3 * a, -a, 2 * a, 6 * a, -9 * a, -3 * a, 4 * a, 12 * a,
            3 * a, a, -2 * a, -6 * a, -9 * a, -3 * a, 4 * a, 12 * a});
    const TensorMeta weights({1, -1, 2, 0, -1, 3, 2, -2, 0, 2, 3, 1, -1, 0, 3, 3}, {2, 4, 2});
    checkInputDerivative(input, weights, [&](const Tensor& value, bool train) { return layer(value, train); });
    expect(layer.weight().fetchGrad(), {4}, {0, -4 * a, 3 * a, 8 * a});
    expect(layer.bias().fetchGrad(), {4}, {2, 6, 1, 6});
    expect(layer(Tensor(std::vector<int>{0, 4, 2})).fetchData(), {0, 4, 2}, {});
    expectError<std::invalid_argument>([] { rash::nn::GroupNorm invalid(3, 4); }, "GroupNorm accepted indivisible channels");
    expectError<std::invalid_argument>([&] { layer(Tensor({2, 3, 2})); }, "GroupNorm accepted wrong channel count");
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

void foldedBatchNorm() {
    rash::nn::Linear linear(2, 2);
    rash::nn::BatchNorm norm(2, 0.01, 1.0);
    norm.weight().updateData(TensorMeta({0.5, -1.5}, {2}));
    norm.bias().updateData(TensorMeta({1., -0.3}, {2}));
    const Tensor x({1, 2, 3, 4, 5, 6}, {3, 2}, true, "x");
    norm(linear(x, false), true);
    const auto expected = norm(linear(x, false), false).fetchData();
    auto folded = rash::nn::foldBatchNorm(linear, norm);
    require(folded->parameters().empty(), "Folded Linear exposed trainable parameters");
    linear.weight().updateData(TensorMeta({2, 2, 2, 2}, {2, 2}));
    const auto inference = (*folded)(x, true);
    require(!inference.impl->requiresGrad, "Folded Linear recorded a graph");
    expect(inference.fetchData(), expected.shape(), expected.rawData);
    expectError<std::invalid_argument>([&] { (*folded)(Tensor({1, 3, 2})); },
                                      "Folded Linear accepted incompatible BatchNorm axes");

    rash::nn::Conv1d conv1(1, 2, 2, 1, 1);
    const auto sequence = x.reshape({3, 1, 2});
    norm(conv1(sequence, false), true);
    auto folded1 = rash::nn::foldBatchNorm(conv1, norm);
    const auto expected1 = norm(conv1(sequence, false), false).fetchData();
    expect((*folded1)(sequence).fetchData(), expected1.shape(), expected1.rawData);

    rash::nn::Conv2d conv2(1, 2, {1, 2}, {1, 2}, {0, 1});
    const auto image = x.reshape({3, 1, 1, 2});
    norm(conv2(image, false), true);
    auto folded2 = rash::nn::foldBatchNorm(conv2, norm);
    const auto expected2 = norm(conv2(image, false), false).fetchData();
    expect((*folded2)(image).fetchData(), expected2.shape(), expected2.rawData);
    expectError<std::invalid_argument>([&] { rash::nn::foldBatchNorm(conv2, rash::nn::BatchNorm(3)); },
                                      "Fold accepted mismatched output channels");
}

void lazyGradientReset() {
    Tensor x({2., 3.}, {2}, true, "x");
    (x * x).backward();
    expect(x.fetchGrad(), {2}, {4, 6});
    x.zeroGrad();
    expect(x.fetchGrad(), {2}, {0, 0});
    (x * x + x).backward();
    expect(x.fetchGrad(), {2}, {5, 7});
    (x + x).backward();
    expect(x.fetchGrad(), {2}, {7, 9});

    rash::nn::SGD momentum({x}, 0.01, 0.5);
    momentum.step();
    x.zeroGrad();
    momentum.step();
    expect(x.fetchData(), {2}, {1.895, 2.865});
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

    criterion::CrossEntropyLabels prepared({0, 1}, 2);
    const Tensor labelTensor({0, 1}, {2, 1}, true, "fixed class indices");
    const auto expected = loss.fetchData().rawData;
    for (const auto& labels : {criterion::crossEntropy(logits, prepared), criterion::crossEntropy(logits, labelTensor)}) {
        expect(labels.fetchData(), {1}, expected);
        logits.zeroGrad();
        auto objective = labels;
        objective.backward();
        expect(logits.fetchGrad(), {2, 1, 2}, {-0.25, 0.25, p / 2, -p / 2});
    }
    require(!labelTensor.impl->hasGradient(), "Class indices received a gradient");
    expectError<std::out_of_range>(
        [&] { (void)criterion::crossEntropy(logits, Tensor({0, 0.5}, {2}, false, "fractional label")); },
        "Cross-entropy accepted a fractional class index");
    expectError<std::invalid_argument>([&] { (void)criterion::crossEntropy(logits, criterion::CrossEntropyLabels({0, 1}, 3)); },
                                       "Cross-entropy accepted prepared labels with a different class count");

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
        {"Fused Linear values and gradients across ranks", fusedLinear},
        {"Tiled convolution partial block and gradients", tiledConvolution},
        {"BatchNorm inference snapshots", foldedBatchNorm},
        {"Lazy gradient reset and shared branches", lazyGradientReset},
        {"Conv2d forward and backward", convolution},
        {"Conv2d finite differences", convolutionDerivative},
        {"Conv1d channel-first values and gradients", convolution1d},
        {"Recurrent values and explicit starting states", recurrentValues},
        {"Recurrent finite differences", recurrentDerivatives},
        {"Recurrent graph lifetime and inference", recurrentLifetime},
        {"Recurrent input projection across partial tiles and batches", recurrentTiles},
        {"MaxPool2d ties, padding, overlap, and inference", maxPooling},
        {"AvgPool2d padding and overlap", averagePooling},
        {"Pooling finite differences across batches and channels", poolingDerivatives},
        {"Invalid pooling inputs", invalidPooling},
        {"Adaptive average pooling and overlapping gradients", adaptivePooling},
        {"Flatten and Unflatten preserve values and gradients", shapeLayers},
        {"Reshape fixes or infers an output shape", reshapeLayer},
        {"Resize2d nearest and bilinear values and gradients", resizeValues},
        {"Resize2d finite differences across batches and channels", resizeDerivatives},
        {"Embedding gathers and accumulates repeated rows", embedding},
        {"LayerNorm trailing axes and gradients", layerNormalization},
        {"GroupNorm grouping, affine parameters, and gradients", groupNormalization},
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
