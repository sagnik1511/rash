// make tests/tensorRegression.cpp
#include <cmath>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "../rash/rash.hpp"

using rash::Tensor;
using rash::TensorMeta;
using rash::ReLU;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void expect(const TensorMeta& actual, const std::vector<int>& shape, const std::vector<double>& values) {
    require(actual.shape() == shape, "Unexpected tensor shape");
    require(actual.rawData.size() == values.size(), "Unexpected payload size");
    for (std::size_t i = 0; i < values.size(); ++i) {
        require(std::abs(actual.rawData[i] - values[i]) < 1e-9, "Unexpected tensor value");
    }
}

void graphLifetimeAndGradients() {
    Tensor input(2, false, "input");
    std::weak_ptr<rash::TensorImpl> dropped;
    {
        auto output = input + input;
        dropped = output.impl;
        require(output.impl->grad.rawData.empty(), "Inference allocated a gradient");
        require(output.impl->prev.empty(), "Inference recorded a graph edge");
    }
    require(dropped.expired(), "Inference output leaked");

    Tensor leaf(2, true, "x");
    expect(leaf.fetchGrad(), {1}, {0});
    require(leaf.impl->grad.rawData.empty(), "Reading an absent gradient materialized it");
    {
        auto output = (leaf + leaf).pow(2);
        dropped = output.impl;
    }
    require(dropped.expired(), "Abandoned training output leaked");

    auto shared = leaf + leaf;
    auto loss = (shared + input) + (shared + Tensor(3, false, "temporary"));
    loss.backward();
    expect(leaf.fetchGrad(), {1}, {4});
    require(loss.impl->prev.empty() && shared.impl->prev.empty(), "Backward retained graph edges");

    leaf.zeroGrad();
    auto fresh = (leaf * Tensor(3, false, "temporary")).exp();
    fresh.backward();
    expect(leaf.fetchGrad(), {1}, {3 * std::exp(6.0)});
    expect(input.fetchGrad(), {1}, {0});

    auto tag = input;
    for (int i = 0; i < 16; ++i) tag = tag + tag;
    require(tag.impl->tag.size() < 32, "Derived operation tags grew with the graph");
}

void largeGraphAndInPlaceUpdate() {
    Tensor leaf(1.0, true, "leaf");
    auto output = leaf;
    for (int i = 0; i < 256; ++i) {
        output = output + leaf;
    }
    output.backward();
    expect(leaf.fetchGrad(), {1}, {257});

    Tensor parameter({2.0, -3.0}, {2}, true, "parameter");
    auto alias = parameter;
    const auto before = parameter.fetchData();
    const double* storage = parameter.impl->data_.rawData.data();
    parameter.applyGradient(0.5);
    expect(parameter.fetchData(), {2}, {2, -3});
    parameter.updateGrad(TensorMeta({4.0, -2.0}, {2}));
    parameter.applyGradient(0.5);
    expect(alias.fetchData(), {2}, {0, -2});
    expect(before, {2}, {2, -3});
    expect(parameter.fetchGrad(), {2}, {4, -2});
    require(parameter.impl->data_.rawData.data() == storage, "Gradient update replaced data storage");
}

void elementwiseAndBroadcastGradients() {
    Tensor left({10, 20, 30}, {1, 3}, true, "left");
    Tensor right({1, 2, 3, 4}, {2, 2, 1}, true, "right");
    auto output = left + right;
    expect(output.fetchData(), {2, 2, 3}, {11, 21, 31, 12, 22, 32, 13, 23, 33, 14, 24, 34});
    output.backward();
    expect(left.fetchGrad(), {1, 3}, {4, 4, 4});
    expect(right.fetchGrad(), {2, 2, 1}, {3, 3, 3, 3});

    TensorMeta inplace({1, 2}, {2});
    const double* storage = inplace.rawData.data();
    inplace += inplace;
    require(inplace.rawData.data() == storage, "Same-shape addition replaced storage");
    expect(inplace, {2}, {2, 4});
    TensorMeta moved = std::move(inplace);
    require(moved.rawData.data() == storage, "TensorMeta move copied storage");

    Tensor values({-2, 0, 3}, {3}, true, "values");
    ReLU relu;
    auto activated = relu(values);
    expect(activated.fetchData(), {3}, {0, 0, 3});
    activated.backward();
    expect(values.fetchGrad(), {3}, {0, 0, 1});
}

void pointwiseActivations() {
    Tensor logits({-1000, -2, 0, 2, 1000}, {5}, true, "logits");
    auto sigmoid = rash::Sigmoid{}(logits);
    expect(sigmoid.fetchData(), {5}, {0, 0.11920292202211755, 0.5, 0.8807970779778823, 1});
    sigmoid.backward();
    expect(logits.fetchGrad(), {5}, {0, 0.1049935854035065, 0.25, 0.1049935854035065, 0});

    Tensor input({-1, 0, 1}, {3}, true, "input");
    Tensor weights({-2, 3, 4}, {3}, false, "weights");
    auto tanh = rash::Tanh{}(input);
    expect(tanh.fetchData(), {3}, {-0.7615941559557649, 0, 0.7615941559557649});
    (tanh * weights).backward();
    expect(input.fetchGrad(), {3}, {-0.8399486832280522, 3, 1.6798973664561044});

    input.zeroGrad();
    auto leaky = rash::LeakyReLU{0.2}(input);
    expect(leaky.fetchData(), {3}, {-0.2, 0, 1});
    leaky.backward();
    expect(input.fetchGrad(), {3}, {0.2, 0.2, 1});

    const Tensor inference(-2.0, false, "input");
    expect(rash::LeakyReLU{}(inference).fetchData(), {1}, {-0.02});
    std::weak_ptr<rash::TensorImpl> dropped;
    {
        auto output = rash::Sigmoid{}(inference);
        dropped = output.impl;
        require(output.impl->prev.empty() && !output.impl->_backward, "Activation recorded an inference graph");
    }
    require(dropped.expired(), "Discarded activation output leaked");
}

void softmaxAxesAndGradients() {
    Tensor logits({1000, 1001, 1002, -1000, -999, -998}, {2, 3}, true, "logits");
    const std::vector<double> distribution{0.0900305731703805, 0.2447284710547976, 0.6652409557748219,
                                           0.0900305731703805, 0.2447284710547976, 0.6652409557748219};
    auto probabilities = rash::Softmax{}(logits);
    expect(probabilities.fetchData(), {2, 3}, distribution);
    probabilities.backward();
    expect(logits.fetchGrad(), {2, 3}, {0, 0, 0, 0, 0, 0});

    for (const int axis : {0, -2}) {
        Tensor input({0, std::log(3.0), std::log(3.0), 0}, {2, 2}, true, "input");
        Tensor weights({1, 2, 3, 6}, {2, 2}, false, "weights");
        auto columns = rash::Softmax{axis}(input);
        expect(columns.fetchData(), {2, 2}, {0.25, 0.75, 0.75, 0.25});
        (columns * weights).backward();
        expect(input.fetchGrad(), {2, 2}, {-0.375, -0.75, 0.375, 0.75});
    }

    Tensor empty(TensorMeta(std::vector<int>{2, 0}), true, "empty");
    auto emptyOutput = rash::Softmax{}(empty);
    expect(emptyOutput.fetchData(), {2, 0}, {});
    emptyOutput.backward();
    expect(empty.fetchGrad(), {2, 0}, {});

    bool invalidAxisRejected = false;
    try {
        rash::Softmax{2}(logits);
    } catch (const std::out_of_range&) {
        invalidAxisRejected = true;
    }
    require(invalidAxisRejected, "Softmax accepted an axis outside the input rank");
}

void matrixProducts() {
    Tensor left({1, 2, 3, 4, 5, 6}, {2, 3}, true, "left");
    Tensor right({1, 2, 3, 4, 5, 6}, {3, 2}, true, "right");
    expect(left.fetchData().transpose(), {3, 2}, {1, 4, 2, 5, 3, 6});
    auto product = Tensor::matmul(left, right);
    expect(product.fetchData(), {2, 2}, {22, 28, 49, 64});
    product.backward();
    expect(left.fetchGrad(), {2, 3}, {3, 7, 11, 3, 7, 11});
    expect(right.fetchGrad(), {3, 2}, {5, 5, 7, 7, 9, 9});

    Tensor vector({1, 2, 3}, {3}, true, "vector");
    auto dot = Tensor::matmul(vector, vector);
    expect(dot.fetchData(), {1}, {14});
    dot.backward();
    expect(vector.fetchGrad(), {3}, {2, 4, 6});

    vector.zeroGrad();
    right.zeroGrad();
    auto row = Tensor::matmul(vector, right);
    expect(row.fetchData(), {2}, {22, 28});
    row.backward();
    expect(vector.fetchGrad(), {3}, {3, 7, 11});
    expect(right.fetchGrad(), {3, 2}, {1, 1, 2, 2, 3, 3});

    vector.zeroGrad();
    left.zeroGrad();
    auto column = Tensor::matmul(left, vector);
    expect(column.fetchData(), {2}, {14, 32});
    column.backward();
    expect(vector.fetchGrad(), {3}, {5, 7, 9});
    expect(left.fetchGrad(), {2, 3}, {1, 2, 3, 1, 2, 3});

    Tensor batch({1, 2, 3, 4, 5, 6, 7, 8}, {2, 2, 2}, true, "batch");
    Tensor weights({1, 10}, {2, 1}, true, "weights");
    auto batched = Tensor::matmul(batch, weights);
    expect(batched.fetchData(), {2, 2, 1}, {21, 43, 65, 87});
    batched.backward();
    expect(batch.fetchGrad(), {2, 2, 2}, {1, 10, 1, 10, 1, 10, 1, 10});
    expect(weights.fetchGrad(), {2, 1}, {16, 20});

    Tensor shortVector({1, 10}, {2}, true, "vector");
    auto batchColumn = Tensor::matmul(batch, shortVector);
    expect(batchColumn.fetchData(), {2, 2}, {21, 43, 65, 87});
    batchColumn.backward();
    expect(shortVector.fetchGrad(), {2}, {16, 20});

    shortVector.zeroGrad();
    auto batchRow = Tensor::matmul(shortVector, batch);
    expect(batchRow.fetchData(), {2, 2}, {31, 42, 75, 86});
    batchRow.backward();
    expect(shortVector.fetchGrad(), {2}, {14, 22});
}

template <typename Error, typename Function>
void expectError(Function function, const char* message) {
    try {
        function();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error(message);
}

void publicBoundaries() {
    TensorMeta matrix({-1, -2, -3, -4, -5, -6}, {2, 3});
    expect(matrix.max(), {1}, {-1});
    expect(matrix.min(), {1}, {-6});
    expect(matrix.mean(), {1}, {-3.5});
    expect(matrix.mean({-1}, true), {2, 1}, {-2, -5});
    expect(matrix.sum({0}, true), {1, 3}, {-5, -7, -9});
    expect(matrix.max({0}), {3}, {-1, -2, -3});
    expect(matrix.sum({0, -1}, true), {1, 1}, {-21});
    expect(matrix.permute({-1, 0}), {3, 2}, {-1, -4, -2, -5, -3, -6});
    expect(matrix.unsqueeze(-1).squeeze(-1), {2, 3}, {-1, -2, -3, -4, -5, -6});
    expect(TensorMeta(3.0).squeeze() + matrix, {2, 3}, {2, 1, 0, -1, -2, -3});
    expectError<std::invalid_argument>([&] { matrix.sum({0, -2}); }, "Duplicate reduction axes were accepted");
    expectError<std::out_of_range>([&] { matrix.mean({2}); }, "Invalid reduction axis was accepted");
    expectError<std::out_of_range>([&] { matrix.transpose(0, 2); }, "Invalid transpose axis was accepted");
    expectError<std::invalid_argument>([&] { matrix.permute({0, 0}); }, "Duplicate permutation axis was accepted");
    expectError<std::invalid_argument>([] { TensorMeta(std::vector<int>{0, -1}); }, "Negative dimension was accepted");
    expectError<std::length_error>(
        [] { TensorMeta(std::vector<int>{std::numeric_limits<int>::max(), 2}); },
        "Tensor size overflow was accepted");

    TensorMeta empty(std::vector<int>{0, 3});
    expect(empty + matrix.sum({0}, true), {0, 3}, {});
    std::ostringstream printed;
    printed << empty;
    require(printed.str() == "[]", "Printing an empty tensor failed");

    const TensorMeta vector({1, 2}, {2});
    const TensorMeta batch({1, 2, 3, 4, 5, 6, 7, 8}, {2, 2, 2});
    require(TensorMeta::fetchMatmulSize(vector, vector) == std::vector<int>{1}, "Invalid dot product shape");
    require(TensorMeta::fetchMatmulSize(vector, batch) == TensorMeta::matmul(vector, batch).shape(),
            "Vector-by-batch shape inference disagrees with matmul");
    require(TensorMeta::fetchMatmulSize(batch, vector) == TensorMeta::matmul(batch, vector).shape(),
            "Batch-by-vector shape inference disagrees with matmul");
    require(!TensorMeta::validateMatmul(matrix, vector), "Incompatible K dimensions passed validation");
    const TensorMeta emptyBatch(std::vector<int>{0, 2, 2});
    const TensorMeta singletonBatch(std::vector<int>{1, 2, 2});
    expect(TensorMeta::matmul(emptyBatch, singletonBatch), {0, 2, 2}, {});

    Tensor x(0.0, true, "x");
    x.pow(0).backward();
    expect(x.fetchGrad(), {1}, {0});
    expectError<std::invalid_argument>([&] { x.updateData(matrix); }, "Wrong-shaped data update was accepted");
    expectError<std::invalid_argument>([&] { x.updateGrad(matrix); }, "Wrong-shaped gradient update was accepted");

    Tensor negativeInfinity(-std::numeric_limits<double>::infinity(), true, "input");
    auto relu = rash::ReLU{}(negativeInfinity);
    expect(relu.fetchData(), {1}, {0});
    relu.backward();
    expect(negativeInfinity.fetchGrad(), {1}, {0});
}

int main() {
    graphLifetimeAndGradients();
    largeGraphAndInPlaceUpdate();
    elementwiseAndBroadcastGradients();
    pointwiseActivations();
    softmaxAxesAndGradients();
    matrixProducts();
    publicBoundaries();
}
