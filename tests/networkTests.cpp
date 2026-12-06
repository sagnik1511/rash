// make tests/networkTests.cpp
#include <memory>
#include <random>
#include <stdexcept>

#include "../rash/rash.hpp"
#include "testSupport.hpp"

namespace {

using rash::Linear;
using rash::Network;
using rash::Tensor;
using rash::TensorMeta;
using rash_test::expect;
using rash_test::expectError;
using rash_test::require;

void linearForwardAndGradients() {
    Linear layer(2, 2);
    layer.weight().updateData(TensorMeta({2, 3, -1, 4}, {2, 2}));
    layer.bias().updateData(TensorMeta({1, -2}, {2}));
    Tensor input({1, 2, 3, 4}, {2, 2}, true, "input");

    auto output = layer(input, true);
    expect(output.fetchData(), {2, 2}, {1, 9, 3, 23});
    require(output.impl->requiresGrad && !output.impl->prev.empty(), "Training forward omitted its graph");
    output.backward();
    expect(input.fetchGrad(), {2, 2}, {5, 3, 5, 3});
    expect(layer.weight().fetchGrad(), {2, 2}, {4, 4, 6, 6});
    expect(layer.bias().fetchGrad(), {2}, {2, 2});

    auto inference = layer(input, false);
    expect(inference.fetchData(), {2, 2}, {1, 9, 3, 23});
    require(!inference.impl->requiresGrad && inference.impl->prev.empty() && !inference.impl->_backward,
            "Inference recorded a graph");
    inference.backward();
    expect(layer.weight().fetchGrad(), {2, 2}, {4, 4, 6, 6});

    Tensor vector({1, 2}, {2}, false, "vector");
    expect(layer(vector, false).fetchData(), {2}, {1, 9});
    Tensor batch({1, 2, 3, 4}, {2, 1, 2}, false, "batch");
    expect(layer(batch, false).fetchData(), {2, 1, 2}, {1, 9, 3, 23});
    expectError<std::invalid_argument>([&] { layer.forward({}, true); }, "Linear accepted missing input");
    Tensor wrong({3});
    expectError<std::invalid_argument>([&] { layer(wrong, false); }, "Linear accepted the wrong feature dimension");
    expectError<std::invalid_argument>([] { Linear invalid(0, 2); }, "Linear accepted an empty feature dimension");
    require(layer(input, true).impl->requiresGrad, "An inference exception left training disabled");
}

void seededInitialization() {
    std::mt19937 first(42);
    std::mt19937 second(42);
    Linear left(4, 2, first);
    Linear right(4, 2, second);
    const auto weights = left.weight().fetchData();
    require(weights.rawData == right.weight().fetchData().rawData, "Seeded weights differ");
    for (double value : weights.rawData) {
        require(value >= -0.5 && value <= 0.5, "Linear weight outside the fan-in bound");
    }
    expect(left.bias().fetchData(), {2}, {0, 0});
}

class SharedBlock final : public Network {
   public:
    SharedBlock() : projection_(addModule<Linear>("projection", 1, 1)) {
        projection_.weight().updateData(TensorMeta({2}, {1, 1}));
        projection_.bias().updateData(TensorMeta(1.0));
        registerParameter("tied_weight", projection_.weight());
    }

    std::weak_ptr<rash::TensorImpl> intermediate;

   private:
    Linear& projection_;
    rash::ReLU activation_;

    Tensor forwardImpl(Inputs inputs, bool train) override {
        if (inputs.size() != 2) throw std::invalid_argument("SharedBlock expects two inputs");
        const auto* input = inputs.begin();
        auto first = projection_(input[0], train);
        intermediate = first.impl;
        return activation_(first + projection_(input[1], train));
    }
};

class Parent final : public Network {
   public:
    explicit Parent(bool forwardTrainFlag = true)
        : block_(addModule<SharedBlock>("block")), forwardTrainFlag_(forwardTrainFlag) {}

    SharedBlock& block() { return block_; }

   private:
    SharedBlock& block_;
    bool forwardTrainFlag_;

    Tensor forwardImpl(Inputs inputs, bool train) override {
        return block_.forward(inputs, forwardTrainFlag_ ? train : true);
    }
};

void sharedParametersAndGraphLifetime() {
    Parent model;
    auto parameters = model.namedParameters();
    require(parameters.size() == 2, "Shared parameter was listed twice");
    require(parameters[0].first == "block.projection.weight" && parameters[1].first == "block.projection.bias",
            "Nested parameter names or order are incorrect");

    Tensor first(2.0, true, "first");
    Tensor second(3.0, true, "second");
    auto result = model.forward({first, second}, true);
    expect(result.fetchData(), {1}, {12});
    require(!model.block().intermediate.expired(), "Training graph did not hold an intermediate");
    result.backward();
    require(model.block().intermediate.expired(), "Backward retained an intermediate");
    expect(parameters[0].second.fetchGrad(), {1, 1}, {5});
    expect(parameters[1].second.fetchGrad(), {1}, {2});
    expect(first.fetchGrad(), {1}, {2});
    expect(second.fetchGrad(), {1}, {2});

    const auto inference = model.forward({first, second}, false);
    expect(inference.fetchData(), {1}, {12});
    require(model.block().intermediate.expired(), "Evaluation retained an intermediate");
    require(inference.impl->prev.empty() && !inference.impl->requiresGrad, "Evaluation recorded a graph");

    // An outer inference call suppresses recording even if a child passes true.
    Parent nested(false);
    auto nestedResult = nested.forward({first, second}, false);
    require(nestedResult.impl->prev.empty() && nested.block().intermediate.expired(),
            "A nested forward reenabled gradient recording");

    model.forward({first, second}, true);
    require(model.block().intermediate.expired(), "Discarding the output retained a graph");
}

class Identity final : public Network {
    Tensor forwardImpl(Inputs inputs, bool) override { return *inputs.begin(); }
};

void inferenceDetachesPassthrough() {
    Identity identity;
    Tensor input(3.0, true, "input");
    auto tracked = input.pow(2);
    auto output = identity.forward({tracked}, false);
    expect(output.fetchData(), {1}, {9});
    require(!output.impl->requiresGrad && output.impl->prev.empty(), "Inference returned the input graph");
    output.backward();
    expect(input.fetchGrad(), {1}, {0});
    tracked.backward();
    expect(input.fetchGrad(), {1}, {6});
}

template <typename Optimizer>
void fitLinearModel(double rate) {
    Linear model(1, 1);
    model.weight().updateData(TensorMeta({0}, {1, 1}));
    Optimizer optimizer(model.parameters(), rate);
    Tensor input({-1, 0, 1}, {3, 1}, false, "input");
    Tensor target({-1, 1, 3}, {3, 1}, false, "target");
    for (int step = 0; step < 300; ++step) {
        optimizer.zeroGrad();
        auto loss = (model(input, true) - target).pow(2);
        loss.backward();
        optimizer.step();
    }
    const auto result = model(input, false).fetchData();
    const auto expected = target.fetchData();
    for (std::size_t i = 0; i < result.rawData.size(); ++i) {
        rash_test::expectNear(result.rawData[i], expected.rawData[i], "Linear prediction", 1e-5);
    }
}

}  // namespace

int main() {
    return rash_test::runCases({
        {"linear values, gradients, shapes, and modes", linearForwardAndGradients},
        {"seeded linear initialization", seededInitialization},
        {"shared parameters and graph lifetime", sharedParametersAndGraphLifetime},
        {"inference detaches a passthrough", inferenceDetachesPassthrough},
        {"SGD trains a Linear module", [] { fitLinearModel<rash::SGD>(0.1); }},
        {"Adam trains a Linear module", [] { fitLinearModel<rash::Adam>(0.05); }},
    });
}
