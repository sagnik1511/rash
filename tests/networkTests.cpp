// make tests/networkTests.cpp
#include <cmath>
#include <memory>
#include <optional>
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
    model.train();
    auto result = model.forward({first, second});
    expect(result.fetchData(), {1}, {12});
    require(!model.block().intermediate.expired(), "Training graph did not hold an intermediate");
    result.backward();
    require(model.block().intermediate.expired(), "Backward retained an intermediate");
    expect(parameters[0].second.fetchGrad(), {1, 1}, {5});
    expect(parameters[1].second.fetchGrad(), {1}, {2});
    expect(first.fetchGrad(), {1}, {2});
    expect(second.fetchGrad(), {1}, {2});

    model.infer();
    const auto inference = model.forward({first, second});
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

void tensorBatchForward() {
    class Samples final : public rash::TensorDataLoader {
    public:
        Samples() : TensorDataLoader(2) {}
    private:
        std::optional<TensorMeta> fetch_item(int index) override {
            if (index >= 2) return std::nullopt;
            return TensorMeta(static_cast<double>(index + 1));
        }
    };
    class DoubleInput final : public Network {
    public:
        const Tensor* expected = nullptr;
        bool passedByReference = false;
    private:
        Tensor forwardImpl(const Tensor& input, bool) override {
            passedByReference = &input == expected;
            return input + input;
        }
    };

    Samples samples;
    auto batch = samples.next();
    require(batch.size(0) == 2, "The loader did not return a batch");
    DoubleInput model;
    model.expected = &batch;
    expect(model(batch, false).fetchData(), {2, 1}, {2, 4});
    require(model.passedByReference, "Forward copied the batched tensor handle");
    expect(model.forward({batch}, false).fetchData(), {2, 1}, {2, 4});
    expectError<std::invalid_argument>([&] { model.forward({batch, batch}, false); },
                                       "A single-input model accepted two inputs");

    Tensor tracked(batch.fetchData(), true, "tracked batch");
    auto output = model.forward(tracked, true);
    output.backward();
    expect(tracked.fetchGrad(), {2, 1}, {2, 2});
}

void persistentTrainingAndInferenceModes() {
    class Block final : public Network {
       public:
        Block() : norm(addModule<rash::nn::BatchNorm>("norm", 1, 1e-5, 1.0)),
                  dropout_(addModule<rash::nn::Dropout>("dropout", 1.0)) {}

        rash::nn::BatchNorm& norm;

       private:
        rash::nn::Dropout& dropout_;

        Tensor forwardImpl(const Tensor& input, bool) override {
            return dropout_(norm(input));
        }
    };
    class Model final : public Network {
       public:
        Model() : block(addModule<Block>("block")) {}

        Block& block;

       private:
        Tensor forwardImpl(const Tensor& input, bool) override { return block(input); }
    };

    Model model;
    const Tensor training({2.0, 6.0}, {2, 1}, false, "training");
    const Tensor probe({10.0, 14.0}, {2, 1}, false, "probe");
    auto first = model(training);
    expect(first.fetchData(), {2, 1}, {0, 0});
    require(first.impl->requiresGrad, "Default training mode did not record gradients");
    expect(model.block.norm.runningMean(), {1}, {4});

    model.infer();
    const auto prediction = model(probe);
    const double inverseStd = 1.0 / std::sqrt(8.0 + 1e-5);
    expect(prediction.fetchData(), {2, 1}, {6 * inverseStd, 10 * inverseStd});
    require(!prediction.impl->requiresGrad, "Inference mode recorded gradients");
    const auto childPrediction = model.block(probe);
    expect(childPrediction.fetchData(), {2, 1}, {6 * inverseStd, 10 * inverseStd});
    expect(model.block.norm.runningMean(), {1}, {4});

    model.train();
    auto resumed = model(probe);
    expect(resumed.fetchData(), {2, 1}, {0, 0});
    require(resumed.impl->requiresGrad, "Switching back to training did not record a graph");
    expect(model.block.norm.runningMean(), {1}, {12});

    Linear linear(1, 1);
    linear.infer();
    require(linear(training, true).impl->requiresGrad, "Explicit training did not override stored inference");
    require(!linear(training).impl->requiresGrad, "Explicit training changed the stored mode");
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

void networkDeviceTransfers() {
    Linear model(2, 1);
    const auto weight = model.weight().detach();
    require(&model.to_cpu() == &model, "CPU transfer changed the model reference");
    expect(model.weight().detach(), {2, 1}, weight.rawData);
    rash_test::expectError<std::invalid_argument>([&] { model.to_gpu(-1); }, "A negative GPU index was accepted");
#ifndef RASH_ENABLE_CUDA
    rash_test::expectError<std::runtime_error>([&] { model.to_gpu(); }, "The CPU build silently accepted a CUDA GPU");
#endif
}

}  // namespace

int main() {
    return rash_test::runCases({
        {"network device transfers", networkDeviceTransfers},
        {"linear values, gradients, shapes, and modes", linearForwardAndGradients},
        {"seeded linear initialization", seededInitialization},
        {"shared parameters and graph lifetime", sharedParametersAndGraphLifetime},
        {"inference detaches a passthrough", inferenceDetachesPassthrough},
        {"batched tensors reach the single-input callback", tensorBatchForward},
        {"persistent modes reach nested BatchNorm and Dropout", persistentTrainingAndInferenceModes},
        {"SGD trains a Linear module", [] { fitLinearModel<rash::SGD>(0.1); }},
        {"Adam trains a Linear module", [] { fitLinearModel<rash::Adam>(0.05); }},
    });
}
