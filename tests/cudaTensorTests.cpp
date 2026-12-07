#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <vector>
#include <stdexcept>
#include <string>

#include <cuda_runtime_api.h>
#include "rash/nn.hpp"

namespace {

using rash::Tensor;
using rash::TensorMeta;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void equal(const TensorMeta& expected, const TensorMeta& actual) {
    require(expected.shape() == actual.shape(), "Shapes differ");
    require(expected.rawData.size() == actual.rawData.size(), "Payload sizes differ");
    for (std::size_t i = 0; i < expected.rawData.size(); ++i) {
        const double tolerance = 1e-10 * (1.0 + std::abs(expected.rawData[i]));
        require(std::abs(expected.rawData[i] - actual.rawData[i]) <= tolerance, "CPU and CUDA values differ");
    }
}

template <class Run>
void rejects(Run run) {
    try {
        run();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Expected device validation to reject the operation");
}

class SharedLinear : public rash::Network {
public:
    SharedLinear() : layer_(addModule<rash::nn::Linear>("layer", 3, 3)) {
        layer_.weight().updateData(TensorMeta({0.2, 0.7, -0.2, -0.5, 1.5, -0.2, 0.75, 0.1, -0.2}, {3, 3}));
        layer_.bias().updateData(TensorMeta({1.0, 2.1, -1.0}, {3}));
        registerBuffer("fixed", fixed);
    }

    Tensor fixed{4.0, false, "fixed"};

private:
    rash::nn::Linear& layer_;
    rash::nn::ReLU relu_;

    Tensor forwardImpl(const Tensor& input, bool) override {
        return layer_(relu_(layer_(input)));
    }
};

void compareTraining() {
    SharedLinear cpu, gpu;
    auto alias = gpu.parameters().front();
    gpu.to_gpu();
    require(alias.device_idx() == 0, "Parameter aliases must see the transfer");
    require(gpu.fixed.device_idx() == 0 && gpu.fixed.detach().rawData.front() == 4.0, "Buffer did not move");

    const Tensor inputs({1, 2, 3, -4, 2, 0, 3, 1, -1, 8, 0.2, 4}, {2, 2, 3}, true, "inputs");
    const Tensor targets({1, 0, 2, 3, -2, 0, 4, -8, 1, 0, -5, 3}, {2, 2, 3}, false, "targets");
    Tensor dx(inputs.detach(), true, "input on GPU"), dy(targets.detach(), false, "target on GPU");
    dx.to_gpu(0);
    dy.to_gpu(0);
    dx.to_gpu();  // Moving to the current GPU is a no-op.
    equal(inputs.detach(), dx.detach());
    require(dx.size(-1) == 3 && dx.shape() == inputs.shape(), "GPU shape metadata is incorrect");
    rejects([&] { (void)gpu(inputs); });
    rejects([&] { (void)(dx + dx); });
    rejects([&] { (void)rash::nn::criterion::meanSquaredError(dx, targets); });

    rash::nn::SGD cpuOptimizer(cpu.parameters(), 0.01), gpuOptimizer(gpu.parameters(), 0.01);
    for (int step = 0; step < 3; ++step) {
        cpuOptimizer.zeroGrad();
        gpuOptimizer.zeroGrad();
        const auto output = cpu(inputs), deviceOutput = gpu(dx);
        require(deviceOutput.device_idx() == 0, "Linear result left GPU");
        equal(output.detach(), deviceOutput.detach());
        auto loss = rash::nn::criterion::meanSquaredError(output, targets);
        auto deviceLoss = rash::nn::criterion::meanSquaredError(deviceOutput, dy);
        rejects([&] { deviceLoss.to_cpu(); });
        equal(loss.detach(), deviceLoss.detach());
        loss.backward();
        deviceLoss.backward();
        equal(inputs.fetchGrad(), dx.fetchGrad());
        for (std::size_t i = 0; i < cpu.parameters().size(); ++i) {
            equal(cpu.parameters()[i].fetchGrad(), gpu.parameters()[i].fetchGrad());
        }
        require(deviceLoss.impl->prev.empty(), "Backward retained the device graph");
        if (step == 1) {
            const auto cpuNorm = rash::nn::clipGradNorm(cpu.parameters(), 0.5);
            const auto gpuNorm = rash::nn::clipGradNorm(gpu.parameters(), 0.5);
            require(std::abs(cpuNorm - gpuNorm) < 1e-10, "Backpropagated norms differ");
        } else if (step == 2) {
            rash::nn::clipGradValue(cpu.parameters(), 0.25);
            rash::nn::clipGradValue(gpu.parameters(), 0.25);
        }
        cpuOptimizer.step();
        gpuOptimizer.step();
    }

    gpu.infer();
    cpu.infer();
    const auto deviceOutput = gpu(dx);
    require(!deviceOutput.impl->requiresGrad && deviceOutput.device_idx() == 0, "Inference recorded a graph or moved data");
    equal(cpu(inputs).detach(), deviceOutput.detach());
    auto snapshot = deviceOutput.detach();
    snapshot.rawData.front() += 7.0;
    require(snapshot.rawData.front() != deviceOutput.detach().rawData.front(), "detach exposed live storage");
    dx.to_cpu();
    equal(inputs.fetchGrad(), dx.fetchGrad());
    gpu.to_cpu();
    require(alias.device_idx() == -1 && gpu.fixed.device_idx() == -1, "Model did not move back to CPU");
    equal(cpu(inputs).detach(), gpu(inputs).detach());
}

void compareRectangularLinear() {
    rash::nn::Linear cpu(3, 2), gpu(3, 2);
    gpu.weight().updateData(cpu.weight().detach());
    gpu.bias().updateData(cpu.bias().detach());
    gpu.to_gpu();
    const Tensor batch({1, -4, 3, 2, 1, 4}, {2, 3}, true, "input");
    Tensor deviceBatch(batch.detach(), true, "input on GPU");
    deviceBatch.to_gpu(0);
    auto output = cpu(batch), deviceOutput = gpu(deviceBatch);
    equal(output.detach(), deviceOutput.detach());
    output.backward();
    deviceOutput.backward();
    equal(batch.fetchGrad(), deviceBatch.fetchGrad());
    equal(cpu.weight().fetchGrad(), gpu.weight().fetchGrad());
    equal(cpu.bias().fetchGrad(), gpu.bias().fetchGrad());
}

void compareGradientClipping() {
    constexpr int size = 1025;
    std::vector<double> raw(size);
    for (int i = 0; i < size; ++i) raw[i] = static_cast<double>(i % 13) - 6.0;
    Tensor cpu({size}, true), gpu({size}, true);
    Tensor cpuBias(1.0, true, "bias"), gpuBias(1.0, true, "bias");
    Tensor cleared(1.0, true, "cleared");
    gpu.to_gpu();
    gpuBias.to_gpu();
    cleared.to_gpu();

    cpu.updateGrad(TensorMeta(raw, {size}));
    gpu.updateGrad(TensorMeta(raw, {size}));
    cpuBias.updateGrad(TensorMeta(4.0));
    gpuBias.updateGrad(TensorMeta(4.0));
    cleared.updateGrad(TensorMeta(1000.0));
    cleared.zeroGrad();

    const auto expected = rash::nn::clipGradNorm({cpu, cpuBias}, 2.0);
    const auto observed = rash::nn::clipGradNorm({gpu, gpu, gpuBias, cleared}, 2.0);
    require(std::abs(expected - observed) < 1e-10, "CUDA global norm differs");
    equal(cpu.fetchGrad(), gpu.fetchGrad());
    equal(cpuBias.fetchGrad(), gpuBias.fetchGrad());
    require(!cleared.impl->hasActiveGradient(), "CUDA clipping materialized a cleared gradient");

    rash::nn::clipGradValue({cpu, cpuBias}, 0.02);
    rash::nn::clipGradValue({gpu, gpuBias}, 0.02);
    equal(cpu.fetchGrad(), gpu.fetchGrad());
    equal(cpuBias.fetchGrad(), gpuBias.fetchGrad());

    rash::nn::SGD cpuOptimizer({cpu, cpuBias}, 0.02), gpuOptimizer({gpu, gpuBias}, 0.02);
    cpuOptimizer.step();
    gpuOptimizer.step();
    equal(cpu.detach(), gpu.detach());
    equal(cpuBias.detach(), gpuBias.detach());

    rejects([&] { rash::nn::clipGradNorm({cpu, gpu}, 1.0); });
    rejects([&] { rash::nn::clipGradValue({cpu, gpu}, 1.0); });

    Tensor large(0.0, true, "large");
    large.to_gpu();
    large.updateGrad(TensorMeta(1e308));
    rash::nn::clipGradNorm({large}, 1e-308);
    require(std::abs(large.fetchGrad().rawData.front() / 1e-308 - 1.0) < 1e-12,
            "CUDA lost an extreme clip to a subnormal limit");

    gpuBias.updateGrad(TensorMeta(std::numeric_limits<double>::infinity()));
    try {
        rash::nn::clipGradNorm({gpu, gpuBias}, 0.0);
        throw std::runtime_error("CUDA accepted a nonfinite gradient norm");
    } catch (const std::domain_error&) {}
    equal(cpu.fetchGrad(), gpu.fetchGrad());
    rash::nn::clipGradValue({gpuBias}, 1.0);
    equal(TensorMeta(1.0), gpuBias.fetchGrad());
}

Tensor sample(std::vector<int> shape) {
    TensorMeta values(std::move(shape));
    for (std::size_t i = 0; i < values.rawData.size(); ++i) {
        values.rawData[i] = (static_cast<int>((13 * i) % 31) - 15) * 0.08;
    }
    return Tensor(std::move(values), true, "parity sample");
}

Tensor onGpu(const Tensor& source, bool track = true) {
    Tensor result(source.detach(), track, "CUDA parity sample");
    result.to_gpu();
    return result;
}

void matchModel(rash::Network& cpu, rash::Network& gpu) {
    const auto reference = cpu.namedState();
    const auto candidate = gpu.namedState();
    require(reference.size() == candidate.size(), "Layer state sizes differ");
    for (std::size_t i = 0; i < reference.size(); ++i) {
        require(reference[i].name == candidate[i].name, "Layer state names differ");
        const auto values = sample(reference[i].tensor.shape()).detach();
        auto destination = candidate[i].tensor;
        auto source = reference[i].tensor;
        if (!reference[i].buffer && reference[i].name.find("weight") == std::string::npos) {
            source.updateData(values);
        } else if (!reference[i].buffer) {
            auto weights = values;
            for (auto& v : weights.rawData) v += 0.2;
            source.updateData(weights);
        }
        destination.updateData(source.detach());
    }
    gpu.to_gpu();
}

void compareOutputs(Tensor output, Tensor deviceOutput) {
    require(deviceOutput.device_idx() == 0, "Layer output left the GPU");
    equal(output.detach(), deviceOutput.detach());
    if (!output.impl->requiresGrad || !output.impl->elements()) {
        require(output.impl->requiresGrad == deviceOutput.impl->requiresGrad, "Graph recording differs");
        if (output.impl->requiresGrad) {
            output.backward();
            deviceOutput.backward();
        }
        return;
    }
    const auto target = sample(output.shape());
    auto cpuLoss = rash::nn::criterion::meanSquaredError(output, target);
    auto gpuLoss = rash::nn::criterion::meanSquaredError(deviceOutput, onGpu(target, false));
    equal(cpuLoss.detach(), gpuLoss.detach());
    cpuLoss.backward();
    gpuLoss.backward();
}

void compareParameters(const rash::Network& cpu, const rash::Network& gpu) {
    const auto host = cpu.parameters(), device = gpu.parameters();
    for (std::size_t i = 0; i < host.size(); ++i) {
        require(device[i].device_idx() == 0, "Layer parameter left the GPU");
        equal(host[i].fetchGrad(), device[i].fetchGrad());
    }
}

void compareLayer(rash::Network& cpu, rash::Network& gpu, Tensor input) {
    matchModel(cpu, gpu);
    auto deviceInput = onGpu(input);
    compareOutputs(cpu(input), gpu(deviceInput));
    equal(input.fetchGrad(), deviceInput.fetchGrad());
    compareParameters(cpu, gpu);
    cpu.infer();
    gpu.infer();
    compareOutputs(cpu(input), gpu(deviceInput));
}

void compareSpatial() {
    using namespace rash::nn;
    Conv1d lineCpu(2, 3, 3, 2, 2), lineGpu(2, 3, 3, 2, 2);
    compareLayer(lineCpu, lineGpu, sample({2, 2, 9}));
    Conv2d convCpu(2, 3, {3, 2}, {1, 2}, {1, 2}), convGpu(2, 3, {3, 2}, {1, 2}, {1, 2});
    compareLayer(convCpu, convGpu, sample({2, 2, 5, 7}));
    rejects([&] { (void)convGpu(sample({2, 2, 5, 7})); });
    Conv2d emptyCpu(2, 3, 3), emptyGpu(2, 3, 3);
    compareLayer(emptyCpu, emptyGpu, sample({0, 2, 5, 7}));

    MaxPool2d maxCpu({3, 2}, {1, 1}, {1, 1}), maxGpu({3, 2}, {1, 1}, {1, 1});
    compareLayer(maxCpu, maxGpu, Tensor(std::vector<double>(48, 2.0), {2, 2, 3, 4}, true, "ties"));
    AvgPool2d avgCpu(3, 2, 1), avgGpu(3, 2, 1);
    compareLayer(avgCpu, avgGpu, sample({2, 2, 5, 7}));
    AdaptiveAvgPool2d adaptCpu({3, 7}), adaptGpu({3, 7});
    compareLayer(adaptCpu, adaptGpu, sample({2, 2, 5, 4}));
    Resize2d bilinearCpu({7, 3}), bilinearGpu({7, 3});
    compareLayer(bilinearCpu, bilinearGpu, sample({2, 2, 3, 5}));
    Resize2d nearestCpu({4, 6}, Resize2d::Mode::Nearest), nearestGpu({4, 6}, Resize2d::Mode::Nearest);
    compareLayer(nearestCpu, nearestGpu, sample({2, 2, 7, 3}));
    Resize2d identityCpu({4, 6}), identityGpu({4, 6});
    compareLayer(identityCpu, identityGpu, sample({2, 2, 4, 6}));
}

void compareNorms() {
    using namespace rash::nn;
    BatchNorm batchCpu(3, 1e-5, 0.25), batchGpu(3, 1e-5, 0.25);
    compareLayer(batchCpu, batchGpu, sample({2, 3, 2, 257}));
    equal(batchCpu.runningMean(), batchGpu.runningMean());
    equal(batchCpu.runningVariance(), batchGpu.runningVariance());
    BatchNorm oneCpu(2), oneGpu(2);
    compareLayer(oneCpu, oneGpu, sample({1, 2}));
    LayerNorm layerCpu({2, 257}), layerGpu({2, 257});
    compareLayer(layerCpu, layerGpu, sample({2, 3, 2, 257}));
    GroupNorm groupCpu(2, 4), groupGpu(2, 4);
    compareLayer(groupCpu, groupGpu, sample({3, 4, 2, 7}));
    GroupNorm noAffineCpu(2, 4, 1e-5, false), noAffineGpu(2, 4, 1e-5, false);
    compareLayer(noAffineCpu, noAffineGpu, sample({3, 4, 2, 7}));
    GroupNorm emptyCpu(2, 4), emptyGpu(2, 4);
    compareLayer(emptyCpu, emptyGpu, sample({2, 4, 0, 7}));
}

void compareAttention() {
    using namespace rash::nn;
    MultiheadAttention selfCpu(6, 2, true), selfGpu(6, 2, true);
    compareLayer(selfCpu, selfGpu, sample({2, 4, 6}));

    MultiheadAttention crossCpu(6, 3), crossGpu(6, 3);
    matchModel(crossCpu, crossGpu);
    const auto q = sample({2, 3, 6}), k = sample({2, 5, 6}), v = sample({2, 5, 6});
    const auto gq = onGpu(q), gk = onGpu(k), gv = onGpu(v);
    compareOutputs(crossCpu.forward({q, k, v}), crossGpu.forward({gq, gk, gv}));
    equal(q.fetchGrad(), gq.fetchGrad());
    equal(k.fetchGrad(), gk.fetchGrad());
    equal(v.fetchGrad(), gv.fetchGrad());
    compareParameters(crossCpu, crossGpu);
    rejects([&] { (void)crossGpu.forward({gq, k, gv}); });

    MultiheadAttention oneCpu(4, 1), oneGpu(4, 1);
    compareLayer(oneCpu, oneGpu, sample({1, 7, 4}));
}

void compareRecurrent() {
    using namespace rash::nn;
    Rnn rnnCpu(3, 4), rnnGpu(3, 4);
    compareLayer(rnnCpu, rnnGpu, sample({2, 5, 3}));
    Gru gruCpu(3, 4), gruGpu(3, 4);
    compareLayer(gruCpu, gruGpu, sample({2, 5, 3}));
    Lstm lstmCpu(3, 4), lstmGpu(3, 4);
    compareLayer(lstmCpu, lstmGpu, sample({2, 5, 3}));

    for (int which = 0; which < 3; ++which) {
        const auto x = sample({2, 5, 3}), h = sample({2, 4}), c = sample({2, 4});
        const auto gx = onGpu(x), gh = onGpu(h), gc = onGpu(c);
        Lstm cpu(3, 4), gpu(3, 4);
        matchModel(cpu, gpu);
        auto out = cpu.forwardWithState(x, h, c);
        auto outGpu = gpu.forwardWithState(gx, gh, gc);
        equal(out.sequence.detach(), outGpu.sequence.detach());
        equal(out.hidden.detach(), outGpu.hidden.detach());
        equal(out.cell.detach(), outGpu.cell.detach());
        if (which == 0) compareOutputs(out.sequence, outGpu.sequence);
        if (which == 1) compareOutputs(out.hidden, outGpu.hidden);
        if (which == 2) compareOutputs(out.cell, outGpu.cell);
        equal(x.fetchGrad(), gx.fetchGrad());
        equal(h.fetchGrad(), gh.fetchGrad());
        equal(c.fetchGrad(), gc.fetchGrad());
        compareParameters(cpu, gpu);
    }
    Gru stateCpu(3, 4), stateGpu(3, 4);
    matchModel(stateCpu, stateGpu);
    const auto x = sample({2, 1, 3}), h = sample({2, 4});
    const auto gx = onGpu(x), gh = onGpu(h);
    compareOutputs(stateCpu.forward({x, h}), stateGpu.forward({gx, gh}));
    equal(h.fetchGrad(), gh.fetchGrad());
    compareParameters(stateCpu, stateGpu);

    Rnn emptyCpu(3, 4), emptyGpu(3, 4);
    compareLayer(emptyCpu, emptyGpu, sample({0, 3, 3}));
}

void compareShapesAndEmbedding() {
    using namespace rash::nn;
    Flatten flatCpu(1), flatGpu(1);
    compareLayer(flatCpu, flatGpu, sample({2, 3, 4}));
    Unflatten unflatCpu(1, {3, 4}), unflatGpu(1, {3, 4});
    compareLayer(unflatCpu, unflatGpu, sample({2, 12}));
    Reshape shapeCpu({-1, 3}), shapeGpu({-1, 3});
    compareLayer(shapeCpu, shapeGpu, sample({2, 3, 4}));
    auto values = sample({2, 3}), deviceValues = onGpu(values);
    for (int pass = 0; pass < 3; ++pass) {
        if (pass == 2) {
            values.zeroGrad();
            deviceValues.zeroGrad();
        }
        values.reshape({3, 2}).backward();
        deviceValues.reshape({3, 2}).backward();
        equal(values.fetchGrad(), deviceValues.fetchGrad());
    }

    Embedding embedCpu(6, 3, 0), embedGpu(6, 3, 0);
    const Tensor tokens({1, 0, 4, 1, 2, 1}, {2, 3}, false, "tokens");
    compareLayer(embedCpu, embedGpu, tokens);
    const Tensor bad({1, 0.2}, {2}, false, "invalid tokens");
    rejects([&] { (void)embedGpu(onGpu(bad)); });
}

void compareActivationsAndDropout() {
    using namespace rash::nn;
    Sigmoid sigmoid;
    Tanh tanh;
    LeakyReLU relu(0.15);
    Softmax softmax(1);
    std::vector<Activation*> activations{&sigmoid, &tanh, &relu, &softmax};
    for (auto* activation : activations) {
        const auto x = sample({2, 513, 3}), gx = onGpu(x);
        compareOutputs((*activation)(x), (*activation)(gx));
        equal(x.fetchGrad(), gx.fetchGrad());
    }
    Dropout drop(0.5, 123), seeded(0.5, 123);
    const Tensor values(std::vector<double>(128, 1.0), {4, 32}, true, "ones");
    auto x = onGpu(values);
    auto output = drop(x);
    const auto saved = output.detach();
    equal(saved, seeded(x).detach());
    const auto next = drop(x).detach();
    require(saved.rawData != next.rawData, "CUDA dropout reused a seed");
    require(std::count(saved.rawData.begin(), saved.rawData.end(), 0.0) > 0 &&
            std::count(saved.rawData.begin(), saved.rawData.end(), 2.0) > 0, "CUDA dropout mask is trivial");
    output.backward();
    equal(saved, x.fetchGrad());
    drop.infer();
    compareOutputs(Tensor(values.detach(), false, "eval"), drop(x));
    Dropout allCpu(1.0), allGpu(1.0);
    compareLayer(allCpu, allGpu, values);
}

class SpatialClassifier final : public rash::Network {
    rash::nn::Conv2d& conv = addModule<rash::nn::Conv2d>("conv", 2, 4, 3, 1, 1);
    rash::nn::BatchNorm& norm = addModule<rash::nn::BatchNorm>("norm", 4);
    rash::nn::AdaptiveAvgPool2d& pool = addModule<rash::nn::AdaptiveAvgPool2d>("pool", 2);
    rash::nn::Flatten& flat = addModule<rash::nn::Flatten>("flatten");
    rash::nn::Linear& linear = addModule<rash::nn::Linear>("classifier", 16, 3);
    rash::nn::ReLU relu;
    Tensor forwardImpl(const Tensor& x, bool) override {
        return linear(flat(pool(relu(norm(conv(x))))));
    }
};

void compareMultilayerUpdate() {
    SpatialClassifier cpu, gpu;
    // Build SGD first to verify that parameter handles survive moving the model.
    rash::nn::SGD cpuOptimizer(cpu.parameters(), 0.02), gpuOptimizer(gpu.parameters(), 0.02);
    matchModel(cpu, gpu);
    auto input = sample({2, 2, 5, 7}), deviceInput = onGpu(input);
    const auto target = sample({2, 3}), deviceTarget = onGpu(target, false);
    for (int step = 0; step < 3; ++step) {
        cpuOptimizer.zeroGrad();
        gpuOptimizer.zeroGrad();
        input.zeroGrad();
        deviceInput.zeroGrad();
        auto loss = rash::nn::criterion::meanSquaredError(cpu(input), target);
        auto deviceLoss = rash::nn::criterion::meanSquaredError(gpu(deviceInput), deviceTarget);
        require(deviceLoss.device_idx() == 0, "Training loss left the GPU");
        loss.backward();
        deviceLoss.backward();
        cpuOptimizer.step();
        gpuOptimizer.step();
    }
    equal(input.fetchGrad(), deviceInput.fetchGrad());
    compareParameters(cpu, gpu);
    cpu.infer();
    gpu.infer();
    compareOutputs(cpu(input), gpu(deviceInput));
}

void compareCrossEntropy() {
    using namespace rash::nn::criterion;
    auto values = sample({2, 3, 517}).detach();
    for (std::size_t i = 0; i < values.rawData.size(); ++i) {
        values.rawData[i] += i / 517 % 2 == 0 ? 1200.0 : -1200.0;
    }
    Tensor cpu(values, true, "wide logits"), gpu = onGpu(cpu);
    const std::vector<int> indices{0, 1, 12, 516, 2, 2};
    CrossEntropyLabels labels(indices, 517);
    Tensor hostLabels({0, 1, 12, 516, 2, 2}, {2, 3}, true, "class indices");
    auto gpuLabels = onGpu(hostLabels);
    rejects([&] { (void)crossEntropy(gpu, labels); });
    labels.to_gpu();
    rejects([&] { (void)crossEntropy(gpu, hostLabels); });
    rejects([&] { (void)crossEntropy(gpu, CrossEntropyLabels(indices, 518).to_gpu()); });
    rejects([&] { (void)crossEntropy(gpu, {1, 2}); });
    const auto outOfRange = [&](auto run) {
        try {
            run();
        } catch (const std::out_of_range&) {
            return;
        }
        throw std::runtime_error("Expected cross-entropy to reject an invalid class index");
    };
    outOfRange([&] { (void)crossEntropy(gpu, {0, 1, 12, 517, 2, 2}); });
    const Tensor invalid({0, 1, 12, 2, std::numeric_limits<double>::quiet_NaN(), 2},
                         {6}, false, "invalid class indices");
    outOfRange([&] { (void)crossEntropy(gpu, onGpu(invalid, false)); });
    outOfRange([&] { (void)CrossEntropyLabels({0, -1}, 517); });

    for (int step = 0; step < 3; ++step) {
        auto expected = crossEntropy(cpu, indices);
        auto actual = step == 0 ? crossEntropy(gpu, labels)
                    : step == 1 ? crossEntropy(gpu, gpuLabels) : crossEntropy(gpu, indices);
        require(actual.device_idx() == 0, "Cross-entropy result left the GPU");
        equal(expected.detach(), actual.detach());
        expected.backward();
        actual.backward();
        equal(cpu.fetchGrad(), gpu.fetchGrad());
        require(!gpuLabels.impl->hasGradient(), "Cross-entropy tracked class indices");
        require(actual.impl->prev.empty(), "Cross-entropy retained its graph");
    }

    Tensor single({1230, -920}, {2, 1}, true, "one-class logits");
    auto deviceSingle = onGpu(single);
    auto loss = crossEntropy(deviceSingle, {0, 0});
    equal(TensorMeta(0.0), loss.detach());
    loss.backward();
    equal(TensorMeta({2, 1}), deviceSingle.fetchGrad());

    const auto frozen = onGpu(cpu, false);
    auto inference = crossEntropy(frozen, labels);
    require(inference.impl->prev.empty() && !inference.impl->requiresGrad, "Frozen logits recorded a graph");
    labels.to_cpu();
    equal(crossEntropy(cpu, indices).detach(), crossEntropy(cpu, labels).detach());
}

template <class MakeOptimizer>
void compareOptimizerHistory(MakeOptimizer make, int devices) {
    auto cpu = sample({2049}), moving = Tensor(cpu.detach(), true, "moving parameter");
    Tensor cpuLate(3.0, true, "late gradient"), gpuLate(3.0, true, "late gradient");
    auto reference = make(std::vector<Tensor>{cpu, cpuLate, cpu});
    auto candidate = make(std::vector<Tensor>{moving, gpuLate, moving});
    const auto freshGradient = sample({2049}).detach();
    const auto step = [&](bool updateMain, bool updateLate) {
        reference.zeroGrad();
        candidate.zeroGrad();
        if (updateMain) {
            cpu.updateGrad(freshGradient);
            moving.updateGrad(freshGradient);
        }
        if (updateLate) {
            cpuLate.updateGrad(TensorMeta(1.25));
            gpuLate.updateGrad(TensorMeta(1.25));
        }
        reference.step();
        candidate.step();
        equal(cpu.detach(), moving.detach());
        equal(cpuLate.detach(), gpuLate.detach());
        equal(cpu.fetchGrad(), moving.fetchGrad());
    };

    step(false, false);
    step(true, false);  // Start the history on CPU.
    moving.to_gpu();
    gpuLate.to_gpu();
    step(false, true);  // Migrate existing history and initialize the late gradient on GPU.
    step(true, false);
    reference = decltype(reference)(reference);
    candidate = decltype(candidate)(candidate);  // Copy active state on the current device.
    step(false, false);
    if (devices > 1) {
        moving.to_gpu(1);
        gpuLate.to_gpu(1);
        step(true, true);
    }
    moving.to_cpu();
    gpuLate.to_cpu();
    step(false, false);
    moving.to_gpu();
    gpuLate.to_gpu();
    step(true, false);
}

template <class MakeOptimizer>
void compareClassTraining(MakeOptimizer make) {
    using namespace rash::nn::criterion;
    SpatialClassifier cpu, gpu;
    matchModel(cpu, gpu);
    auto hostOptimizer = make(cpu.parameters());
    auto deviceOptimizer = make(gpu.parameters());  // Construct after moving weights.
    const auto batch = sample({2, 2, 5, 7}), input = onGpu(batch, false);
    const std::vector<int> indices{0, 2};
    CrossEntropyLabels labels(indices, 3);
    labels.to_gpu();

    Tensor hostLoss(0.0, false, "last loss"), deviceLoss(0.0, false, "last loss");
    for (int i = 0; i < 12; ++i) {
        hostOptimizer.zeroGrad();
        deviceOptimizer.zeroGrad();
        hostLoss = crossEntropy(cpu(batch), indices);
        deviceLoss = crossEntropy(gpu(input), labels);
        hostLoss.backward();
        deviceLoss.backward();
        hostOptimizer.step();
        deviceOptimizer.step();
    }
    require(deviceLoss.device_idx() == 0, "Classification loss left GPU");
    equal(hostLoss.detach(), deviceLoss.detach());
    compareParameters(cpu, gpu);
    const auto host = cpu.parameters(), device = gpu.parameters();
    for (std::size_t i = 0; i < host.size(); ++i) equal(host[i].detach(), device[i].detach());
}

void compareClassificationAndOptimizers(int devices) {
    const auto adam = [](const std::vector<Tensor>& parameters) { return rash::nn::Adam(parameters, 0.03, 0.77, 0.91); };
    const auto momentum = [](const std::vector<Tensor>& parameters) { return rash::nn::SGD(parameters, 0.03, 0.85); };
    compareCrossEntropy();
    compareOptimizerHistory(adam, devices);
    compareOptimizerHistory(momentum, devices);
    // BatchNorm cancels the convolution bias. A wider epsilon keeps roundoff in
    // its near-zero gradient from dominating this end-to-end parity comparison.
    compareClassTraining([](const std::vector<Tensor>& parameters) {
        return rash::nn::Adam(parameters, 0.03, 0.77, 0.91, 1e-5);
    });
    compareClassTraining(momentum);
}

void compareGpuIndices() {
    SharedLinear model;
    Tensor input({1, -4, 3, 2, 1, 4}, {2, 3}, false, "input");
    model.infer();
    const auto expected = model(input).detach();
    model.to_gpu();
    input.to_gpu();
    model.to_gpu(1);
    input.to_gpu(1);
    require(input.device_idx() == 1 && model.fixed.device_idx() == 1, "Explicit GPU index was ignored");
    equal(expected, model(input).detach());
    model.to_cpu();
    input.to_cpu();
    equal(expected, model(input).detach());
}

}  // namespace

int main() {
    int devices = 0;
    const auto status = cudaGetDeviceCount(&devices);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
        (status == cudaSuccess && devices == 0)) return 77;
    if (status != cudaSuccess) {
        std::cerr << cudaGetErrorString(status) << '\n';
        return 1;
    }
    try {
        compareTraining();
        compareRectangularLinear();
        compareGradientClipping();
        compareSpatial();
        compareNorms();
        compareAttention();
        compareRecurrent();
        compareShapesAndEmbedding();
        compareActivationsAndDropout();
        compareMultilayerUpdate();
        compareClassificationAndOptimizers(devices);
        if (devices > 1) compareGpuIndices();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
