#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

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
        if (devices > 1) compareGpuIndices();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
