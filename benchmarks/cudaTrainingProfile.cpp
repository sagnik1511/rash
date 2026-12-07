#include <chrono>
#include <cstddef>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "rash/nn.hpp"

#if defined(__APPLE__) || defined(__linux__)
#include <sys/resource.h>
#endif

namespace {

template <class Optimizer>
void run([[maybe_unused]] bool gpu, Optimizer& optimizer, rash::nn::Linear& model, const rash::Tensor& batch,
         const std::vector<int>& indices, int steps) {
    using namespace rash::nn::criterion;
#ifdef RASH_ENABLE_CUDA
    std::optional<CrossEntropyLabels> resident;
    if (gpu) resident.emplace(indices, model.bias().size(0)).to_gpu(model.weight().device_idx());
#endif
    rash::Tensor loss(0.0, false, "loss");
    const auto step = [&] {
        optimizer.zeroGrad();
        const auto logits = model(batch);
#ifdef RASH_ENABLE_CUDA
        loss = resident ? crossEntropy(logits, *resident) : crossEntropy(logits, indices);
#else
        loss = crossEntropy(logits, indices);
#endif
        loss.backward();
        optimizer.step();
    };
    const auto finish = [&] {
#ifdef RASH_ENABLE_CUDA
        if (gpu) rash::detail::cuda::synchronize(model.weight().device_idx());
#endif
    };

    for (int i = 0; i < 10; ++i) step();
    finish();
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < steps; ++i) step();
    finish();
    const auto duration = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();

    std::cout.precision(15);
    std::cout << "ms=" << duration << " steps=" << steps << " loss=" << loss.detach().rawData[0];
#if defined(__APPLE__) || defined(__linux__)
    rusage memory{};
    if (getrusage(RUSAGE_SELF, &memory) == 0) {
#if defined(__linux__)
        constexpr long units = 1024;
#else
        constexpr long units = 1;
#endif
        std::cout << " peak_rss_bytes=" << memory.ru_maxrss * units;
    }
#endif
    std::cout << '\n';
}

}  // namespace

int main(int argc, char** argv) try {
    if (argc != 4 && argc != 7) {
        throw std::invalid_argument("Usage: rashTrainingBench cpu|cuda adam|momentum STEPS [BATCH WIDTH CLASSES]");
    }
    const std::string_view backend = argv[1], algorithm = argv[2];
    if ((backend != "cpu" && backend != "cuda") || (algorithm != "adam" && algorithm != "momentum")) {
        throw std::invalid_argument("Expected cpu|cuda and adam|momentum");
    }
    const bool gpu = backend == "cuda";
    const int steps = std::stoi(argv[3]);
    const int rows = argc == 7 ? std::stoi(argv[4]) : 128;
    const int width = argc == 7 ? std::stoi(argv[5]) : 32;
    const int classes = argc == 7 ? std::stoi(argv[6]) : 128;
    if (steps < 1 || rows < 1 || width < 1 || classes < 1) throw std::invalid_argument("Dimensions must be positive");

    rash::TensorMeta input({rows, width}), weights({width, classes});
    for (std::size_t i = 0; i < input.rawData.size(); ++i) input.rawData[i] = (static_cast<int>(i % 79) - 39) * 0.01;
    for (std::size_t i = 0; i < weights.rawData.size(); ++i) weights.rawData[i] = (static_cast<int>(i % 41) - 20) * 0.005;
    rash::Tensor batch(std::move(input), false, "input");
    rash::nn::Linear model(width, classes);
    model.weight().updateData(std::move(weights));
    std::vector<int> labels(rows);
    for (int i = 0; i < rows; ++i) labels[i] = i % classes;
    if (gpu) {
        model.to_gpu();
        batch.to_gpu();
    }
    if (algorithm == "adam") {
        rash::nn::Adam optimizer(model.parameters(), 0.01);
        run(gpu, optimizer, model, batch, labels, steps);
    } else {
        rash::nn::SGD optimizer(model.parameters(), 0.01, 0.9);
        run(gpu, optimizer, model, batch, labels, steps);
    }
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
