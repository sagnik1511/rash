#include <chrono>
#include <cstdlib>
#include <iostream>
#include <string_view>
#include <vector>

#include "rash/nn.hpp"

int main(int argc, char** argv) {
    const std::string_view mode = argc > 1 ? argv[1] : "mse";
    constexpr int rows = 128;
    constexpr int classes = 32;
    constexpr int elements = rows * classes;
    const int iterations = argc > 2 ? std::atoi(argv[2]) : 5000;
    const std::string_view phase = argc > 3 ? argv[3] : "step";
    if (iterations < 1 || (mode != "mse" && mode != "cross") ||
        (phase != "step" && phase != "backward" && phase != "chained")) return 2;
    rash::TensorMeta input({rows, classes});
    rash::TensorMeta expected({rows, classes});
    for (int i = 0; i < elements; ++i) {
        input.rawData[i] = (i % 17 - 8) * 0.25;
        expected.rawData[i] = (i % 5 - 2) * 0.125;
    }
    rash::Tensor prediction(input, true, "prediction");
    const rash::Tensor target(expected, false, "target");
#ifdef CRITERION_BASELINE
    const rash::Tensor inverseCount(1.0 / elements, false, "inverse count");
#endif
    std::vector<int> labels(rows);
    for (int i = 0; i < rows; ++i) labels[i] = i % classes;
    const rash::Tensor scale(0.5, false, "loss weight");
    using Clock = std::chrono::steady_clock;
    Clock::duration backwardTime{};
    double lossTotal = 0;
    const auto recordLoss = [&] {
        if (mode == "cross") {
#ifdef CRITERION_BASELINE
            return rash::nn::crossEntropy(prediction, labels);
#else
            return rash::nn::criterion::crossEntropy(prediction, labels);
#endif
        }
#ifdef CRITERION_BASELINE
        return (prediction - target).pow(2) * inverseCount;
#else
        return rash::nn::criterion::meanSquaredError(prediction, target);
#endif
    };
    const auto run = [&] {
        prediction.zeroGrad();
        auto loss = recordLoss();
        if (phase == "chained") loss = loss * scale;
#ifdef CRITERION_BASELINE
        lossTotal += static_cast<double>(loss.fetchData().sum());
#else
        lossTotal += static_cast<double>(loss.fetchData());
#endif
        if (phase == "step") {
            loss.backward();
        } else {
            const auto start = Clock::now();
            loss.backward();
            backwardTime += Clock::now() - start;
        }
    };
    for (int i = 0; i < 20; ++i) run();
    lossTotal = 0;
    backwardTime = {};
    const auto start = Clock::now();
    for (int i = 0; i < iterations; ++i) run();
    const auto elapsed = phase == "step" ? Clock::now() - start : backwardTime;
    std::cout.precision(17);
    std::cout << std::chrono::duration<double, std::milli>(elapsed).count() << ' '
              << lossTotal << ' ' << prediction.fetchGrad().rawData[0] << '\n';
}
