#include "rash/nn/attention/multihead.hpp"
#include "rash/nn/normalization/batchnorm.hpp"
#include "rash/nn/convolution/conv2d.hpp"
#include "rash/nn/regularization/dropout.hpp"

#include <chrono>
#include <cstddef>
#include <iostream>
#include <random>
#include <string_view>
#include <utility>
#include <vector>

#ifdef __APPLE__
#include <sys/resource.h>
#endif

namespace {

void run(rash::Network& layer, std::vector<int> shape, bool train, int steps) {
    rash::TensorMeta values(std::move(shape));
    for (std::size_t i = 0; i < values.rawData.size(); ++i) {
        values.rawData[i] = (static_cast<double>(i % 127) - 63.0) / 64.0;
    }
    rash::Tensor input(std::move(values), true, "input");
    auto params = layer.parameters();
    const auto loop = [&](int count) {
        double checksum = 0;
        for (int i = 0; i < count; ++i) {
            auto output = layer(input, train);
            if (train) {
                input.zeroGrad();
                for (auto& parameter : params) parameter.zeroGrad();
                output.backward();
            }
            const auto& data = output.impl->data_.rawData;
            checksum += data[static_cast<std::size_t>(i) % data.size()];
        }
        return checksum;
    };
    loop(10);
    const auto start = std::chrono::steady_clock::now();
    const double checksum = loop(steps);
    const auto elapsed = std::chrono::steady_clock::now() - start;
    std::cout.precision(15);
    std::cout << "ms=" << std::chrono::duration<double, std::milli>(elapsed).count()
              << " checksum=" << checksum;
#ifdef __APPLE__
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) == 0) std::cout << " peak_rss_bytes=" << usage.ru_maxrss;
#endif
    std::cout << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Usage: layerProfile LAYER train|eval\n";
        return 1;
    }
    const std::string_view name = argv[1], mode = argv[2];
    if (mode != "train" && mode != "eval") return 1;
    const bool train = mode == "train";
    rash::detail::defaultRandomEngine().seed(534);
    if (name == "conv2d") {
        rash::nn::Conv2d layer(3, 8, 3, 1, 1);
        run(layer, {2, 3, 24, 24}, train, 375);
    } else if (name == "batchnorm") {
        rash::nn::BatchNorm layer(16);
        run(layer, {8, 16, 16, 16}, train, 400);
    } else if (name == "dropout") {
        rash::nn::Dropout layer(0.25, 534);
        run(layer, {8, 16, 16, 16}, train, 400);
    } else if (name == "attention" || name == "attention-one") {
        rash::nn::MultiheadAttention layer(32, name == "attention-one" ? 1 : 4, true);
        run(layer, {2, 32, 32}, train, 600);
    } else {
        return 1;
    }
}
