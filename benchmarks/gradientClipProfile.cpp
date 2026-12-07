#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string_view>
#include <vector>
#include <utility>

#ifdef __APPLE__
#include <sys/resource.h>
#endif


#include "rash/nn/optimizers/gradient_clipping.hpp"

void clipCopies(const std::vector<rash::Tensor>& parameters, bool norm) {
    std::vector<rash::TensorMeta> gradients;
    rash::detail::GradientNorm total{0.0, 0.0};
    gradients.reserve(parameters.size());
    for (const auto& parameter : parameters) {
        gradients.push_back(parameter.fetchGrad());
        if (norm) for (double value : gradients.back().rawData) total.add(value);
    }
    const double factor = norm ? (2.0 / std::sqrt(total.squares)) / total.scale : 1.0;
    for (std::size_t i = 0; i < parameters.size(); ++i) {
        auto& values = gradients[i].rawData;
        if (norm) {
            for (double& value : values) value *= factor;
        } else {
            for (double& value : values) value = value < -2.0 ? -2.0 : value > 2.0 ? 2.0 : value;
        }
        auto parameter = parameters[i];
        parameter.updateGrad(std::move(gradients[i]));
    }
}

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Usage: gradientClipProfile norm|value snapshot|in-place\n";
        return 1;
    }
    const std::string_view mode(argv[1]), implementation(argv[2]);
    if ((mode != "norm" && mode != "value") ||
        (implementation != "snapshot" && implementation != "in-place")) return 1;
    const bool norm = mode == "norm";
    const bool copies = implementation == "snapshot";
    constexpr int elements = 131072;
    std::vector<double> raw(elements);
    for (int i = 0; i < elements; ++i) raw[i] = i % 13 - 6.0;
    const rash::TensorMeta gradient(std::move(raw), {elements});
    std::vector<rash::Tensor> parameters;
    for (int parameter = 0; parameter < 4; ++parameter) {
        parameters.emplace_back(std::vector<int>{elements}, true);
    }

    using Clock = std::chrono::steady_clock;
    double ms = 0;
    for (int trial = -3; trial < 50; ++trial) {
        for (auto& parameter : parameters) parameter.updateGrad(gradient);
        const auto begin = Clock::now();
        if (copies) clipCopies(parameters, norm);
        else if (norm) rash::nn::clipGradNorm(parameters, 2.0);
        else rash::nn::clipGradValue(parameters, 2.0);
        if (trial >= 0) ms += std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
    }
    long peakRss = 0;
#ifdef __APPLE__
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) == 0) peakRss = usage.ru_maxrss;
#endif
    double checksum = 0.0;
    for (const auto& parameter : parameters) {
        const auto values = parameter.fetchGrad();
        for (double value : values.rawData) checksum += value * value;
    }
    std::cout << std::setprecision(15) << ms << ' ' << peakRss << ' ' << checksum << '\n';
}
