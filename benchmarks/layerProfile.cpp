#include "rash/nn/attention/multihead.hpp"
#include "rash/nn/normalization/batchnorm.hpp"
#include "rash/nn/normalization/fold_batchnorm.hpp"
#include "rash/nn/convolution/conv2d.hpp"
#include "rash/nn/convolution/conv1d.hpp"
#include "rash/nn/recurrent/rnn.hpp"
#include "rash/nn/recurrent/lstm.hpp"
#include "rash/nn/recurrent/gru.hpp"
#include "rash/nn/embedding/embedding.hpp"
#include "rash/nn/normalization/groupnorm.hpp"
#include "rash/nn/normalization/layernorm.hpp"
#include "rash/nn/pooling/adaptive_avg_pool2d.hpp"
#include "rash/nn/pooling/pool2d.hpp"
#include "rash/nn/regularization/dropout.hpp"
#include "rash/nn/shape/reshape.hpp"
#include "rash/nn/spatial/resize2d.hpp"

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

template <typename Layer>
class WithBatchNorm final : public rash::Network {
   public:
    template <typename... Args>
    WithBatchNorm(int channels, Args... args)
        : layer(addModule<Layer>("layer", args...)), norm(addModule<rash::nn::BatchNorm>("norm", channels)) {}

    Layer& layer;
    rash::nn::BatchNorm& norm;

   private:
    rash::Tensor forwardImpl(const rash::Tensor& input, bool train) override {
        return norm(layer(input, train), train);
    }
};

void run(rash::Network& layer, std::vector<int> shape, bool train, int steps, int vocabulary = 0) {
    rash::TensorMeta values(std::move(shape));
    for (std::size_t i = 0; i < values.rawData.size(); ++i) {
        values.rawData[i] = vocabulary ? static_cast<double>(i % vocabulary)
                                       : (static_cast<double>(i % 127) - 63.0) / 64.0;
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
            const auto& data = output.impl->hostData().rawData;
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
    if (name == "fold-linear" || name == "batchnorm-after-linear") {
        if (train) return 1;
        WithBatchNorm<rash::nn::Linear> model(96, 128, 96);
        if (name == "fold-linear") {
            auto folded = rash::nn::foldBatchNorm(model.layer, model.norm);
            run(*folded, {64, 128}, false, 1200);
        } else {
            run(model, {64, 128}, false, 1200);
        }
    } else if (name == "fold-conv" || name == "batchnorm-after-conv") {
        if (train) return 1;
        WithBatchNorm<rash::nn::Conv2d> model(16, 8, 16, 3, 1, 1);
        if (name == "fold-conv") {
            auto folded = rash::nn::foldBatchNorm(model.layer, model.norm);
            run(*folded, {4, 8, 24, 24}, false, 240);
        } else {
            run(model, {4, 8, 24, 24}, false, 240);
        }
    } else if (name == "linear-small") {
        rash::nn::Linear layer(48, 32);
        run(layer, {1, 48}, train, 30000);
    } else if (name == "linear-batch") {
        rash::nn::Linear layer(128, 96);
        run(layer, {8, 8, 128}, train, 1200);
    } else if (name == "gradient-reset") {
        rash::nn::Linear layer(384, 512);
        run(layer, {4, 384}, train, 1200);
    } else if (name == "conv-tile") {
        rash::nn::Conv2d layer(16, 32, 3, 1, 1);
        run(layer, {2, 16, 24, 24}, train, 90);
    } else if (name == "attention-causal-long") {
        rash::nn::MultiheadAttention layer(64, 4, true);
        run(layer, {2, 96, 64}, train, 150);
    } else if (name == "conv2d") {
        rash::nn::Conv2d layer(3, 8, 3, 1, 1);
        run(layer, {2, 3, 24, 24}, train, 375);
    } else if (name == "conv1d") {
        rash::nn::Conv1d layer(8, 16, 5, 2, 2);
        run(layer, {8, 8, 128}, train, 240);
    } else if (name == "rnn") {
        rash::nn::Rnn layer(24, 32);
        run(layer, {8, 32, 24}, train, 120);
    } else if (name == "lstm-single") {
        rash::nn::Lstm layer(24, 32);
        run(layer, {1, 32, 24}, train, 500);
    } else if (name == "lstm") {
        rash::nn::Lstm layer(24, 32);
        run(layer, {8, 32, 24}, train, 120);
    } else if (name == "gru") {
        rash::nn::Gru layer(24, 32);
        run(layer, {8, 32, 24}, train, 120);
    } else if (name == "batchnorm") {
        rash::nn::BatchNorm layer(16);
        run(layer, {8, 16, 16, 16}, train, 400);
    } else if (name == "maxpool2d") {
        rash::nn::MaxPool2d layer(3, 2, 1);
        run(layer, {8, 16, 32, 32}, train, 400);
    } else if (name == "avgpool2d") {
        rash::nn::AvgPool2d layer(3, 2, 1);
        run(layer, {8, 16, 32, 32}, train, 400);
    } else if (name == "adaptive-avgpool2d") {
        rash::nn::AdaptiveAvgPool2d layer({11, 13});
        run(layer, {8, 16, 31, 29}, train, 240);
    } else if (name == "layernorm") {
        rash::nn::LayerNorm layer(128);
        run(layer, {8, 64, 128}, train, 240);
    } else if (name == "groupnorm") {
        rash::nn::GroupNorm layer(8, 32);
        run(layer, {4, 32, 24, 24}, train, 240);
    } else if (name == "embedding") {
        rash::nn::Embedding layer(512, 16, 0);
        run(layer, {32, 128}, train, 500, 512);
    } else if (name == "resize-nearest" || name == "resize-bilinear" || name == "resize-identity") {
        using Mode = rash::nn::Resize2d::Mode;
        const bool identity = name == "resize-identity";
        rash::nn::Resize2d layer({identity ? 24 : 37, identity ? 32 : 45},
                               name == "resize-nearest" ? Mode::Nearest : Mode::Bilinear);
        run(layer, {4, 8, 24, 32}, train, 300);
    } else if (name == "reshape") {
        rash::nn::Reshape layer({-1, 24 * 32});
        run(layer, {4, 8, 24, 32}, train, 300);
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
