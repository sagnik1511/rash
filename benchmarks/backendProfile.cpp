#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <optional>
#include <string>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "rash/nn.hpp"

namespace {

class Mlp : public rash::Network {
public:
    Mlp(int width, std::mt19937& engine)
        : first_(addModule<rash::nn::Linear>("first", width, width, engine)),
          last_(addModule<rash::nn::Linear>("last", width, width, engine)) {}

private:
    rash::nn::Linear& first_;
    rash::nn::Linear& last_;
    rash::nn::ReLU relu_;

    rash::Tensor forwardImpl(const rash::Tensor& input, bool) override {
        return last_(relu_(first_(input)));
    }
};

using Clock = std::chrono::steady_clock;

double milliseconds(Clock::time_point begin) {
    return std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
}

void synchronize(int device) {
#ifdef RASH_ENABLE_CUDA
    if (device >= 0) rash::detail::cuda::synchronize(device);
#else
    (void)device;
#endif
}

int positive(const char* argument) {
    std::size_t end;
    const std::string value(argument);
    const int n = std::stoi(value, &end);
    if (end != value.size() || n <= 0) throw std::invalid_argument("Expected a positive integer");
    return n;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 7 || argc > 8) {
            throw std::invalid_argument("Usage: rashBackendBench cpu|cuda train|infer batch width steps resident|transfer [gpu_index]");
        }
        const std::string_view backend(argv[1]), mode(argv[2]), placement(argv[6]);
        if ((backend != "cpu" && backend != "cuda") || (mode != "train" && mode != "infer") ||
            (placement != "resident" && placement != "transfer") || (argc == 8 && backend != "cuda")) {
            throw std::invalid_argument("Invalid backend, mode, placement or GPU index");
        }
        int device = backend == "cuda" ? 0 : -1;
        if (argc == 8) {
            std::size_t end;
            device = std::stoi(argv[7], &end);
            if (argv[7][end] != '\0' || device < 0) throw std::invalid_argument("GPU index must be nonnegative");
        }

        const int batch = positive(argv[3]), width = positive(argv[4]), steps = positive(argv[5]);
        const bool training = mode == "train";
        const bool transfer = placement == "transfer";
        std::mt19937 engine(894);
        Mlp model(width, engine);
        rash::Tensor inputs({batch, width});
        inputs.init("uniform", engine);
        rash::Tensor targets({batch, width});
        if (training) targets.init("uniform", engine);
        const auto setupStart = Clock::now();
        if (device >= 0) {
            model.to_gpu(device);
            if (!transfer) {
                inputs.to_gpu(device);
                if (training) targets.to_gpu(device);
            }
        }
        rash::nn::SGD optimizer(model.parameters(), 0.02);
        if (!training) model.infer();
        synchronize(device);
        const double setupMs = milliseconds(setupStart);

        const auto run = [&](const rash::Tensor& x, const rash::Tensor& y) {
            if (training) {
                optimizer.zeroGrad();
                auto loss = rash::nn::criterion::meanSquaredError(model(x), y);
                loss.backward();
                optimizer.step();
                return loss;
            }
            return model(x);
        };

        std::optional<rash::Tensor> last;
        rash::TensorMeta hostLast;
        const auto runStep = [&] {
            if (!transfer) {
                last = run(inputs, targets);
                return;
            }
            rash::Tensor x(inputs.detach(), false, "batch");
            rash::Tensor y = targets;
            if (device >= 0) x.to_gpu(device);
            if (training) {
                y = rash::Tensor(targets.detach(), false, "targets");
                if (device >= 0) y.to_gpu(device);
            }
            hostLast = run(x, y).detach();
        };

        for (int i = 0; i < 5; ++i) runStep();
        synchronize(device);
        const auto start = Clock::now();
        for (int i = 0; i < steps; ++i) runStep();
        synchronize(device);
        const double elapsed = milliseconds(start);
        if (last) hostLast = last->detach();
        double checksum = 0.0;
        for (double value : hostLast.rawData) checksum += value;
        if (!std::isfinite(checksum)) throw std::runtime_error("Benchmark output is nonfinite");

        std::cout << std::setprecision(12) << "backend=" << backend << " mode=" << mode
                  << " placement=" << placement << " batch=" << batch << " width=" << width << " steps=" << steps
                  << " setup_ms=" << setupMs << " total_ms=" << elapsed << " ms_per_step=" << elapsed / steps
                  << " samples_per_second=" << 1000.0 * batch * steps / elapsed << " checksum=" << checksum << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
