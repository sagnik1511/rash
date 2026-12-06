// make tests/aSimpleANNNetwork.cpp

#include <charconv>
#include <cmath>
#include <string_view>
#include <system_error>

#include "../rash/rash.hpp"

using namespace rash;

/**
 * @brief Prepares a dataset for training.
 * Data is generated based on a simple non-linear equation Y = F(x) = sin(x).
 * @param numSamples The number of samples to generate.
 * @return A tuple containing the input and output tensors.
 */
std::tuple<TensorMeta, TensorMeta> prepareDataset(int numSamples) {
    std::vector<double> xRaw, yRaw;
    xRaw.reserve(numSamples);
    yRaw.reserve(numSamples);
    const double stepSize = 2.0 * std::acos(-1.0) / numSamples;

    // Load random indexes
    std::random_device rd;
    std::mt19937 g(rd());
    auto range = arange(0, numSamples);
    std::shuffle(range.begin(), range.end(), g);

    // Fill Raw Data
    for (auto i : range) {
        double xVal = i * stepSize;
        double yVal = std::sin(xVal);
        xRaw.push_back(xVal);
        yRaw.push_back(yVal);
    }

    return {TensorMeta(std::move(xRaw), {numSamples, 1}),
            TensorMeta(std::move(yRaw), {numSamples, 1})};
}

class SineNetwork final : public Network {
   public:
    explicit SineNetwork(int hiddenSize)
        : hidden_(addModule<Linear>("hidden", 1, hiddenSize)),
          output_(addModule<Linear>("output", hiddenSize, 1)) {}

   private:
    Linear& hidden_;
    Linear& output_;
    ReLU relu_;

    Tensor forwardImpl(Inputs inputs, bool train) override {
        if (inputs.size() != 1) throw std::invalid_argument("SineNetwork expects one input tensor");
        return output_(relu_(hidden_(*inputs.begin(), train)), train);
    }
};

int main(int argc, char** argv) {
    // Configuration of the sample ANN
    int numSamples = 100;
    int hiddenDimSize = 15;
    int numIterations = 2000000;
    if (argc > 2) {
        std::cerr << "Usage: " << argv[0] << " [positive iteration count]\n";
        return 1;
    }
    if (argc == 2) {
        const std::string_view count(argv[1]);
        const auto end = count.data() + count.size();
        const auto [ptr, error] = std::from_chars(count.data(), end, numIterations);
        if (error != std::errc{} || ptr != end || numIterations <= 0) {
            std::cerr << "Iteration count must be a positive integer\n";
            return 1;
        }
    }
    constexpr int logInterval = 1000;
    constexpr double lr = 1e-4;

    // Load Dataset
    auto [Xdat, ydat] = prepareDataset(numSamples);
    Tensor X(std::move(Xdat), false, "X");
    Tensor y(std::move(ydat), false, "y");

    SineNetwork model(hiddenDimSize);
    SGD optimizer(model.parameters(), lr);

    // Training Loop
    for (int step = 0; step < numIterations; ++step) {
        optimizer.zeroGrad();

        auto pred = model.forward({X}, true);

        // Backward seeds each element with one, minimizing the sum of squared errors.
        Tensor diff = (pred - y).pow(2);
        if (step % logInterval == 0 || step + 1 == numIterations) {
            const double loss = static_cast<double>(diff.fetchData().sum());
            if (!std::isfinite(loss)) {
                std::cerr << "Non-finite loss at step " << step << '\n';
                return 1;
            }
            std::cout << "Loss at step " << step << " = " << loss << '\n';
        }

        // Run BackPropagation
        diff.backward();

        optimizer.step();
    }
    return 0;
}