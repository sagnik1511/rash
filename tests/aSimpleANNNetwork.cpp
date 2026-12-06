// g++ -std=c++20 tests/aSimpleANNNetwork.cpp -o rash-ann -lopenblas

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
    double lr = 1e-4;

    // Load Dataset
    auto [Xdat, ydat] = prepareDataset(numSamples);
    Tensor X(std::move(Xdat), false, "X");
    Tensor y(std::move(ydat), false, "y");

    // First Layer
    Tensor w1 = Tensor::rand({hiddenDimSize, 1}, true, "W1");
    Tensor b1 = Tensor::rand({hiddenDimSize}, true, "b1");

    // ReLU
    ReLU relu;

    // Hidden Layer
    Tensor w2 = Tensor::rand({1, hiddenDimSize}, true, "W2");
    Tensor b2 = Tensor::rand({1}, true, "b2");

    // Training Loop
    for (int step = 0; step < numIterations; ++step) {
        // Zero Grad
        w1.zeroGrad(), b1.zeroGrad();
        w2.zeroGrad(), b2.zeroGrad();

        // Make Predictions from the ANN
        Tensor hidden = relu(Tensor::matmul(X, w1.T()) + b1);
        hidden.updateTag("Hidden");

        Tensor pred = Tensor::matmul(hidden, w2.T()) + b2;
        pred.updateTag("pred");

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

        // Update Grads
        w1.updateData(w1.fetchData() - (w1.fetchGrad() * lr));
        b1.updateData(b1.fetchData() - (b1.fetchGrad() * lr));

        w2.updateData(w2.fetchData() - (w2.fetchGrad() * lr));
        b2.updateData(b2.fetchData() - (b2.fetchGrad() * lr));
    }
    return 0;
}