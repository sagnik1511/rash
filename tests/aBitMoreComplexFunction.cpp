#include <cmath>
#include <iostream>

#include "../rash/rash.hpp"
#include "lossPlot.hpp"

int main() {
    rash::Tensor a(5, true, "a");
    rash::Tensor b(1, true, "b");
    rash::Tensor c(10, true, "c");
    rash::Tensor d(5, true, "d");
    constexpr int iterations = 1000;
    constexpr double learningRate = 0.0001;
    std::ofstream lossHistory("data.dat");

    // Both branches use the same intermediate. Backward must collect both contributions.
    for (int iter = 0; iter < iterations; ++iter) {
        a.zeroGrad();
        b.zeroGrad();
        c.zeroGrad();
        d.zeroGrad();

        auto sum = a + b;
        auto ratio = sum / c.exp();
        auto product = sum * d;
        auto loss = (ratio - product).pow(2);
        const double value = static_cast<double>(loss.fetchData());
        if (!std::isfinite(value)) {
            std::cerr << "Non-finite loss at iteration " << iter << '\n';
            return 1;
        }
        lossHistory << iter << ' ' << value << '\n';
        loss.backward();

        a.updateData(a.fetchData() - a.fetchGrad() * learningRate);
        b.updateData(b.fetchData() - b.fetchGrad() * learningRate);
        c.updateData(c.fetchData() - c.fetchGrad() * learningRate);
        d.updateData(d.fetchData() - d.fetchGrad() * learningRate);

        if (iter % 100 == 0 || iter + 1 == iterations) {
            std::cout << "Loss at iteration " << iter << " = " << value << '\n';
        }
    }

    return plotLossHistory(lossHistory, iterations) ? 0 : 1;
}
