#include <cmath>
#include <iostream>

#include "../rash/rash.hpp"
#include "lossPlot.hpp"

int main() {
    rash::Tensor a(5, true, "a");
    rash::Tensor b(1, true, "b");
    double lr1 = 1;
    double lr2 = 1;
    constexpr double tolerance = 0.0001;
    constexpr int maxIterations = 100000;
    std::ofstream lossHistory("data.dat");

    // Minimize a² + b² with step sizes scaled by the current gradients.
    int iter = 0;
    for (; iter < maxIterations && lr1 + lr2 > tolerance; ++iter) {
        a.zeroGrad();
        b.zeroGrad();

        auto loss = a * a + b * b;
        const double value = static_cast<double>(loss.fetchData());
        if (!std::isfinite(value)) {
            std::cerr << "Non-finite loss at iteration " << iter << '\n';
            return 1;
        }
        lossHistory << iter << ' ' << value << '\n';
        loss.backward();

        const double gradA = static_cast<double>(a.fetchGrad());
        const double gradB = static_cast<double>(b.fetchGrad());
        lr1 = gradA * 0.001;
        lr2 = gradB * 0.001;
        a.updateData(a.fetchData() - gradA * lr1);
        b.updateData(b.fetchData() - gradB * lr2);

        if (iter % 1000 == 0) {
            std::cout << "Loss at iteration " << iter << " = " << value << '\n';
        }
    }

    std::cout << "Completed " << iter << " iterations\n";
    const bool saved = plotLossHistory(lossHistory, iter);
    return saved && lr1 + lr2 <= tolerance ? 0 : 1;
}
