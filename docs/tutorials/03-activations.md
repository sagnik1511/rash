# Activations and probabilities

[Tutorials](index.md) · [Previous lesson](02-autograd.md) · [Next lesson](04-training.md)

Pointwise activations such as ReLU and Tanh transform each element independently. Softmax works along an axis and couples the elements of each slice. On a `{batch, classes}` tensor, `Softmax{-1}` normalizes each row across the classes.

![ReLU is zero on negative inputs, LeakyReLU has a small negative slope there, Sigmoid approaches zero and one, and Tanh approaches minus one and one.](../diagrams/tensor-activations.svg)

ReLU and LeakyReLU both follow the identity line for positive inputs.

## Normalize two rows and backpropagate a score

The logits include large offsets. Softmax subtracts each row's maximum before exponentiation, so the offsets leave the probabilities unchanged.

![After subtracting the maximum, each row has one zero and two values of minus log 2. Exponentiation gives one 1 and two 0.5 values. Dividing each row by 2 yields its three probabilities.](../diagrams/tensor-softmax.svg)

```cpp
#include <cmath>
#include <iomanip>
#include <iostream>

#include "rash/rash.hpp"

int main() {
    const double logTwo = std::log(2.0);
    rash::Tensor logits({1000, 1000 + logTwo, 1000, -1000, -1000, -1000 + logTwo},
                        {2, 3}, true, "logits");
    rash::Tensor classWeights({0, 1, 2}, {3}, false, "class weights");

    auto probabilities = rash::Softmax{-1}(logits);
    auto weightedScores = probabilities * classWeights;
    weightedScores.backward();

    const auto values = probabilities.fetchData();
    const auto gradients = logits.fetchGrad();
    std::cout << std::fixed << std::setprecision(4);

    for (int row = 0; row < 2; ++row) {
        std::cout << "probabilities";
        for (int column = 0; column < 3; ++column) {
            std::cout << ' ' << values.rawData[row * 3 + column];
        }
        std::cout << '\n';

        std::cout << "logit gradients";
        for (int column = 0; column < 3; ++column) {
            const double value = gradients.rawData[row * 3 + column];
            std::cout << ' ' << (std::abs(value) < 1e-12 ? 0.0 : value);
        }
        std::cout << '\n';
    }
}
```

### Expected output

```text
probabilities 0.2500 0.5000 0.2500
logit gradients -0.2500 0.0000 0.2500
probabilities 0.2500 0.2500 0.5000
logit gradients -0.3125 -0.0625 0.3750
```

Each row sums to 1. The weights broadcast across both rows, and calling `backward()` on the weighted scores differentiates their sum. Within each row, increasing one logit changes the other class probabilities too. The gradients sum to zero across each row because shifting every logit in a row by the same amount leaves Softmax unchanged.

See the [activation reference](../api/math.md#activations) for the other callables and axis options.

[Build this example](index.md#build-and-run-a-lesson) · [Continue to training](04-training.md)
