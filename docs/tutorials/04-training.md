# Train a linear model

[Tutorials](index.md) · [Previous lesson](03-activations.md)

Fit the line `y = 2x + 1` from four examples. Start the weight and bias at zero and learn both values by minimizing the sum of squared prediction errors.

| Tensor | Shape | Gradient tracking |
| --- | --- | --- |
| Inputs and targets | `{4, 1}` each | Disabled |
| Weight | `{1, 1}` | Enabled |
| Bias | `{1}` | Enabled and broadcast across the four predictions |

![A training step clears gradients, runs the forward pass, computes the error, runs backward, and updates parameters.](../diagrams/training-loop.svg)

The diagram shows the same step order for the ANN example. This linear model uses one matrix product and a bias in its forward pass.

## Fit the line and predict a new value

```cpp
#include <iomanip>
#include <iostream>

#include "rash/rash.hpp"

int main() {
    rash::Tensor inputs({1, 2, 3, 4}, {4, 1}, false, "inputs");
    rash::Tensor targets({3, 5, 7, 9}, {4, 1}, false, "targets");
    rash::Tensor weight({0}, {1, 1}, true, "weight");
    rash::Tensor bias(0.0, true, "bias");
    constexpr double learningRate = 0.01;
    constexpr int steps = 1500;

    std::cout << std::fixed << std::setprecision(4);
    for (int step = 0; step < steps; ++step) {
        weight.zeroGrad();
        bias.zeroGrad();

        auto prediction = rash::Tensor::matmul(inputs, weight) + bias;
        auto errors = (prediction - targets).pow(2);
        if (step == 0 || step + 1 == steps) {
            std::cout << "step " << step << " loss "
                      << static_cast<double>(errors.fetchData().sum()) << '\n';
        }
        errors.backward();

        weight.updateData(weight.fetchData() - weight.fetchGrad() * learningRate);
        bias.updateData(bias.fetchData() - bias.fetchGrad() * learningRate);
    }

    const rash::TensorMeta newInput({5}, {1, 1});
    const auto prediction = rash::TensorMeta::matmul(newInput, weight.fetchData()) + bias.fetchData();
    std::cout << "weight " << weight.fetchData().rawData.front() << '\n';
    std::cout << "bias " << static_cast<double>(bias.fetchData()) << '\n';
    std::cout << "prediction at x=5 " << prediction.rawData.front() << '\n';
}
```

### Expected output

```text
step 0 loss 164.0000
step 1499 loss 0.0000
weight 2.0000
bias 1.0000
prediction at x=5 11.0000
```

The logged loss reduces a data snapshot for display. Backward stays on `errors`, whose elements each receive an initial gradient of 1, giving the gradient of the sum. Update the parameters only after backward, and clear their gradients before the next step. The prediction at `x = 5` runs directly on `TensorMeta` snapshots, so it creates no training graph.

[Build this example](index.md#build-and-run-a-lesson) · [Run the two-layer ANN](../quickstart.md#run-the-ann-example)
