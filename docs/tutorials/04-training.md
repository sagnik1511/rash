# Train a linear model

[Tutorials](index.md) · [Previous lesson](03-activations.md) · [Next lesson](05-tensor-math.md)

Fit the line `y = 2x + 1` from four examples. Start the weight and bias at zero and learn both values by minimizing the sum of squared prediction errors.

| Tensor | Shape | Gradient tracking |
| --- | --- | --- |
| Inputs and targets | `{4, 1}` each | Disabled |
| Weight | `{1, 1}` | Enabled |
| Bias | `{1}` | Enabled and broadcast across the four predictions |

![A training step clears gradients, runs the forward pass, computes the error, runs backward, and updates parameters.](../diagrams/training-loop.svg)

This model registers a `Linear` child. The layer owns the weight and bias and performs one matrix product and a bias addition. The parent defines how that layer is called.

## Fit the line and predict a new value

```cpp
#include <iomanip>
#include <iostream>

#include "rash/rash.hpp"

class LineModel final : public rash::Network {
public:
    LineModel() : line_(addModule<rash::Linear>("line", 1, 1)) {
        line_.weight().updateData(rash::TensorMeta({0}, {1, 1}));
    }

private:
    rash::Linear& line_;

    rash::Tensor forwardImpl(const rash::Tensor& input, bool) override {
        return line_(input);
    }
};

int main() {
    rash::Tensor inputs({1, 2, 3, 4}, {4, 1}, false, "inputs");
    rash::Tensor targets({3, 5, 7, 9}, {4, 1}, false, "targets");
    LineModel model;
    const auto parameters = model.parameters();
    rash::SGD optimizer(parameters, 0.01);
    constexpr int steps = 1500;

    std::cout << std::fixed << std::setprecision(4);
    model.train();
    for (int step = 0; step < steps; ++step) {
        optimizer.zeroGrad();

        auto prediction = model(inputs);
        auto errors = (prediction - targets).pow(2);
        if (step == 0 || step + 1 == steps) {
            std::cout << "step " << step << " loss "
                      << static_cast<double>(errors.fetchData().sum()) << '\n';
        }
        errors.backward();

        optimizer.step();
    }

    const rash::Tensor newInput({5}, {1, 1}, false, "new input");
    model.infer();
    const auto prediction = model(newInput);
    std::cout << "weight " << parameters[0].fetchData().rawData.front() << '\n';
    std::cout << "bias " << static_cast<double>(parameters[1].fetchData()) << '\n';
    std::cout << "prediction at x=5 " << prediction.fetchData().rawData.front() << '\n';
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

The logged loss reduces a data snapshot for display. Backward starts each element of `errors` with a gradient of 1, giving the gradient of the sum. The optimizer is constructed outside the loop. Each call to `step()` uses the gradients from backward to update the weight and bias in place. Before predicting at `x = 5`, `model.infer()` switches the model and its registered Linear layer to inference mode. Call `model.train()` to resume recording the training graph.

## Try momentum or Adam

Replace the SGD declaration with `rash::SGD optimizer(parameters, 0.003, 0.9);` to try momentum. Momentum carries part of the previous update direction into the next step. Try `rash::Adam optimizer(parameters, 0.05);` to give each parameter element its own gradient magnitude estimate. The rest of the training loop is the same. Learning rates here are for this example's sum of squared errors.

See the [network API](../api/networks.md#network-and-linear) for layer registration and the [optimizer reference](../api/training.md#optimizers) for defaults, gradient handling, and memory use.

[Build this example](index.md#build-and-run-a-lesson) · [Run the two-layer ANN](../quickstart.md#run-the-ann-example) · [Why training improves predictions](11-why-training-works.md)
