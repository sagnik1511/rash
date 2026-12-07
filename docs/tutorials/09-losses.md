# Choose and combine loss functions

[All tutorials](index.md) · [Loss API](../api/training.md#loss-functions) · [Next lesson](10-checkpoints-and-metrics.md)

Each function in `rash::nn::criterion` returns a scalar mean you can pass to `backward()`. Choose the function based on what your model predicts.

| Task | Function | Target |
| --- | --- | --- |
| Regression with a squared penalty | `meanSquaredError` | Tensor with the same shape as the prediction |
| Regression with an absolute penalty | `meanAbsoluteError` | Tensor with the same shape as the prediction |
| Binary or multilabel classification | `binaryCrossEntropyWithLogits` | Tensor with one value in `[0, 1]` per logit |
| One class per example | `crossEntropy` | One zero-based class index per row of logits |

Mean squared error and multiclass cross-entropy also support CUDA. The [CUDA tutorial](12-cuda.md#move-the-model-and-batch) shows how to prepare class indices and train with Adam or momentum SGD on the device.

## Backpropagate once through a weighted objective

The first part of this program combines MSE and MAE on the same predictions. The second part shows how to call the two classification losses on raw logits. Save the program as `build/tutorials/losses.cpp`.

```cpp
#include <iostream>

#include "rash/nn/criterion.hpp"

int main() {
    namespace loss = rash::nn::criterion;

    rash::Tensor prediction({3.0, -1.0}, {2}, true, "prediction");
    const rash::Tensor target({1.0, 1.0}, {2}, false, "target");
    const rash::Tensor weight(0.5, false, "MAE weight");
    const auto mse = loss::meanSquaredError(prediction, target);
    const auto mae = loss::meanAbsoluteError(prediction, target);
    auto objective = mse + mae * weight;
    objective.backward();

    std::cout << "Objective " << static_cast<double>(objective.fetchData()) << '\n';
    std::cout << "Prediction gradient";
    const auto gradient = prediction.fetchGrad();
    for (double value : gradient.rawData) std::cout << ' ' << value;
    std::cout << '\n';

    const rash::Tensor binaryLogit(0.0, false, "binary logit");
    const rash::Tensor binaryTarget(1.0, false, "binary target");
    const rash::Tensor classLogits({0.0, 0.0}, {1, 2}, false, "class logits");
    const auto binary = loss::binaryCrossEntropyWithLogits(binaryLogit, binaryTarget);
    const auto multiclass = loss::crossEntropy(classLogits, {1});
    std::cout << "Binary loss " << static_cast<double>(binary.fetchData()) << '\n';
    std::cout << "Multiclass loss " << static_cast<double>(multiclass.fetchData()) << '\n';
}
```

```sh
make build/tutorials/losses.cpp
./build/bin/losses
```

```text
Objective 5
Prediction gradient 2.25 -2.25
Binary loss 0.693147
Multiclass loss 0.693147
```

MSE contributes `[2, -2]`. MAE contributes `[0.5, -0.5]` before its weight, so it adds `[0.25, -0.25]` to the prediction gradient. The shared prediction receives both contributions before its own backward callback can run.

![Forward builds MSE plus half MAE from one prediction. Backward scales each derivative and adds both contributions before continuing through the model.](../diagrams/criterion-loss-chain.svg)

During backward, the loss callback can transfer its saved derivative buffer when the prediction has no gradient buffer. If a buffer already exists, it scales and adds each value directly. The next training step needs a fresh forward pass and objective. Use `optimizer.zeroGrad()` before that step to clear parameter gradients. See the [buffer diagram and benchmark](../performance.md#loss-backward).

For classification, pass logits directly to the loss. Convert them to probabilities separately when you need to report them. The two classification calls in the example evaluate fixed logits, so they create no backward graph.
