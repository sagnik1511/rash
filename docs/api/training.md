# Losses and optimizers

[API reference](../api.md) · [Quickstart](../quickstart.md)

## Loss functions

Include `rash/nn/criterion.hpp`, `rash/nn.hpp`, or `rash/rash.hpp`. Each function in `rash::nn::criterion` returns one scalar mean. Call `backward()` on the loss to differentiate the prediction or logits. Tensor targets are treated as fixed data, even if they track gradients elsewhere.

A loss is a scalar `Tensor` with shape `{1}`. Its gradient is propagated to the prediction or logits when tracking is enabled. Empty inputs and incompatible shapes raise `std::invalid_argument`. A class label outside the last axis raises `std::out_of_range`. Mean squared error and multiclass cross-entropy support CUDA. Place the logits or predictions and any tensor targets on the same device.

| Function | Use | Inputs |
| --- | --- | --- |
| `meanSquaredError(prediction, target)` | Regression with a squared penalty | Nonempty tensors of identical shape |
| `meanAbsoluteError(prediction, target)` | Regression with an absolute penalty | Nonempty tensors of identical shape. An exact match has a zero gradient |
| `binaryCrossEntropyWithLogits(logits, target)` | Binary or multilabel classification | Nonempty tensors of identical shape. Each target is a probability in `[0, 1]` |
| `crossEntropy(logits, labels)` | Multiclass classification | Nonempty logits with classes along the last axis. Supply one zero-based class index per row in row-major order |

The pointwise losses average over every element. Multiclass cross-entropy averages over rows. The cross-entropy functions take finite raw logits and compute the loss directly using numerically stable formulas. Apply Softmax or Sigmoid separately when you need probabilities for reporting. Inference with gradient recording disabled skips building a graph and saving derivatives.

On CPU, you can scale or add losses with tensor arithmetic and call `backward()` on the combined objective. Each loss multiplies its saved derivative by the scalar gradient from that objective. When losses share a prediction tensor, their contributions are added before the model propagates the gradient. The loss callback can transfer its derivative buffer when the prediction has no gradient buffer yet, or scale and add directly into an existing gradient. See the [combined-loss flow](../architecture.md#backward-through-combined-losses) and [buffer flow](../performance.md#loss-backward).

### Cross-entropy loss

```cpp
#include <iomanip>
#include <iostream>
#include "rash/nn/criterion.hpp"

int main() {
    rash::Tensor logits({2.0, -1.0, 0.0, 1.0}, {2, 2}, true, "logits");
    auto loss = rash::nn::criterion::crossEntropy(logits, {0, 1});
    loss.backward();
    std::cout << std::fixed << std::setprecision(6)
              << loss.detach().rawData.front() << '\n';  // 0.180925
}
```

| Label input | Constraints and placement |
| --- | --- |
| `std::vector<int>` or braced indices | Values are checked on CPU. When logits are on CUDA, the labels are uploaded for this call. |
| `Tensor` | The same device as the logits, with one finite integer index per row in flat order. CUDA checks the indices on-device and synchronizes once to read their validity. The labels are fixed inputs. |
| `CrossEntropyLabels(indices, classes)` | Validates a host vector once for a positive class count. Call `labels.to_gpu(index)` before the step to reuse the prepared device labels. Pass the same class count and number of rows as the logits. `labels.to_cpu()` moves the prepared values back. |

Prepared labels keep CUDA loss computation and backward free of label uploads and validation readbacks inside the step. See the [classification example](../tutorials/12-cuda.md#move-the-model-and-batch). The `rash::nn::crossEntropy` alias is available through `rash/nn.hpp` or `rash/nn/losses/cross_entropy.hpp`.

## Optimizers

Include `rash/nn/optimizers/optimizer.hpp` for SGD and Adam, or use `rash/nn.hpp`. Construct an optimizer once with an initializer list or vector of trainable tensor handles, such as `model.parameters()`. Each handle shares the parameter storage with your model. Listing two handles to the same tensor registers it once.

| Optimizer | Update | Persistent state per parameter element |
| --- | --- | --- |
| `rash::nn::SGD({parameters}, learningRate = 0.01, momentum = 0.0)` | Subtracts the gradient times the learning rate. With momentum, it first computes the new velocity as `momentum * velocity + gradient` and uses velocity for the update. | None with zero momentum, one double otherwise |
| `rash::nn::Adam({parameters}, learningRate = 0.001, beta1 = 0.9, beta2 = 0.999, epsilon = 1e-8)` | Tracks moving averages of the gradient and its square. It corrects their initial bias, then divides the corrected first moment by the square root of the corrected second moment plus epsilon. | Two doubles per element, plus four doubles per tensor for two alternating pairs of beta powers |

The learning rate and Adam epsilon must be finite and positive. Momentum and the Adam beta values must be in `[0, 1)`. Passing a tensor with gradient tracking disabled or an invalid option throws `std::invalid_argument`.

```cpp
rash::Tensor weight(0.0, true, "weight");
rash::Tensor target(1.0, false, "target");
rash::nn::SGD optimizer({weight}, 0.1);

optimizer.zeroGrad();
auto loss = rash::nn::criterion::meanSquaredError(weight, target);
loss.backward();    // gradient {-2}
optimizer.step();   // weight becomes 0.2
```

`zeroGrad()` and `step()` return `void`. Both SGD variants and Adam support CPU and CUDA parameters. The optimizer allocates history on the parameter's device when it first receives a gradient. Construct the optimizer before or after `model.to_gpu()`. After a parameter moves, the optimizer transfers its existing history on that parameter's next update. Keep the number of elements in each registered parameter fixed.

- `optimizer.zeroGrad()` clears the registered tensors' stored gradients and preserves optimizer history.
- `optimizer.step()` applies the stored gradients to the registered tensors in place, outside the autograd graph. The gradients remain available for inspection and can accumulate across multiple backward passes before a step.
- A parameter with no stored gradient is skipped. After a gradient has been stored, a zero gradient still counts as an update, so existing momentum or Adam history can continue to move that parameter.

Use `zeroGrad()`, run the forward pass and `backward()`, then call `step()`. See the [training tutorial](../tutorials/04-training.md) for a complete example.

## Gradient clipping

Include `rash/nn/optimizers/gradient_clipping.hpp` or `rash/nn.hpp`. Clip the accumulated gradients after backward and before the optimizer uses them.

| Call | Parameters and constraints | Result |
| --- | --- | --- |
| `clipGradNorm(parameters, maxNorm)` | Trainable tensor handles on one device. `maxNorm` must be finite and nonnegative. The norm is the L2 norm across all their stored gradients. | Returns the pre-clip norm as a `double`. If it exceeds the limit, all active gradients are multiplied by the same factor. |
| `clipGradValue(parameters, maxAbs)` | Same tensor requirements. `maxAbs` must be finite and nonnegative. | Returns `void` and clamps each active gradient to `[-maxAbs, maxAbs]` in place. |

The parameter vector can come from `model.parameters()`. Shared handles count once. Tensors with absent or lazily cleared gradients are skipped, and a set with no active gradients has norm zero. A zero limit can clear finite gradients. Existing momentum or Adam history is still available to the next optimizer step.

Norm clipping throws `std::domain_error` for nonfinite gradients before changing any gradient. For finite components whose combined norm exceeds the range of `double`, the reported norm is positive infinity and clipping still applies. Value clipping saturates infinities to the requested bounds and preserves NaNs.

Both functions also support CUDA tensors. Norm clipping synchronizes to read two scalar reduction values. Value clipping queues device work, and both functions keep gradient storage on its current device.

```cpp
#include <cmath>
#include <vector>
#include "rash/nn.hpp"

int main() {
    rash::Tensor weights({0, 0}, {2}, true, "weights");
    const rash::Tensor target({-3, 4}, {2}, false, "target");
    const auto parameters = std::vector<rash::Tensor>{weights};
    rash::nn::SGD optimizer(parameters, 0.1);

    optimizer.zeroGrad();
    auto loss = rash::nn::criterion::meanSquaredError(weights, target);
    loss.backward();  // gradient {3, -4}
    const double norm = rash::nn::clipGradNorm(parameters, 2.5);
    optimizer.step();  // uses {1.5, -2} and updates weights to {-0.15, 0.2}

    const auto values = weights.detach();
    return norm == 5.0 && std::abs(values.rawData[0] + 0.15) < 1e-12
                       && std::abs(values.rawData[1] - 0.2) < 1e-12 ? 0 : 1;
}
```

[See both clipping methods on the quadratic example](../tutorials/11-why-training-works.md#animate-one-forward-backward-and-update-step).
