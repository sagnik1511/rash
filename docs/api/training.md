# Losses and optimizers

[API reference](../api.md) · [Quickstart](../quickstart.md)

## Loss functions

Include `rash/nn/criterion.hpp`, `rash/nn.hpp`, or `rash/rash.hpp`. Each function in `rash::nn::criterion` returns one scalar mean. Call `backward()` on the loss to differentiate the prediction or logits. Tensor targets are treated as fixed data, even if they track gradients elsewhere.

A loss is a scalar `Tensor` with shape `{1}`. Its gradient is propagated to the prediction or logits when tracking is enabled. Empty inputs and incompatible shapes raise `std::invalid_argument`. A class label outside the last axis raises `std::out_of_range`. Mean squared error and multiclass cross-entropy support CUDA. Place the logits or predictions and any tensor targets on the same device.

### `meanSquaredError(prediction, target)`

**Parameters** Nonempty tensors of the same shape. The target is fixed for this loss.

**Returns** A scalar `Tensor` containing the mean of squared differences.

```cpp
rash::Tensor p(2.0, true, "prediction"), target(1.0, false, "target");
auto loss = rash::nn::criterion::meanSquaredError(p, target);  // 1
```

### `meanAbsoluteError(prediction, target)`

**Parameters** Nonempty tensors of the same shape. The target is fixed for this loss.

**Returns** A scalar `Tensor` containing the mean absolute difference. An exact match gives zero gradient.

```cpp
rash::Tensor p(3.0, true, "prediction"), target(1.0, false, "target");
auto loss = rash::nn::criterion::meanAbsoluteError(p, target);  // 2
```

### `binaryCrossEntropyWithLogits(logits, target)`

**Parameters** Nonempty tensors of equal shape. Supply raw finite logits and targets in `[0, 1]`.

**Returns** A scalar `Tensor` with mean binary cross-entropy over all elements.

```cpp
rash::Tensor z(0.0, true, "logit"), target(1.0, false, "target");
auto loss = rash::nn::criterion::binaryCrossEntropyWithLogits(z, target);  // ln(2)
```

### `crossEntropy(logits, labels)`

**Parameters** Finite logits with classes on the last axis. Pass one zero-based class index per row, using a vector, tensor, or prepared labels.

**Returns** A scalar `Tensor` with mean negative log probability of the selected classes.

```cpp
rash::Tensor logits({2.0, -1.0, 0.0, 1.0}, {2, 2}, true, "logits");
auto loss = rash::nn::criterion::crossEntropy(logits, {0, 1});  // about 0.180925
loss.backward();
```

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

#### `Vector and tensor labels`

**Parameters** `std::vector<int>` and braced indices are validated on CPU and uploaded for CUDA logits. Tensor labels hold finite, whole-number IDs on the same device as the logits. CUDA checks tensor labels on-device and reads one validity flag.

**Returns** Both overloads return the scalar loss. Labels are fixed inputs.

```cpp
rash::Tensor logits({2.0, -1.0, 0.0, 1.0}, {2, 2}, true, "logits");
auto fromVector = rash::nn::criterion::crossEntropy(logits, std::vector<int>{0, 1});
rash::Tensor labels({0.0, 1.0}, {2}, false, "labels");
auto fromTensor = rash::nn::criterion::crossEntropy(logits, labels);
```

#### `CrossEntropyLabels(indices, classes), to_gpu(index = 0), to_cpu()`

**Parameters** Supply a vector of valid indices and a positive class count matching the logits. A CUDA placement must match the logits. Transfer after validation and before training.

**Returns** The constructor prepares reusable labels. Transfers return a reference to the prepared labels. Pass the result to `crossEntropy()` for a scalar loss.

```cpp
rash::nn::criterion::CrossEntropyLabels labels({0, 1}, 2);
rash::Tensor logits({2.0, -1.0, 0.0, 1.0}, {2, 2}, true, "logits");
auto loss = rash::nn::criterion::crossEntropy(logits, labels);
// For a CUDA step, transfer both logits and labels to the same GPU first.
```

Prepared labels keep CUDA loss computation and backward free of label uploads and validation readbacks inside the step. See the [classification example](../tutorials/12-cuda.md#move-the-model-and-batch). The `rash::nn::crossEntropy` alias is available through `rash/nn.hpp` or `rash/nn/losses/cross_entropy.hpp`.

## Optimizers

Include `rash/nn/optimizers/optimizer.hpp` for SGD and Adam, or use `rash/nn.hpp`. Construct an optimizer once with an initializer list or vector of trainable tensor handles, such as `model.parameters()`. Each handle shares the parameter storage with your model. Listing two handles to the same tensor registers it once.

### `SGD(parameters, learningRate = 0.01, momentum = 0.0)`

**Parameters** Trainable tensor handles, a finite positive learning rate, and momentum in `[0, 1)`.

**Returns** An optimizer. It subtracts the scaled gradient or, with momentum, the scaled velocity `momentum * velocity + gradient`. Momentum uses one double of state per element.

```cpp
rash::Tensor w(0.0, true, "w");
rash::nn::SGD optimizer({w}, 0.1, 0.9);
```

### `Adam(parameters, learningRate = 0.001, beta1 = 0.9, beta2 = 0.999, epsilon = 1e-8)`

**Parameters** Trainable tensor handles. The learning rate and epsilon must be finite and positive. Both beta values must be in `[0, 1)`.

**Returns** An optimizer with bias-corrected first and second moments. It uses two doubles per element plus four doubles per tensor for alternating beta powers.

```cpp
rash::Tensor w(0.0, true, "w");
rash::nn::Adam optimizer({w}, 0.001);
```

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

### `zeroGrad(), step()`

**Parameters** Both take no arguments. Call `step()` after backward, using the current gradients of the registered parameters.

**Returns** Both return `void`.

- `optimizer.zeroGrad()` clears the registered tensors' stored gradients and preserves optimizer history.
- `optimizer.step()` applies the stored gradients to the registered tensors in place, outside the autograd graph. The gradients remain available for inspection and can accumulate across multiple backward passes before a step.
- A parameter with no stored gradient is skipped. After a gradient has been stored, a zero gradient still counts as an update, so existing momentum or Adam history can continue to move that parameter.

Use `zeroGrad()`, run the forward pass and `backward()`, then call `step()`. See the [training tutorial](../tutorials/04-training.md) for a complete example.

## Gradient clipping

Include `rash/nn/optimizers/gradient_clipping.hpp` or `rash/nn.hpp`. Clip the accumulated gradients after backward and before the optimizer uses them.

### `clipGradNorm(parameters, maxNorm)`

**Parameters** Trainable tensor handles on one device, with a finite nonnegative L2 limit.

**Returns** The pre-clip global L2 norm as a `double`. When it exceeds the limit, active gradients are scaled in place.

```cpp
rash::Tensor w(2.0, true, "w");
(w * w).backward();
double before = rash::nn::clipGradNorm({w}, 1.0);  // 4, gradient becomes 1
```

### `clipGradValue(parameters, maxAbs)`

**Parameters** Trainable tensor handles on one device, with a finite nonnegative magnitude limit.

**Returns** `void`. The call clamps each active gradient in place to `[-maxAbs, maxAbs]`.

```cpp
rash::Tensor w(2.0, true, "w");
(w * w).backward();
rash::nn::clipGradValue({w}, 0.5);  // gradient becomes 0.5
```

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
