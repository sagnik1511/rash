# API reference

[Quickstart](quickstart.md) · [Architecture](architecture.md)

Include `rash/rash.hpp` for the public types in the `rash` namespace. Programs link a CBLAS library such as OpenBLAS.

## Tensor

A `Tensor` is a shared handle. Copies refer to the same value, gradient, and backward node.

| Task | API | Behavior |
| --- | --- | --- |
| Construct a value | `Tensor(double, bool, std::string)`, `Tensor(TensorMeta, bool, std::string)`, or `Tensor(std::vector<double>, std::vector<int>, bool, std::string)` | The Boolean enables gradient tracking. The string labels the tensor. A scalar uses shape `{1}`. Dimensions must be nonnegative and fit the library’s `int` indexing range. |
| Initialize random values | `Tensor::rand(shape, requiresGrad = false, tensorTag = "")` | Allocates a tensor and fills it with uniform random values. |
| Read shape or storage | `shape()`, `fetchData()`, `fetchGrad()` | Data and gradient reads return copies. Reading a gradient before accumulation returns a zero-filled snapshot. |
| Apply elementwise operations | Binary `+`, `-`, `*`, `/`, unary `-`, `exp()`, and `pow(int)` | Binary arithmetic accepts broadcast-compatible tensor operands. These operations can record backward. |
| Compare values | `>`, `>=`, `<`, `<=` | Returns a tensor of numeric mask values with gradient tracking disabled. |
| Apply a matrix operation | `Tensor::matmul(left, right)`, `T()` | Matmul supports vectors, matrices, and batches. `T()` reverses axes and creates a new value. |
| Train | `backward()`, `zeroGrad()`, `applyGradient(learningRate)`, `updateData(TensorMeta)` | Backward consumes the recorded graph and seeds each root element with one. Reset leaf gradients before the next step as needed. Update parameters after backward. Values passed to `updateData()` or `updateGrad()` must match the tensor shape. `applyGradient()` subtracts the scaled, stored gradient in place and leaves the gradient available for inspection. A tensor with no stored gradient stays unchanged. |

The [gradient contract](architecture.md#gradient-contract) explains the all-ones seed, shared branches, and operand lifetimes. Use `fetchData().sum()` for a reporting-only reduction.

## TensorMeta

`TensorMeta` owns a shape and contiguous row-major doubles. It is also the return type for data and gradient snapshots.

| Task | API |
| --- | --- |
| Create storage | `TensorMeta(double)`, `TensorMeta(std::vector<int> shape)`, `TensorMeta(std::vector<double> data, std::vector<int> shape)` |
| Inspect layout | `shape()`, `ndim()`, `rawData` |
| Multiply matrices | `TensorMeta::matmul(left, right)` |
| Transform layout | `permute(order)`, `transpose(dim1 = -1, dim2 = -2)`, `T()`, `squeeze(dim = 0)`, `unsqueeze(dim = 0)` |
| Reduce for reporting | `sum(dims, keepDims)`, `mean(dims, keepDims)`, `min(dims, keepDims)`, `max(dims, keepDims)` |

`TensorMeta` arithmetic takes place outside the differentiation graph. Layout transformations return owning values. Reductions default to all axes and drop reduced dimensions unless `keepDims` is true. Negative axes count from the end. An all-axis reduction without `keepDims` uses scalar shape `{1}`.

## Activations

Activation objects are callable with a `Tensor`. Each returns a tensor of the same shape and participates in backward when its input requires gradients.

| Activation | Behavior |
| --- | --- |
| `rash::ReLU{}` | Keeps positive inputs and maps negative inputs to zero. Backward uses a compact mask. |
| `rash::LeakyReLU{negativeSlope}` | Uses the specified slope on the negative side and in backward at zero. The default slope is `0.01`. |
| `rash::Sigmoid{}` | Applies the logistic function elementwise, producing values between 0 and 1. |
| `rash::Tanh{}` | Applies the hyperbolic tangent elementwise, producing values between −1 and 1. |
| `rash::Softmax{axis}` | Converts finite logits into probabilities that sum to 1 along the selected axis. The default axis is `-1` (last). Negative axes count from the end. An axis outside the input rank throws `std::out_of_range`. |

```cpp
rash::Tensor logits({1.0, 2.0, 3.0}, {3}, false, "logits");
auto probabilities = rash::Softmax{}(logits);
```

Sigmoid and Softmax avoid exponentiating large positive inputs. Softmax subtracts the largest logit of each slice and computes the coupled backward gradient without allocating a Jacobian matrix.

## Optimizers

Construct an optimizer once with a list of trainable tensor handles. Each handle shares the parameter storage with your model. Listing two handles to the same tensor registers it once.

| Optimizer | Update | Persistent state per parameter element |
| --- | --- | --- |
| `rash::SGD({parameters}, learningRate = 0.01, momentum = 0.0)` | Subtracts the gradient times the learning rate. With momentum, it first computes the new velocity as `momentum * velocity + gradient` and uses velocity for the update. | None with zero momentum, one double otherwise |
| `rash::Adam({parameters}, learningRate = 0.001, beta1 = 0.9, beta2 = 0.999, epsilon = 1e-8)` | Tracks moving averages of the gradient and its square. It corrects their initial bias, then divides the corrected first moment by the square root of the corrected second moment plus epsilon. | Two doubles, plus two beta powers per tensor |

The learning rate and Adam epsilon must be finite and positive. Momentum and the Adam beta values must be in `[0, 1)`. Passing a tensor with gradient tracking disabled or an invalid option throws `std::invalid_argument`.

- `optimizer.zeroGrad()` clears the registered tensors' stored gradients and preserves optimizer history.
- `optimizer.step()` applies the stored gradients to the registered tensors in place, outside the autograd graph. The gradients remain available for inspection and can accumulate across multiple backward passes before a step.
- A parameter with no stored gradient is skipped. After a gradient has been stored, a zero gradient still counts as an update, so existing momentum or Adam history can continue to move that parameter.

Use `zeroGrad()`, run the forward pass and `backward()`, then call `step()`. See the [training tutorial](tutorials/04-training.md) for a complete example.
