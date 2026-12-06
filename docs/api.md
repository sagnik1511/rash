# API reference

[Quickstart](quickstart.md) · [Architecture](architecture.md)

Include `rash/rash.hpp` for the public types in the `rash` namespace. Programs link a CBLAS library such as OpenBLAS.

## Tensor

A `Tensor` is a shared handle. Copies refer to the same value, gradient, and backward node.

| Task | API | Behavior |
| --- | --- | --- |
| Construct a value | `Tensor(double, bool, std::string)`, `Tensor(TensorMeta, bool, std::string)`, or `Tensor(std::vector<double>, std::vector<int>, bool, std::string)` | The Boolean enables gradient tracking. The string labels the tensor. A scalar uses shape `{1}`. Dimensions must be nonnegative and fit the library’s `int` indexing range. |
| Initialize values | `Tensor(shape, requiresGrad = false)`, `tensor.init(mode)`, `tensor.init(mode, engine)` | Construct a zero-filled tensor and refill it in place. See [initialization](#initialization). |
| Create a random tensor | `Tensor::rand(shape, requiresGrad = false, tensorTag = "")` | Allocates a tensor and fills it with uniform values in `[0, 1)`. |
| Read shape or storage | `shape()`, `fetchData()`, `fetchGrad()` | Data and gradient reads return copies. Reading a gradient before accumulation returns a zero-filled snapshot. |
| Apply elementwise operations | Binary `+`, `-`, `*`, `/`, unary `-`, [unary math](#unary-math), and [`atan2(y, x)`](#two-argument-arctangent) | Binary arithmetic accepts broadcast-compatible tensor operands. These operations can record backward. |
| Compare values | `>`, `>=`, `<`, `<=` | Returns a tensor of numeric mask values with gradient tracking disabled. |
| Apply a matrix operation | `Tensor::matmul(left, right)`, `T()` | Matmul supports vectors, matrices, and batches. `T()` reverses axes and creates a new value. |
| Train | `backward()`, `zeroGrad()`, `applyGradient(learningRate)`, `updateData(TensorMeta)` | Backward consumes the recorded graph and seeds each root element with one. Reset leaf gradients before the next step as needed. Update parameters after backward. Values passed to `updateData()` or `updateGrad()` must match the tensor shape. `applyGradient()` subtracts the scaled, stored gradient in place and leaves the gradient available for inspection. A tensor with no stored gradient stays unchanged. |

The [gradient contract](architecture.md#gradient-contract) explains the all-ones seed, shared branches, and operand lifetimes. Use `fetchData().sum()` for a reporting-only reduction.

### Initialization

Construct a tensor with a shape, then call `init()` to choose its values.

```cpp
rash::Tensor weights({4, 5}, true);
std::mt19937 rng(42);
weights.init("normal", rng);
```

| Mode | Distribution |
| --- | --- |
| `"uniform"`, `"random"` | Uniform on `[0, 1)` |
| `"normal"` | Normal with mean 0 and standard deviation 1 |
| `"skewed"` | Positive, right-skewed log-normal with underlying normal mean 0 and standard deviation 1 |

Supply a C++ random engine such as `std::mt19937`, `std::mt19937_64`, or `std::minstd_rand` to choose the algorithm. The engine advances in place. A seed reproduces values with the same standard library, engine, mode, and draw sequence. Calls without an engine use a thread-local `std::mt19937` seeded once from `std::random_device`.

`init()` preserves the tensor's shape and storage, updates its aliases, and clears any stored gradient. Use it before constructing a forward graph with those values. Unknown mode names throw `std::invalid_argument`. For custom distribution parameters or other distributions, use `TensorMeta::fillRandomData(engine, distribution)`.

[Try seeded initialization](tutorials/01-tensors.md#repeat-an-initialization)

### Unary math

These methods operate on each element, preserve the input shape, and support backward on trainable tensors. Sine, cosine, and tangent take radians. Inverse trigonometric functions return radians.

| API | Forward value | Local derivative |
| --- | --- | --- |
| `x.exp()` | e raised to x | e raised to x |
| `x.exp2()` | 2 raised to x | ln(2) × exp2(x) |
| `x.expm1()` | e raised to x minus 1, computed accurately near zero | exp(x) |
| `x.pow(n)` | x raised to the scalar exponent `n` | n × x raised to n − 1. A zero exponent gives zero gradient. |
| `x.sqrt()` | Square root | 1 / (2 × sqrt(x)) |
| `x.log()` | Natural logarithm | 1 / x |
| `x.log2()` | Base-2 logarithm | 1 / (x × ln(2)) |
| `x.log10()` | Base-10 logarithm | 1 / (x × ln(10)) |
| `x.log1p()` | Natural logarithm of 1 + x, computed accurately near zero | 1 / (1 + x) |
| `x.sin()` | Sine | cos(x) |
| `x.cos()` | Cosine | −sin(x) |
| `x.tan()` | Tangent | 1 + tan(x)² |
| `x.asin()` | Arcsine | 1 / sqrt(1 − x²) |
| `x.acos()` | Arccosine | −1 / sqrt(1 − x²) |
| `x.atan()` | Arctangent | 1 / (1 + x²) |
| `x.sinh()` | Hyperbolic sine | cosh(x) |
| `x.cosh()` | Hyperbolic cosine | sinh(x) |

`pow()` accepts a `double` exponent, so `x.pow(0.5)` computes a square root on nonnegative inputs. Integer arguments such as `x.pow(2)` still work. Forward operations follow the real-valued C++ math functions. Negative bases with fractional powers and negative inputs to `sqrt()` yield NaN. `log()`, `log2()`, and `log10()` yield NaN below zero. `log1p()` yields NaN below −1. Their gradients also yield NaN outside those domains. At their boundary, the logarithms return negative infinity. Derivatives at singular points can yield infinities or NaNs. `asin()` and `acos()` accept inputs in `[-1, 1]`. Inputs outside that range yield NaN in forward and backward. At either endpoint their local derivatives are positive and negative infinity, respectively.

```cpp
#include <iostream>
#include "rash/rash.hpp"

int main() {
    rash::Tensor x(4.0, true, "x");
    auto value = x.pow(0.5) + x.log();
    value.backward();
    std::cout << static_cast<double>(value.fetchData()) << '\n';  // 3.38629
    std::cout << static_cast<double>(x.fetchGrad()) << '\n';      // 0.5
}
```

### Two-argument arctangent

`Tensor::atan2(y, x)` returns the signed angle of each coordinate pair in radians. The operands broadcast to a common shape, and backward sums contributions over the expanded axes. For finite coordinates away from the origin, backward uses the local formulas `x / (x² + y²)` for `y` and `-y / (x² + y²)` for `x`. On the negative x-axis, these formulas follow the local branch even though the forward angle wraps across ±π. Forward follows `std::atan2` at the origin and for nonfinite coordinates. The gradients for those coordinate pairs are NaN.

```cpp
#include <iostream>
#include "rash/rash.hpp"

int main() {
    rash::Tensor y(3.0, true, "y");
    rash::Tensor x(4.0, true, "x");
    auto angle = rash::Tensor::atan2(y, x);
    angle.backward();
    std::cout << static_cast<double>(angle.fetchData()) << '\n';  // 0.643501
    std::cout << static_cast<double>(y.fetchGrad()) << '\n';      // 0.16
    std::cout << static_cast<double>(x.fetchGrad()) << '\n';      // -0.12
}
```

See the [tensor math tutorial](tutorials/05-tensor-math.md) for a full example with broadcasting and weighted gradients.

## TensorMeta

`TensorMeta` owns a shape and contiguous row-major doubles. It is also the return type for data and gradient snapshots.

| Task | API |
| --- | --- |
| Create storage | `TensorMeta(double)`, `TensorMeta(std::vector<int> shape)`, `TensorMeta(std::vector<double> data, std::vector<int> shape)` |
| Inspect layout | `shape()`, `ndim()`, `size(axis)`, `rawData` |
| Fill existing storage | `init(mode)`, `init(mode, engine)`, `fillRandomData(engine, distribution)` |
| Multiply matrices | `TensorMeta::matmul(left, right)` |
| Apply unary math | `TensorMeta::exp(x)`, `exp2(x)`, `expm1(x)`, `pow(x, n)`, `sqrt(x)`, `log(x)`, `log2(x)`, `log10(x)`, `log1p(x)`, `sin(x)`, `cos(x)`, `tan(x)`, `asin(x)`, `acos(x)`, `atan(x)`, `sinh(x)`, `cosh(x)`, `abs(x)` |
| Compute signed angles | `TensorMeta::atan2(y, x)` |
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

## Network and Linear

Derive from `rash::Network` and define `Tensor forwardImpl(Inputs inputs, bool train)`. `Inputs` is a `std::initializer_list<Tensor>`. Use ordinary tensor operations in the body, and pass `train` to child layers. A single-input layer can be called as `layer(input, train)`.

| API | Behavior |
| --- | --- |
| `model.forward({inputs}, true)` | Runs the forward pass and records operations that require gradients. Call `loss.backward()` explicitly to accumulate them. |
| `model.forward({inputs}, false)` | Runs inference with gradient recording disabled for the call and its child calls, then restores the caller's recording mode. |
| `addModule<Layer>(name, args...)` | In a subclass, constructs and owns a child layer and returns a reference to it. Reusing that reference in forward shares the layer's parameters. |
| `registerParameter(name, tensor)` | In a subclass, registers a trainable tensor owned by the layer. Built-in layers register their own parameters. |
| `parameters()`, `namedParameters()` | Collect trainable handles recursively in registration order. Shared tensors appear once, and names use the first registered path, such as `hidden.weight`. |

`rash::Linear(inFeatures, outFeatures)` applies `input × weight + bias` over the last axis. It accepts one input of shape `{..., inFeatures}` and returns `{..., outFeatures}`. The layer initializes weights uniformly within ±1/√inFeatures and biases to zero. Pass a seeded random engine as the third constructor argument to set the draw sequence. `weight()` and `bias()` return shared tensor handles for inspection or initialization.

See the [training tutorial](tutorials/04-training.md) for a complete subclass and both forward modes.

## Optimizers

Construct an optimizer once with an initializer list or vector of trainable tensor handles, such as `model.parameters()`. Each handle shares the parameter storage with your model. Listing two handles to the same tensor registers it once.

| Optimizer | Update | Persistent state per parameter element |
| --- | --- | --- |
| `rash::SGD({parameters}, learningRate = 0.01, momentum = 0.0)` | Subtracts the gradient times the learning rate. With momentum, it first computes the new velocity as `momentum * velocity + gradient` and uses velocity for the update. | None with zero momentum, one double otherwise |
| `rash::Adam({parameters}, learningRate = 0.001, beta1 = 0.9, beta2 = 0.999, epsilon = 1e-8)` | Tracks moving averages of the gradient and its square. It corrects their initial bias, then divides the corrected first moment by the square root of the corrected second moment plus epsilon. | Two doubles, plus two beta powers per tensor |

The learning rate and Adam epsilon must be finite and positive. Momentum and the Adam beta values must be in `[0, 1)`. Passing a tensor with gradient tracking disabled or an invalid option throws `std::invalid_argument`.

- `optimizer.zeroGrad()` clears the registered tensors' stored gradients and preserves optimizer history.
- `optimizer.step()` applies the stored gradients to the registered tensors in place, outside the autograd graph. The gradients remain available for inspection and can accumulate across multiple backward passes before a step.
- A parameter with no stored gradient is skipped. After a gradient has been stored, a zero gradient still counts as an update, so existing momentum or Adam history can continue to move that parameter.

Use `zeroGrad()`, run the forward pass and `backward()`, then call `step()`. See the [training tutorial](tutorials/04-training.md) for a complete example.
