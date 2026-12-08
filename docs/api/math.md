# Tensor math and activations

[API reference](../api.md) · [Quickstart](../quickstart.md)

## Broadcasting and matrix multiplication

Include `rash/tensor.hpp` for differentiable operations. Use the [device reference](devices.md) for CUDA-supported operations. This page's examples use CPU tensors.

### `operator+, operator-, operator*, operator/`

**Parameters** `a` and `b` are tensors. Align shapes from the right. Each pair of dimensions must match or one must be 1.

**Returns** A broadcast-shaped tensor. Backward sums gradients over expanded axes.

```cpp
rash::Tensor a({1, 2, 3, 4}, {2, 2}, true, "a");
rash::Tensor b({1, 2}, {2}, false, "b");
auto add = a + b;  // {2, 4, 4, 6}
auto sub = a - b;  // {0, 0, 2, 2}
auto mul = a * b;  // {1, 4, 3, 8}
auto div = a / b;  // {1, 1, 3, 2}
```

### `operator- (unary)`

**Parameters** `x` is the input tensor.

**Returns** A tensor of the same shape with every sign flipped. Backward negates the incoming gradient.

```cpp
auto negated = -rash::Tensor(2.0, true, "x");  // -2
```

### `operator>, operator>=, operator<, operator<=`

**Parameters** `a` and `b` follow the arithmetic broadcasting rules.

**Returns** A tensor of numeric zeroes and ones with gradient tracking disabled.

```cpp
rash::Tensor a(2.0, false, "a");
rash::Tensor b(3.0, false, "b");
auto gt = a > b;   // 0
auto ge = a >= b;  // 0
auto lt = a < b;   // 1
auto le = a <= b;  // 1
```

### `Tensor::matmul / TensorMeta::matmul`

**Parameters** `a` and `b` have matching inner matrix dimensions and broadcast-compatible batch dimensions. A left vector is promoted to a row and a right vector to a column.

**Returns** A `Tensor` or `TensorMeta`. Two vectors give shape `{1}`. For matrices the last two axes are rows and columns. Axes added for a vector are removed.

```cpp
rash::Tensor a({1, 2, 3, 4}, {2, 2}, true, "a");
rash::Tensor b({1, -1}, {2}, false, "b");
auto projected = rash::Tensor::matmul(a, b);  // {-1, -1}, shape {2}
auto host = rash::TensorMeta::matmul(a.detach(), b.detach());
```

```cpp
rash::Tensor values({1, 2, 3, 4}, {2, 2}, true, "values");
rash::Tensor bias({10, 20}, {2}, true, "bias");
auto shifted = values + bias;      // shape {2, 2}, values {11, 22, 13, 24}
shifted.backward();                // bias gradient {2, 2}

rash::Tensor direction({1, -1}, {2}, false, "direction");
auto projected = rash::Tensor::matmul(values, direction);
                                  // shape {2}, values {-1, -1}
```

[Broadcast and matrix multiplication diagrams](../tutorials/01-tensors.md#see-the-broadcast-and-matrix-multiply)

## Unary math

These methods operate on each element, preserve the input shape, and support backward on trainable tensors. Sine, cosine, and tangent take radians. Inverse trigonometric functions return radians. [Unary function curves and domains](../tutorials/05-tensor-math.md#read-the-function-curves)

### `x.exp()`

**Parameters** Any real element.

**Returns** e raised to x. The local derivative is exp(x).

```cpp
rash::Tensor x(1.0, true, "x");
auto y = x.exp();
auto host = rash::TensorMeta::exp(x.detach());
```

### `x.exp2()`

**Parameters** Any real element.

**Returns** 2 raised to x. The local derivative is ln(2) × exp2(x).

```cpp
rash::Tensor x(3.0, true, "x");
auto y = x.exp2();
auto host = rash::TensorMeta::exp2(x.detach());
```

### `x.expm1()`

**Parameters** Any real element.

**Returns** e raised to x minus one, computed accurately near zero. The local derivative is exp(x).

```cpp
rash::Tensor x(0.001, true, "x");
auto y = x.expm1();
auto host = rash::TensorMeta::expm1(x.detach());
```

### `x.pow(n)`

**Parameters** `n` is a scalar `double`. For negative bases, integer exponents produce real results.

**Returns** x raised to `n`. The local derivative is n × x raised to n − 1, with zero gradient for n = 0.

```cpp
rash::Tensor x(4.0, true, "x");
auto y = x.pow(0.5);
auto host = rash::TensorMeta::pow(x.detach(), 0.5);
```

### `x.sqrt()`

**Parameters** Input elements must be nonnegative for real results.

**Returns** The nonnegative square root. The local derivative is 1 / (2 × sqrt(x)).

```cpp
rash::Tensor x(4.0, true, "x");
auto y = x.sqrt();
auto host = rash::TensorMeta::sqrt(x.detach());
```

### `x.log()`

**Parameters** Positive input elements give finite real results.

**Returns** The natural logarithm. The local derivative is 1 / x.

```cpp
rash::Tensor x(2.0, true, "x");
auto y = x.log();
auto host = rash::TensorMeta::log(x.detach());
```

### `x.log2()`

**Parameters** Positive input elements give finite real results.

**Returns** The base-2 logarithm. The local derivative is 1 / (x × ln(2)).

```cpp
rash::Tensor x(8.0, true, "x");
auto y = x.log2();
auto host = rash::TensorMeta::log2(x.detach());
```

### `x.log10()`

**Parameters** Positive input elements give finite real results.

**Returns** The base-10 logarithm. The local derivative is 1 / (x × ln(10)).

```cpp
rash::Tensor x(100.0, true, "x");
auto y = x.log10();
auto host = rash::TensorMeta::log10(x.detach());
```

### `x.log1p()`

**Parameters** Input elements greater than −1 give finite real results.

**Returns** ln(1 + x), computed accurately near zero. The local derivative is 1 / (1 + x).

```cpp
rash::Tensor x(0.001, true, "x");
auto y = x.log1p();
auto host = rash::TensorMeta::log1p(x.detach());
```

### `x.sin()`

**Parameters** Angles in radians.

**Returns** The sine. The local derivative is cos(x).

```cpp
rash::Tensor x(0.0, true, "x");
auto y = x.sin();
auto host = rash::TensorMeta::sin(x.detach());
```

### `x.cos()`

**Parameters** Angles in radians.

**Returns** The cosine. The local derivative is −sin(x).

```cpp
rash::Tensor x(0.0, true, "x");
auto y = x.cos();
auto host = rash::TensorMeta::cos(x.detach());
```

### `x.tan()`

**Parameters** Angles in radians, away from poles.

**Returns** The tangent. The local derivative is 1 + tan(x)².

```cpp
rash::Tensor x(0.5, true, "x");
auto y = x.tan();
auto host = rash::TensorMeta::tan(x.detach());
```

### `x.asin()`

**Parameters** Input elements in `[-1, 1]`.

**Returns** The arcsine in radians. The local derivative is 1 / sqrt(1 − x²).

```cpp
rash::Tensor x(0.5, true, "x");
auto y = x.asin();
auto host = rash::TensorMeta::asin(x.detach());
```

### `x.acos()`

**Parameters** Input elements in `[-1, 1]`.

**Returns** The arccosine in radians. The local derivative is −1 / sqrt(1 − x²).

```cpp
rash::Tensor x(0.5, true, "x");
auto y = x.acos();
auto host = rash::TensorMeta::acos(x.detach());
```

### `x.atan()`

**Parameters** Any real element.

**Returns** The arctangent in radians. The local derivative is 1 / (1 + x²).

```cpp
rash::Tensor x(1.0, true, "x");
auto y = x.atan();
auto host = rash::TensorMeta::atan(x.detach());
```

### `x.sinh()`

**Parameters** Any real element.

**Returns** The hyperbolic sine. The local derivative is cosh(x).

```cpp
rash::Tensor x(1.0, true, "x");
auto y = x.sinh();
auto host = rash::TensorMeta::sinh(x.detach());
```

### `x.cosh()`

**Parameters** Any real element.

**Returns** The hyperbolic cosine. The local derivative is sinh(x).

```cpp
rash::Tensor x(1.0, true, "x");
auto y = x.cosh();
auto host = rash::TensorMeta::cosh(x.detach());
```

### `TensorMeta::abs(x)`

**Parameters** `x` is an owning `TensorMeta`.

**Returns** An owning `TensorMeta` with elementwise magnitudes and the same shape.

```cpp
auto magnitude = rash::TensorMeta::abs(rash::TensorMeta(-3.0));  // 3
```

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

**Parameters** `y` and `x` supply the vertical and horizontal coordinates. Both operands must broadcast to a common shape.

**Returns** A tensor of signed angles in radians. For host values, use `TensorMeta::atan2(y, x)`.

`Tensor::atan2(y, x)` returns the signed angle of each coordinate pair in radians. The operands broadcast to a common shape, and backward sums contributions over the expanded axes. For finite coordinates away from the origin, backward uses the local formulas `x / (x² + y²)` for `y` and `-y / (x² + y²)` for `x`. On the negative x-axis, these formulas follow the local branch even though the forward angle wraps across ±π. Forward follows `std::atan2` at the origin and for nonfinite coordinates. The gradients for those coordinate pairs are NaN.

```cpp
#include <iostream>
#include "rash/rash.hpp"

int main() {
    rash::Tensor y(3.0, true, "y");
    rash::Tensor x(4.0, true, "x");
    auto angle = rash::Tensor::atan2(y, x);
    auto hostAngle = rash::TensorMeta::atan2(y.detach(), x.detach());
    angle.backward();
    std::cout << static_cast<double>(angle.fetchData()) << '\n';  // 0.643501
    std::cout << static_cast<double>(y.fetchGrad()) << '\n';      // 0.16
    std::cout << static_cast<double>(x.fetchGrad()) << '\n';      // -0.12
}
```

See the [tensor math tutorial](../tutorials/05-tensor-math.md) for a full example with broadcasting and weighted gradients.

[Signed angles in four quadrants](../tutorials/05-tensor-math.md)

## Activations

Include `rash/nn/activations/activation.hpp` for the activation family, or use the `rash/nn.hpp` umbrella for all neural network components. Activation objects are callable with a `Tensor`. Each returns a tensor of the same shape and participates in backward when its input requires gradients. [Activation curves and row-wise Softmax](../tutorials/03-activations.md)

The activation call takes one initialized tensor. LeakyReLU uses the supplied `negativeSlope` on the negative side. Choose a finite, nonnegative slope for the usual activation behavior. `axis` in Softmax identifies one dimension to normalize, so a batch of logits with shape `{N, C}` gives `N` separate class distributions when `axis = -1`.

### `ReLU`

**Parameters** The constructor takes no parameters. The call takes a tensor.

**Returns** Positive values pass through and nonpositive values become zero. Backward uses a mask.

```cpp
rash::Tensor x({-1.0, 0.0, 2.0}, {3}, true, "x");
auto y = rash::nn::ReLU{}(x);
```

### `LeakyReLU`

**Parameters** `negativeSlope` defaults to 0.01. Use a finite, nonnegative slope for the usual leaky behavior. The call takes a tensor.

**Returns** The input on the positive side and slope times the input on the negative side. Backward uses the supplied slope at zero.

```cpp
rash::Tensor x({-1.0, 0.0, 2.0}, {3}, true, "x");
auto y = rash::nn::LeakyReLU{0.1}(x);
```

### `Sigmoid`

**Parameters** The constructor takes no parameters. The call takes a tensor.

**Returns** Elementwise logistic values between zero and one.

```cpp
rash::Tensor x({-1.0, 0.0, 2.0}, {3}, true, "x");
auto y = rash::nn::Sigmoid{}(x);
```

### `Tanh`

**Parameters** The constructor takes no parameters. The call takes a tensor.

**Returns** Elementwise hyperbolic tangent values between −1 and 1.

```cpp
rash::Tensor x({-1.0, 0.0, 2.0}, {3}, true, "x");
auto y = rash::nn::Tanh{}(x);
```

### `Softmax`

**Parameters** `axis` defaults to −1. Negative axes count from the end. The call takes finite logits. An invalid axis raises `std::out_of_range`.

**Returns** Probabilities with the same shape that sum to one on each slice of the selected axis.

```cpp
rash::Tensor x({-1.0, 0.0, 2.0}, {3}, true, "x");
auto y = rash::nn::Softmax{-1}(x);
```

```cpp
rash::Tensor logits({1.0, 2.0, 3.0}, {3}, false, "logits");
auto probabilities = rash::nn::Softmax{}(logits);
```

Sigmoid and Softmax avoid exponentiating large positive inputs. Softmax subtracts the largest logit of each slice and computes the coupled backward gradient without allocating a Jacobian matrix.
