# Tensor math and activations

[API reference](../api.md) · [Quickstart](../quickstart.md)

## Broadcasting and matrix multiplication

Include `rash/tensor.hpp` for differentiable operations. Use the [device reference](devices.md) for CUDA-supported operations. This page's examples use CPU tensors.

| Operation | Parameters and constraints | Result |
| --- | --- | --- |
| `a + b`, `a - b`, `a * b`, `a / b` | Align shapes from the right. Each pair of dimensions must match or one dimension must be 1. | A tensor with the broadcast shape. Backward sums gradients over axes that were expanded. |
| `a > b`, `a >= b`, `a < b`, `a <= b` | Same broadcasting rules. | A tensor of numeric zeroes and ones with gradient tracking disabled. |
| `Tensor::matmul(a, b)` | The inner matrix dimensions must match. Leading batch dimensions must broadcast. Vectors are promoted to a row or column for multiplication. | Vectors × vectors give shape `{1}`. Matrix × matrix gives `{..., rows, columns}`. Dimensions added for a vector operand are removed from the result. |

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

| API | Parameters and domain | Forward value | Local derivative |
| --- | --- | --- | --- |
| `x.exp()` | Real input | e raised to x | e raised to x |
| `x.exp2()` | Real input | 2 raised to x | ln(2) × exp2(x) |
| `x.expm1()` | Real input | e raised to x minus 1, computed accurately near zero | exp(x) |
| `x.pow(n)` | `n` is a scalar `double`. Negative bases require integer exponents for real results. | x raised to the scalar exponent `n` | n × x raised to n − 1. A zero exponent gives zero gradient. |
| `x.sqrt()` | `x >= 0` | Square root | 1 / (2 × sqrt(x)) |
| `x.log()` | `x > 0` for a finite real value | Natural logarithm | 1 / x |
| `x.log2()` | `x > 0` for a finite real value | Base-2 logarithm | 1 / (x × ln(2)) |
| `x.log10()` | `x > 0` for a finite real value | Base-10 logarithm | 1 / (x × ln(10)) |
| `x.log1p()` | `x > -1` for a finite real value | Natural logarithm of 1 + x, computed accurately near zero | 1 / (1 + x) |
| `x.sin()` | Angle in radians | Sine | cos(x) |
| `x.cos()` | Angle in radians | Cosine | −sin(x) |
| `x.tan()` | Angle in radians, away from poles | Tangent | 1 + tan(x)² |
| `x.asin()` | `x` in `[-1, 1]` | Arcsine | 1 / sqrt(1 − x²) |
| `x.acos()` | `x` in `[-1, 1]` | Arccosine | −1 / sqrt(1 − x²) |
| `x.atan()` | Real input | Arctangent | 1 / (1 + x²) |
| `x.sinh()` | Real input | Hyperbolic sine | cosh(x) |
| `x.cosh()` | Real input | Hyperbolic cosine | sinh(x) |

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

See the [tensor math tutorial](../tutorials/05-tensor-math.md) for a full example with broadcasting and weighted gradients.

[Signed angles in four quadrants](../tutorials/05-tensor-math.md)

## Activations

Include `rash/nn/activations/activation.hpp` for the activation family, or use the `rash/nn.hpp` umbrella for all neural network components. Activation objects are callable with a `Tensor`. Each returns a tensor of the same shape and participates in backward when its input requires gradients. [Activation curves and row-wise Softmax](../tutorials/03-activations.md)

The activation call takes one initialized tensor. LeakyReLU uses the supplied `negativeSlope` on the negative side. Choose a finite, nonnegative slope for the usual activation behavior. `axis` in Softmax identifies one dimension to normalize, so a batch of logits with shape `{N, C}` gives `N` separate class distributions when `axis = -1`.

| Activation | Behavior |
| --- | --- |
| `rash::nn::ReLU{}` | Keeps positive inputs and maps negative inputs to zero. Backward uses a compact mask. |
| `rash::nn::LeakyReLU{negativeSlope}` | Uses the specified slope on the negative side and in backward at zero. The default slope is `0.01`. |
| `rash::nn::Sigmoid{}` | Applies the logistic function elementwise, producing values between 0 and 1. |
| `rash::nn::Tanh{}` | Applies the hyperbolic tangent elementwise, producing values between −1 and 1. |
| `rash::nn::Softmax{axis}` | Converts finite logits into probabilities that sum to 1 along the selected axis. The default axis is `-1` (last). Negative axes count from the end. An axis outside the input rank throws `std::out_of_range`. |

```cpp
rash::Tensor logits({1.0, 2.0, 3.0}, {3}, false, "logits");
auto probabilities = rash::nn::Softmax{}(logits);
```

Sigmoid and Softmax avoid exponentiating large positive inputs. Softmax subtracts the largest logit of each slice and computes the coupled backward gradient without allocating a Jacobian matrix.
