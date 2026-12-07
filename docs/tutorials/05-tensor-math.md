# Differentiate tensor math

[Tutorials](index.md) · [Previous lesson](04-training.md) · [Next lesson](06-batching.md)

Differentiate fractional powers, exponentials, and logarithms, then compute the signed angle of four coordinate pairs with `atan2(y, x)`. In the angle example, each row supplies a y coordinate and each column supplies an x coordinate.

| Tensor | Shape | Values |
| --- | --- | --- |
| `y` | `{2, 1}` | `3, -3` |
| `x` | `{1, 2}` | `4, -4` |
| Angles and weights | `{2, 2}` | Each angle corresponds to one pair of coordinates. |

![The coordinate pairs at x equals plus or minus 4 and y equals plus or minus 3 give signed angles in all four quadrants.](../diagrams/tensor-atan2.svg)

## Run the forward and backward passes

```cpp
#include <iomanip>
#include <iostream>

#include "rash/rash.hpp"

void printValues(const char* label, const rash::TensorMeta& tensor) {
    std::cout << label;
    for (double value : tensor.rawData) {
        std::cout << ' ' << value;
    }
    std::cout << '\n';
}

int main() {
    std::cout << std::fixed << std::setprecision(4);

    rash::Tensor input(4.0, true, "input");
    auto expression = input.pow(0.5) + input.log();
    expression.backward();
    printValues("expression", expression.fetchData());
    printValues("input gradient", input.fetchGrad());

    rash::Tensor exponent(3.0, true, "exponent");
    auto roundTrip = exponent.exp2().log2();
    roundTrip.backward();
    printValues("base-2 round trip", roundTrip.fetchData());
    printValues("base-2 gradient", exponent.fetchGrad());

    rash::Tensor decimal(100.0, true, "decimal");
    auto decades = decimal.log10();
    decades.backward();
    printValues("base-10 logarithm", decades.fetchData());
    printValues("base-10 gradient", decimal.fetchGrad());

    rash::Tensor increment(1e-20, true, "increment");
    auto nearZero = increment.expm1();
    nearZero.backward();
    std::cout << std::scientific;
    printValues("expm1 near zero", nearZero.fetchData());
    printValues("expm1 gradient", increment.fetchGrad());
    std::cout << std::fixed;

    rash::Tensor y({3, -3}, {2, 1}, true, "y");
    rash::Tensor x({4, -4}, {1, 2}, true, "x");
    const rash::Tensor weights({1, 2, 4, 8}, {2, 2}, false, "weights");

    auto angles = rash::Tensor::atan2(y, x);
    auto weightedAngles = angles * weights;
    weightedAngles.backward();
    printValues("angles in radians", angles.fetchData());
    printValues("y gradients", y.fetchGrad());
    printValues("x gradients", x.fetchGrad());
}
```

### Expected output

```text
expression 3.3863
input gradient 0.5000
base-2 round trip 3.0000
base-2 gradient 1.0000
base-10 logarithm 2.0000
base-10 gradient 0.0043
expm1 near zero 1.0000e-20
expm1 gradient 1.0000e+00
angles in radians 0.6435 2.4981 -0.6435 -2.4981
y gradients -0.1600 -0.6400
x gradients 0.3600 0.7200
```

At input `4`, the fractional power and logarithm each contribute `0.25` to the derivative. Try replacing `input.pow(0.5)` with `input.sqrt()` to get the same value and gradient here.

The base-2 round trip computes 2³ and then takes its base-2 logarithm. Since the functions are inverses, the input gradient is 1. `log10(100)` gives 2 and its gradient is `1 / (100 × ln(10))`. Use `expm1()` for small increments such as `1e-20`, where calculating `exp(x) - 1` directly rounds to zero in double precision.

For the angles, `backward()` seeds each weighted output with one, so the gradient is for the weighted sum of angles. The first y coordinate appears in two pairs. Its gradient is `1 × (4/25) + 2 × (-4/25) = -0.16`. Backward sums over the expanded columns for `y` and over the expanded rows for `x`, so each gradient has the same shape as its input.

## Read the function curves

A power and a square root have different real domains. The logarithm bases share a zero at 1, and `log1p` shifts the logarithm’s boundary to −1. The slopes of these curves give the local derivatives that backward uses for each element.

![Power, square root, exponential, and logarithm curves. The logarithm bases cross zero at one and log1p crosses zero at the origin.](../diagrams/tensor-power-exp-log.svg)

Sine and cosine are periodic. Tangent has branches between its poles. The real inverse sine and inverse cosine curves stop at −1 and 1, while inverse tangent continues on both sides.

![Curves for sine, cosine, tangent, the three inverse trigonometric functions, and hyperbolic sine and cosine.](../diagrams/tensor-trig.svg)

[Build this example](index.md#build-and-run-a-lesson) · [Unary math](../api/math.md#unary-math) · [Two-argument arctangent](../api/math.md#two-argument-arctangent)
