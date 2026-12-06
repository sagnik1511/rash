# Following gradients

[Tutorials](index.md) · [Previous lesson](01-tensors.md) · [Next lesson](03-activations.md)

Use `Tensor` and set `requiresGrad` to `true` on a value when you need its gradient. Here two expressions share the intermediate `s = x + x`. Backward adds the contributions from both expressions before propagating through `s`.

![Two branches each send one gradient contribution to s. Both uses of x receive the accumulated gradient from s.](../diagrams/backward.svg)

## Backpropagate through a shared tensor

```cpp
#include <iostream>

#include "rash/rash.hpp"

int main() {
    rash::Tensor x(3.0, true, "x");
    rash::Tensor a(1.0, false, "a");
    rash::Tensor b(2.0, false, "b");

    auto s = x + x;
    auto loss = (s + a) + (s + b);
    loss.backward();

    std::cout << "loss " << static_cast<double>(loss.fetchData()) << '\n';
    std::cout << "shared gradient " << static_cast<double>(x.fetchGrad()) << '\n';

    x.zeroGrad();
    auto square = x.pow(2);
    square.backward();
    std::cout << "square gradient " << static_cast<double>(x.fetchGrad()) << '\n';
}
```

### Expected output

```text
loss 15
shared gradient 4
square gradient 6
```

The first gradient is 4 because the loss uses four copies of `x` through the two uses of `s`. The second gradient is `2 * x = 6` at `x = 3`. Resetting `x`'s gradient before the square keeps the two runs separate. Each backward pass consumes its recorded graph, so the second pass builds a new expression.

[Build this example](index.md#build-and-run-a-lesson) · [Continue to activations](03-activations.md)
