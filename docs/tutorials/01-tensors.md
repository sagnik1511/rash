# Tensors and shapes

[Tutorials](index.md) · [Next lesson](02-autograd.md)

Start with `TensorMeta` to work directly with values and shapes. It stores values in row-major order, so a `{2, 3}` matrix has two rows of three consecutive values.

## Broadcast a bias and multiply matrices

The bias has shape `{3}`. Addition aligns it with the trailing axis and adds the same three values to each row. Matrix multiplication uses the original `{2, 3}` matrix and a `{3, 2}` matrix. Their inner dimensions match, giving an output of shape `{2, 2}`.

```cpp
#include <iostream>

#include "rash/rash.hpp"

void printMatrix(const char* name, const rash::TensorMeta& matrix) {
    const auto shape = matrix.shape();
    std::cout << name << " [" << shape[0] << ", " << shape[1] << "]";
    for (double value : matrix.rawData) {
        std::cout << ' ' << value;
    }
    std::cout << '\n';
}

int main() {
    const rash::TensorMeta inputs({1, 2, 3, 4, 5, 6}, {2, 3});
    const rash::TensorMeta bias({10, 20, 30}, {3});
    const rash::TensorMeta weights({1, 2, 3, 4, 5, 6}, {3, 2});

    printMatrix("biased", inputs + bias);
    printMatrix("product", rash::TensorMeta::matmul(inputs, weights));
}
```

### Expected output

```text
biased [2, 3] 11 22 33 14 25 36
product [2, 2] 22 28 49 64
```

The first multiplication result is the dot product of `[1, 2, 3]` and the first weight column `[1, 3, 5]`, giving `1 + 6 + 15 = 22`. For axis alignment and batched shapes, see [storage and shape](../architecture.md#storage-and-shape).

[Build this example](index.md#build-and-run-a-lesson) · [Continue to autograd](02-autograd.md)
