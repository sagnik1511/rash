# Tensors and shapes

[Tutorials](index.md) · [Next lesson](02-autograd.md)

Start with `TensorMeta` to work directly with values and shapes. It stores values in row-major order, so a `{2, 3}` matrix has two rows of three consecutive values.

## Broadcast a bias and multiply matrices

The bias has shape `{3}`. Addition aligns it with the trailing axis and adds the same three values to each row. Matrix multiplication uses the original `{2, 3}` matrix and a `{3, 2}` matrix. Their inner dimensions match, giving an output of shape `{2, 2}`.

```cpp
#include <iostream>
#include <random>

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

    rash::Tensor first({2, 3}, true);
    rash::Tensor second({2, 3}, true);
    std::mt19937 firstEngine(42);
    std::mt19937 secondEngine(42);
    first.init("normal", firstEngine);
    second.init("normal", secondEngine);
    std::cout << std::boolalpha
              << "matching initialization " << (first.fetchData().rawData == second.fetchData().rawData) << '\n';
}
```

### Expected output

```text
biased [2, 3] 11 22 33 14 25 36
product [2, 2] 22 28 49 64
matching initialization true
```

The first multiplication result is the dot product of `[1, 2, 3]` and the first weight column `[1, 3, 5]`, giving `1 + 6 + 15 = 22`. For axis alignment and batched shapes, see [storage and shape](../architecture.md#storage-and-shape).

## Repeat an initialization

`Tensor({2, 3}, true)` allocates a zero-filled, trainable tensor. `init("normal", engine)` fills those six values in place. The two engines start from the same seed, so both calls produce the same values in this program. Reusing one engine for both calls would draw successive samples from the same stream.

Try `init("uniform")` for values between 0 and 1, or `init("skewed")` for a positive, right-skewed distribution. See the [initialization API](../api.md#initialization) to choose an engine or supply your own distribution.

## Slice and reorder axes

This program selects every second column of a matrix and swaps the remaining axes. Backward sends a gradient of one to each selected input value.

```cpp
#include <iostream>

#include "rash/rash.hpp"

int main() {
    rash::Tensor input({1, 2, 3, 4, 5, 6}, {2, 3}, true, "input");
    auto selected = input.slice(-1, 0, 3, 2).permute({1, 0});
    std::cout << "selected";
    for (double value : selected.fetchData().rawData) std::cout << ' ' << value;
    std::cout << '\n';

    selected.backward();
    std::cout << "gradient";
    for (double value : input.fetchGrad().rawData) std::cout << ' ' << value;
    std::cout << '\n';
}
```

```text
selected 1 4 3 6
gradient 1 0 1 1 0 1
```

For an `N × C × H × W` batch, `images.slice({{}, {}, {top, bottom}, {left, right}})` crops height and width together. See the [full slicing API](../api.md#slicing-and-axis-order) for negative steps and open bounds.

[Build this example](index.md#build-and-run-a-lesson) · [Continue to autograd](02-autograd.md)
