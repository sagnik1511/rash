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

### See the broadcast and matrix multiply

The bias uses the same three values in both rows. If the addition is the root of a gradient-tracked graph, each output contributes one to its bias entry. The two rows therefore add to `{2, 2, 2}` in the bias gradient.

![A 2 by 3 matrix plus a three-element bias produces two rows. Backward adds the two row contributions for each bias element.](../diagrams/tensor-broadcast.svg)

Each output cell of matrix multiplication pairs one row of the left matrix with one column of the right matrix. The shared inner size is three.

![The first left row 1, 2, 3 and the first right column 1, 3, 5 produce 22 in the top-left output cell.](../diagrams/tensor-matmul.svg)

## Repeat an initialization

`Tensor({2, 3}, true)` allocates a zero-filled, trainable tensor. `init("normal", engine)` fills those six values in place. The two engines start from the same seed, so both calls produce the same values in this program. Reusing one engine for both calls would draw successive samples from the same stream.

Try `init("uniform")` for values between 0 and 1, or `init("skewed")` for a positive, right-skewed distribution. See the [initialization API](../api/tensors.md#initialization) to choose an engine or supply your own distribution.

![Uniform initialization spreads density evenly from zero to one. Normal initialization is centered at zero, and skewed initialization stays positive with a right tail.](../diagrams/tensor-initialization.svg)

## Reduce and keep an axis

Summing along axis 1 combines the three entries in each row. With `keepDims = true`, the result retains that axis at length one and can broadcast back across columns. `squeeze(1)` removes the singleton axis. `unsqueeze(1)` restores it.

![The two rows sum to 6 and 15. Keeping the axis produces shape 2 by 1, and squeezing produces a vector of length 2.](../diagrams/tensor-reduction.svg)

## Slice and reorder axes

This program selects every second column of a matrix and swaps the remaining axes. Backward sends a gradient of one to each selected input value.

![A step-two slice selects columns 0 and 2. Backward scatters ones into those input columns and leaves column 1 at zero.](../diagrams/tensor-slice.svg)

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

For an `N × C × H × W` batch, `images.slice({{}, {}, {top, bottom}, {left, right}})` crops height and width together. See the [full slicing API](../api/tensors.md#slicing-and-axis-order) for negative steps and open bounds.

### Track axes through a permutation

For an image batch, `permute({0, 2, 3, 1})` keeps the batch axis first and moves channels after height and width. Backward uses the inverse order `{0, 3, 1, 2}` to recover the input layout.

![NCHW becomes NHWC. Arrows follow N, C, H, and W from their original positions to their output positions.](../diagrams/tensor-permute.svg)

[Build this example](index.md#build-and-run-a-lesson) · [Continue to autograd](02-autograd.md)


### Reshape without reordering

Reshape changes the dimensions while preserving the order in storage. For a channel-first feature map, `features.reshape({batch, channels * height * width})` gives a separate row per image for a `Linear` layer. Gradients return in the original feature-map shape. All dimensions are explicit and the number of elements must match.

The example flattens one `[N, C, H, W]` feature map into a `[N, features]` input for a Linear layer. The weights make it easy to follow where the gradient values go.

```cpp
#include <iostream>

#include "rash/rash.hpp"

int main() {
    rash::Tensor features({1, 2, 3, 4}, {1, 1, 2, 2}, true, "features");
    const rash::Tensor weights({1, 2, 3, 4}, {1, 4}, false, "weights");

    const auto flat = features.reshape({1, 4});
    auto weighted = flat * weights;
    weighted.backward();

    const auto grad = features.fetchGrad();
    std::cout << "Flat shape";
    for (int axis : flat.shape()) std::cout << ' ' << axis;
    std::cout << "\nGradient shape";
    for (int axis : grad.shape()) std::cout << ' ' << axis;
    std::cout << "\nGradient values";
    for (double value : grad.rawData) std::cout << ' ' << value;
    std::cout << '\n';
}
```

```text
Flat shape 1 4
Gradient shape 1 1 2 2
Gradient values 1 2 3 4
```

Backward starts with ones at the weighted tensor, so each flattened element receives its corresponding weight. Reshape changes the gradient's shape back to `[1, 1, 2, 2]` in the same row-major order.
