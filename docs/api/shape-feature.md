# Pooling, shape, and feature layers

[API reference](../api.md) · [Quickstart](../quickstart.md)

## Pooling

Include `rash/nn/pooling/pool2d.hpp`, `rash/nn.hpp`, or `rash/rash.hpp`. Both layers pool each channel independently and map `[N, C, H, W]` to `[N, C, outH, outW]`.

### `MaxPool2d(kernel, stride, padding)`

**Parameters** `kernel` and `stride` use positive integers or height-width pairs. Stride defaults to the kernel and padding defaults to zero. Each padding value is smaller than its kernel. Forward takes NCHW.

**Returns** NCHW maxima for each window. Backward routes to the first maximum in row-major order.

```cpp
rash::Tensor input({2, 3, 8, 8}, true);
auto pooled = rash::nn::MaxPool2d(2)(input);  // {2, 3, 4, 4}
```

### `AvgPool2d(kernel, stride, padding)`

**Parameters** Uses the same NCHW and window parameters as MaxPool2d.

**Returns** NCHW window averages. Padding is outside the average. Backward distributes gradients among the valid window elements.

```cpp
rash::Tensor input({2, 3, 8, 8}, true);
auto pooled = rash::nn::AvgPool2d(2, 2)(input);  // {2, 3, 4, 4}
```

Pass `(kernel)`, `(kernel, stride)`, or `(kernel, stride, padding)` to either constructor. Use integers for square settings or `{height, width}` pairs for each argument. Stride defaults to the kernel size and padding defaults to zero. Each spatial axis has size `floor((input + 2 * padding - kernel) / stride) + 1`. Kernel and stride must be positive, padding must be in `[0, kernel)`, and each spatial input must be positive with enough padded extent for one window.

```cpp
rash::Tensor images({2, 3, 8, 8}, true);
auto pooled = rash::nn::MaxPool2d(2)(images);       // shape {2, 3, 4, 4}
auto mean = rash::nn::AdaptiveAvgPool2d(1)(pooled); // shape {2, 3, 1, 1}
auto features = rash::nn::Flatten{}(mean);         // shape {2, 3}
```

Padding sets the boundaries of the window grid. Only values inside the original input can win the maximum or count toward the average. When windows overlap, backward adds their gradient contributions at shared positions. Both layers have no learnable parameters and follow the standard `train()` and `infer()` modes. See the [pooling example](../tutorials/08-layers.md#downsample-with-pooling).

## Adaptive pooling and shape layers

These layers have no parameters. They run in either network mode and propagate gradients during training.

### `AdaptiveAvgPool2d(outputSize)`

**Parameters** Include `rash/nn/pooling/adaptive_avg_pool2d.hpp`. Set a positive square size or height-width pair. Forward takes NCHW with positive spatial sizes.

**Returns** An NCHW tensor with exactly the requested output height and width.

```cpp
rash::Tensor input({2, 3, 8, 8});
auto pooled = rash::nn::AdaptiveAvgPool2d(1)(input);  // {2, 3, 1, 1}
```

### `Flatten(startDim = 1, endDim = -1)`

**Parameters** Include `rash/nn/shape/flatten.hpp`. Choose an inclusive axis range. Negative axes count from the end.

**Returns** A tensor with those axes replaced by their product. The default preserves the batch axis.

```cpp
rash::Tensor input({2, 3, 4});
auto features = rash::nn::Flatten{}(input);  // {2, 12}
```

### `Unflatten(dim, sizes)`

**Parameters** Include `rash/nn/shape/flatten.hpp`. Pick an axis and dimensions whose product matches that axis length.

**Returns** A tensor with the selected axis expanded into the supplied dimensions.

```cpp
rash::Tensor features({2, 12});
auto restored = rash::nn::Unflatten(-1, {3, 4})(features);  // {2, 3, 4}
```

### `Reshape(shape)`

**Parameters** Include `rash/nn/shape/reshape.hpp`. Give all target dimensions, with at most one `-1` to infer. The total element count must match.

**Returns** A tensor of the new shape with the same flat order. Backward restores the source shape.

```cpp
rash::Tensor input({2, 2, 2});
auto features = rash::nn::Reshape({-1, 4})(input);  // {2, 4}
```

### `Resize2d({height, width}, mode = Resize2d::Mode::Bilinear)`

**Parameters** Include `rash/nn/spatial/resize2d.hpp`. Set positive height and width and choose Nearest or Bilinear. Forward takes NCHW with positive spatial sizes.

**Returns** NCHW with unchanged batch and channel counts and the requested spatial dimensions.

```cpp
rash::Tensor input({2, 3, 8, 8});
auto resized = rash::nn::Resize2d({4, 6})(input);  // {2, 3, 4, 6}
```

Adaptive pooling takes positive input and output spatial dimensions. On each axis, bin `i` covers `[floor(i * input / output), ceil((i + 1) * input / output))`. Bins can overlap, so backward splits the incoming gradient across each bin and adds contributions at shared positions. An output size of 1 gives one spatial mean per channel. Flatten and Unflatten support negative axes and use differentiable reshape, preserving the flat element order.

An inferred `Reshape` dimension must be uniquely determined by the input element count and the other target dimensions. For example, `Reshape({-1, 4})` maps `[2, 2, 2]` to `[2, 4]`. A literal zero denotes an empty axis. The layer uses `Tensor::reshape` and restores the input shape during backward.

`Resize2d` supports positive input and output spatial sizes and preserves the batch and channel axes. It uses pixel-center coordinates and clamps them to the input edges. `Mode::Nearest` selects the closest input pixel, rounding ties toward the higher index. `Mode::Bilinear` interpolates adjacent pixels and distributes gradients using the same interpolation weights. Contributions to a shared input pixel add together.

```cpp
rash::Tensor maps({2, 3, 8, 8});
auto resized = rash::nn::Resize2d({4, 6})(maps);     // {2, 3, 4, 6}
auto flat = rash::nn::Reshape({-1, 72})(resized);    // {2, 72}
auto restored = rash::nn::Unflatten(-1, {3, 4, 6})(flat);
                                                   // {2, 3, 4, 6}
```

See the [resize and reshape example](../tutorials/08-layers.md#resize-feature-maps-and-reshape-tensors).

## Embedding and normalization

### `Embedding(vocabularySize, dimensions, paddingIndex = std::nullopt)`

**Parameters** Include `rash/nn/embedding/embedding.hpp`. Pass positive vocabulary size and width. Input IDs must be finite integers in range. An optional negative padding index counts from the end.

**Returns** A tensor with the embedding dimension appended. The padding row starts at zero and receives no lookup gradient. `weight()` takes no arguments and returns the shared table.

```cpp
rash::nn::Embedding embedding(10, 4, 0);
rash::Tensor tokens({1, 0, 2, 3}, {2, 2}, false, "tokens");
auto features = embedding(tokens);  // {2, 2, 4}
auto table = embedding.weight();    // {10, 4}
```

### `LayerNorm(normalizedShape, epsilon = 1e-5, affine = true)`

**Parameters** Include `rash/nn/normalization/layernorm.hpp`. Supply a positive trailing shape or an integer for the last axis. Epsilon must be finite and positive. Affine mode registers scale and bias.

**Returns** A tensor of the input shape, normalized over the configured trailing axes. With affine enabled, `weight()` and `bias()` take no arguments and return shared parameter handles.

```cpp
rash::nn::LayerNorm norm(4);
rash::Tensor input({2, 3, 4});
auto normalized = norm(input);  // {2, 3, 4}
auto scale = norm.weight();
auto bias = norm.bias();
```

### `GroupNorm(groups, channels, epsilon = 1e-5, affine = true)`

**Parameters** Include `rash/nn/normalization/groupnorm.hpp`. Use positive groups and channels with `channels % groups == 0`. Epsilon must be finite and positive. The input channel axis must equal `channels`.

**Returns** An input-shaped tensor normalized within each sample and channel group across its spatial axes. With affine enabled, `weight()` and `bias()` take no arguments and return shared per-channel parameters.

```cpp
rash::nn::GroupNorm norm(2, 4);
rash::Tensor input({2, 4, 8, 8});
auto normalized = norm(input);  // {2, 4, 8, 8}
auto scale = norm.weight();
auto bias = norm.bias();
```

Embedding takes finite, whole-number token IDs from 0 through `vocabularySize - 1`. It initializes the table from a standard normal distribution. The optional padding row starts at zero and receives zero lookup gradient. A negative constructor padding index counts from the end of the table. Backward sums repeated lookups into the same weight row. Token IDs are fixed data. Use `weight()` to read or replace the registered table.

Both normalization layers use population variance and the same statistics in training and inference. They register a scale initialized to one and a bias initialized to zero when affine parameters are enabled. LayerNorm has one pair per trailing feature position. GroupNorm has one pair per channel. Access them through `weight()` and `bias()` when affine parameters are enabled. Use the usual training order and update input and parameter values after backward.

Normalization epsilon must be finite and positive. The entire trailing shape must match for LayerNorm. GroupNorm checks that the channel axis equals its configured channel count. Both return a tensor with the input shape.

```cpp
rash::nn::Embedding embedding(10, 4, 0);      // token IDs 0–9, token 0 is padding
rash::Tensor tokens({1, 0, 2, 3}, {2, 2}, false, "tokens");
auto features = embedding(tokens);           // shape {2, 2, 4}, zero vector at padding
auto normalized = rash::nn::LayerNorm(4)(features);
                                             // shape {2, 2, 4}
```

See the [image and token feature examples](../tutorials/08-layers.md#build-image-and-token-features) for a complete program.
