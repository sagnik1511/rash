# Tensors and layout

[API reference](../api.md) · [Quickstart](../quickstart.md)

## Tensor

A `Tensor` is a shared handle. Copies refer to the same value, gradient, and backward node.

Include `rash/tensor.hpp` for `Tensor` or `rash/tensorMeta.hpp` for owning host values. Tensor programs link a CBLAS provider such as OpenBLAS. See [arithmetic and matrix multiplication](math.md#broadcasting-and-matrix-multiplication) and [unary math](math.md#unary-math) for the operations shared by these types. See [device placement](devices.md) for explicit CUDA transfers.

```cpp
rash::Tensor x({1.0, 2.0, 3.0}, {3}, true, "x");
auto squared = x * x;
squared.backward();

auto values = squared.fetchData();  // shape {3}, values {1, 4, 9}
auto grad = x.fetchGrad();          // shape {3}, values {2, 4, 6}
```

### `Tensor constructors`

**Parameters** `shape` holds nonnegative dimensions. The product must fit RASH’s integer indexing range. A data vector must contain that many row-major values. `requiresGrad` enables gradient tracking, and `tag` is a label.

**Returns** A `Tensor` handle. The shape-only constructor fills with zeros. A scalar has shape `{1}`.

```cpp
rash::Tensor zeros({2, 3}, true);
rash::Tensor scalar(2.0, false, "scalar");
rash::Tensor packed({1.0, 2.0}, {2}, true, "packed");
rash::Tensor copied(packed.detach(), false, "copied");
```

### `Tensor::rand(shape, requiresGrad = false, tensorTag = "")`

**Parameters** A shape, optional gradient tracking flag, and optional label.

**Returns** A new tensor filled with uniform values in `[0, 1)`.

```cpp
auto draws = rash::Tensor::rand({2, 3}, true, "draws");
```

### `shape(), size(axis), fetchData(), fetchGrad()`

**Parameters** `axis` selects one dimension. Negative axes count from the end. The other calls take no arguments.

**Returns** `shape()` returns a copied shape vector. `size()` returns an axis length. `fetchData()` and `fetchGrad()` return owning `TensorMeta` snapshots. An unaccumulated gradient reads as zeros.

```cpp
rash::Tensor x({1.0, 2.0}, {1, 2}, true, "x");
auto shape = x.shape();          // {1, 2}
int columns = x.size(-1);        // 2
auto values = x.fetchData();
auto gradient = x.fetchGrad();   // {0, 0} before backward
```

### `backward(), zeroGrad(), applyGradient(learningRate)`

**Parameters** `backward()` and `zeroGrad()` take no arguments. `learningRate` scales the stored gradient.

**Returns** All return `void`. Backward consumes the graph and seeds each root element with one. `zeroGrad()` clears the stored gradient. `applyGradient()` subtracts its scaled value in place and preserves it for inspection. An absent gradient gives no update.

```cpp
rash::Tensor weight(2.0, true, "weight");
weight.zeroGrad();
(weight * weight).backward();  // gradient 4
weight.applyGradient(0.1);     // value 1.6
```

### `updateData(values), updateGrad(gradient)`

**Parameters** An owning `TensorMeta` with the tensor’s exact shape. Use a tracking tensor to update its gradient.

**Returns** Both return `void`. The shared handles keep their identity. `updateData()` replaces values and `updateGrad()` stores the supplied gradient.

```cpp
rash::Tensor x(1.0, true, "x");
x.updateData(rash::TensorMeta(2.0));
x.updateGrad(rash::TensorMeta(3.0));
```

The [gradient contract](../architecture.md#gradient-contract) explains the all-ones seed, shared branches, and operand lifetimes. Use `fetchData().sum()` for a reporting-only reduction. [Broadcast and matrix multiplication diagrams](../tutorials/01-tensors.md#see-the-broadcast-and-matrix-multiply)

### Slicing and axis order

`Tensor` and `TensorMeta` support the same slicing and permutation syntax.

#### `slice(axis, start, stop, step = 1), slice(ranges)`

**Parameters** `start` is inclusive and `stop` exclusive. Use `std::nullopt` for an open bound. Negative axes and indices count from the end, and bounds are clipped. Negative steps walk backwards. Zero step is invalid. The range-list overload starts at axis zero and defaults omitted axes to the whole axis.

**Returns** An owning value with the same rank. `Tensor` backward scatters gradients into the source positions.

```cpp
rash::TensorMeta matrix({1, 2, 3, 4, 5, 6}, {2, 3});
auto tail = matrix.slice(-1, 1, std::nullopt);  // {2, 3, 5, 6}, shape {2, 2}
auto crop = matrix.slice({{}, {0, 2}});        // {1, 2, 4, 5}
```

#### `permute(order), T(), TensorMeta::transpose(dim1 = -1, dim2 = -2)`

**Parameters** `order` lists each original axis exactly once. Negative axes count from the end. `T()` reverses all axes. `transpose()` swaps two axes, defaulting to the last two.

**Returns** An owning result with the new axis order. `Tensor` backward applies the inverse permutation.

```cpp
rash::Tensor x({2, 3, 4, 5});
auto nhwc = x.permute({0, 2, 3, 1});     // {2, 4, 5, 3}
auto reversed = x.T();                   // {5, 4, 3, 2}
auto swapped = x.detach().transpose();   // {2, 3, 5, 4}
```

#### `reshape(shape)`

**Parameters** `shape` supplies explicit nonnegative dimensions with the same element count. An empty shape represents one scalar element.

**Returns** An owning result with the same row-major values. `Tensor` backward restores the input shape.

```cpp
rash::Tensor x({2, 3}, true);
auto flat = x.reshape({6});
auto metadata = x.detach().reshape({3, 2});
```

[See slicing and permutation in forward and backward](../tutorials/01-tensors.md#slice-and-reorder-axes)

### Initialization

Construct a tensor with a shape, then call `init()` to choose its values.

#### `init(mode), init(mode, engine)`

**Parameters** Select `"uniform"` or `"random"` for uniform values on `[0, 1)`, `"normal"` for a standard normal, or `"skewed"` for a positive log-normal. Supply an optional random engine by reference.

**Returns** `Tensor::init()` returns a `Tensor&` to the refilled tensor and clears its stored gradient. `TensorMeta::init()` returns `void`.

```cpp
rash::Tensor weights({4, 5}, true);
weights.init("uniform");
std::mt19937 rng(42);
weights.init("normal", rng);
rash::TensorMeta metadata({4, 5});
metadata.init("skewed", rng);
```

Supply a C++ random engine such as `std::mt19937`, `std::mt19937_64`, or `std::minstd_rand` to choose the algorithm. The engine advances in place. A seed reproduces values with the same standard library, engine, mode, and draw sequence. Calls without an engine use a thread-local `std::mt19937` seeded once from `std::random_device`.

`init()` preserves the tensor's shape and storage, updates its aliases, and clears any stored gradient. Use it before constructing a forward graph with those values. Unknown mode names throw `std::invalid_argument`. For custom distribution parameters or other distributions, use `TensorMeta::fillRandomData(engine, distribution)`.

[Try seeded initialization](../tutorials/01-tensors.md#repeat-an-initialization)

## TensorMeta

`TensorMeta` owns a shape and contiguous row-major doubles. It is also the return type for data and gradient snapshots. When writing directly to `rawData`, preserve the number of values implied by the shape.

### `TensorMeta constructors`

**Parameters** Pass a scalar, a shape vector, or row-major data with its shape. Dimensions must be nonnegative and the data count must match their product.

**Returns** Owning contiguous `double` values. The shape-only form fills with zeros.

```cpp
rash::TensorMeta scalar(2.0);
rash::TensorMeta zeros(std::vector<int>{2, 3});
rash::TensorMeta values({1, 2, 3, 4}, {2, 2});
```

### `shape(), ndim(), size(axis), rawData`

**Parameters** `axis` selects a dimension and accepts negative indices. The other methods take no arguments and `rawData` is a field.

**Returns** The shape and rank, a dimension length, or the vector of owning doubles. Keep the vector length consistent with the shape.

```cpp
rash::TensorMeta values({1, 2, 3, 4}, {2, 2});
auto dimensions = values.shape();  // {2, 2}
int rank = values.ndim();           // 2
int columns = values.size(-1);     // 2
double first = values.rawData[0];  // 1
```

### `fillRandomData(engine, distribution)`

**Parameters** Pass a standard random engine and a distribution object. For named distributions, use [initialization](#initialization).

**Returns** `void`. The call refills the existing metadata.

```cpp
rash::TensorMeta values(std::vector<int>{2});
std::mt19937 rng(42);
values.fillRandomData(rng, std::uniform_real_distribution<double>(-1.0, 1.0));
```

`TensorMeta` arithmetic takes place outside the differentiation graph. Layout transformations return owning values. Reductions default to all axes and drop reduced dimensions unless `keepDims` is true. Negative axes count from the end. An all-axis reduction without `keepDims` uses scalar shape `{1}`. [Visual guide to reductions and singleton axes](../tutorials/01-tensors.md#reduce-and-keep-an-axis)

### `sum(), mean(), min(), max()`

**Parameters** `dims = {}` selects all dimensions by default. Negative axes count from the end. `keepDims = false` removes reduced axes. Set it to true to keep them at length one.

**Returns** An owning `TensorMeta`. All-axis reduction without `keepDims` has shape `{1}`.

```cpp
rash::TensorMeta values({1, 2, 3, 4, 5, 6}, {2, 3});
auto sums = values.sum({1}, true);     // {6, 15}, shape {2, 1}
auto means = values.mean();           // {3.5}
auto smallest = values.min();         // {1}
auto largest = values.max();          // {6}
```

### `squeeze(dim = 0), unsqueeze(dim = 0)`

**Parameters** `squeeze()` accepts an axis or a vector of axes and removes selected axes of length one. `unsqueeze()` takes the insertion axis. Negative axes count from the end.

**Returns** Owning metadata with the revised rank.

```cpp
rash::TensorMeta values({1, 2}, {1, 2});
auto flat = values.squeeze(0);       // {2}
auto column = flat.unsqueeze(-1);   // {2, 1}
```

```cpp
rash::TensorMeta values({1, 2, 3, 4, 5, 6}, {2, 3});
auto rowSums = values.sum({1}, true);  // shape {2, 1}, values {6, 15}
auto average = values.mean();         // shape {1}, value 3.5
```

