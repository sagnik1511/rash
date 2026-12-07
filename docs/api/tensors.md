# Tensors and layout

[API reference](../api.md) · [Quickstart](../quickstart.md)

## Tensor

A `Tensor` is a shared handle. Copies refer to the same value, gradient, and backward node.

Include `rash/tensor.hpp` for `Tensor` or `rash/tensorMeta.hpp` for owning host values. Tensor programs link a CBLAS provider such as OpenBLAS. See [device placement](devices.md) for explicit CUDA transfers.

```cpp
rash::Tensor x({1.0, 2.0, 3.0}, {3}, true, "x");
auto squared = x * x;
squared.backward();

auto values = squared.fetchData();  // shape {3}, values {1, 4, 9}
auto grad = x.fetchGrad();          // shape {3}, values {2, 4, 6}
```

| Task | API | Behavior |
| --- | --- | --- |
| Construct a value | `Tensor(double, bool, std::string)`, `Tensor(TensorMeta, bool, std::string)`, or `Tensor(std::vector<double>, std::vector<int>, bool, std::string)` | The Boolean enables gradient tracking. The string labels the tensor. A scalar uses shape `{1}`. Dimensions must be nonnegative and fit the library’s `int` indexing range. |
| Initialize values | `Tensor(shape, requiresGrad = false)`, `tensor.init(mode)`, `tensor.init(mode, engine)` | Construct a zero-filled tensor and refill it in place. See [initialization](#initialization). |
| Create a random tensor | `Tensor::rand(shape, requiresGrad = false, tensorTag = "")` | Allocates a tensor and fills it with uniform values in `[0, 1)`. |
| Read shape or storage | `shape()`, `size(axis)`, `fetchData()`, `fetchGrad()` | `size(axis)` reads one axis length and accepts negative axes. Data and gradient reads return copies. Reading a gradient before accumulation returns a zero-filled snapshot. |
| Apply elementwise operations | Binary `+`, `-`, `*`, `/`, unary `-`, [unary math](math.md#unary-math), and [`atan2(y, x)`](math.md#two-argument-arctangent) | Binary arithmetic accepts broadcast-compatible tensor operands. These operations can record backward. |
| Compare values | `>`, `>=`, `<`, `<=` | Returns a tensor of numeric mask values with gradient tracking disabled. |
| Apply a matrix operation | `Tensor::matmul(left, right)`, `T()` | Matmul supports vectors, matrices, and batches. `T()` reverses axes and creates a new value. |
| Change layout | `slice(axis, start, stop, step = 1)`, `slice(ranges)`, `permute(order)`, `reshape(shape)` | Return a new contiguous tensor and record backward when enabled. See [slicing and axis order](#slicing-and-axis-order). |
| Train | `backward()`, `zeroGrad()`, `applyGradient(learningRate)`, `updateData(TensorMeta)` | Backward consumes the recorded graph and seeds each root element with one. Reset leaf gradients before the next step as needed. Update parameters after backward. Values passed to `updateData()` or `updateGrad()` must match the tensor shape. `applyGradient()` subtracts the scaled, stored gradient in place and leaves the gradient available for inspection. A tensor with no stored gradient stays unchanged. |

The [gradient contract](../architecture.md#gradient-contract) explains the all-ones seed, shared branches, and operand lifetimes. Use `fetchData().sum()` for a reporting-only reduction. [Broadcast and matrix multiplication diagrams](../tutorials/01-tensors.md#see-the-broadcast-and-matrix-multiply)

### Slicing and axis order

`Tensor` and `TensorMeta` support the same slicing and permutation syntax.

- `x.slice(axis, start, stop, step = 1)` selects a range on one axis. The start is included and the stop is excluded. Negative axes and indices count from the end. Bounds are clipped to the axis. A negative step walks backward, and zero throws `std::invalid_argument`. Use `std::nullopt` for either bound to extend to that edge in the direction of the step.
- `x.slice({{start, stop, step}, ...})` selects ranges on successive axes starting with axis zero. An empty range `{}` selects the whole axis, as do omitted trailing ranges. Slicing preserves the rank and keeps axes of length one or zero.
- `x.permute(order)` lists the original axis for each output axis. Each input axis must appear exactly once. Negative axes count from the end. For image batches, `x.permute({0, 2, 3, 1})` converts `N × C × H × W` to `N × H × W × C`.
- `x.reshape({rows, features})` keeps the elements in row-major order, returns owning storage, and restores the input shape in backward. Provide explicit nonnegative dimensions with the same element count. An empty shape represents a single scalar element.

These operations create owning results. For `Tensor`, slicing scatters gradients back into the selected input positions and permutation applies the inverse axis order in backward. `T()` reverses the order of all axes.

```cpp
rash::TensorMeta matrix({1, 2, 3, 4, 5, 6}, {2, 3});
auto tail = matrix.slice(-1, 1, std::nullopt);  // {2, 2}, values {2, 3, 5, 6}
auto transposed = tail.permute({1, 0});         // {2, 2}, values {2, 5, 3, 6}
auto flat = transposed.reshape({4});            // {4}, values {2, 5, 3, 6}
```

[See slicing and permutation in forward and backward](../tutorials/01-tensors.md#slice-and-reorder-axes)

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

[Try seeded initialization](../tutorials/01-tensors.md#repeat-an-initialization)

## TensorMeta

`TensorMeta` owns a shape and contiguous row-major doubles. It is also the return type for data and gradient snapshots. When writing directly to `rawData`, preserve the number of values implied by the shape.

| Task | API |
| --- | --- |
| Create storage | `TensorMeta(double)`, `TensorMeta(std::vector<int> shape)`, `TensorMeta(std::vector<double> data, std::vector<int> shape)` |
| Inspect layout | `shape()`, `ndim()`, `size(axis)`, `rawData` |
| Fill existing storage | `init(mode)`, `init(mode, engine)`, `fillRandomData(engine, distribution)` |
| Multiply matrices | `TensorMeta::matmul(left, right)` |
| Apply unary math | `TensorMeta::exp(x)`, `exp2(x)`, `expm1(x)`, `pow(x, n)`, `sqrt(x)`, `log(x)`, `log2(x)`, `log10(x)`, `log1p(x)`, `sin(x)`, `cos(x)`, `tan(x)`, `asin(x)`, `acos(x)`, `atan(x)`, `sinh(x)`, `cosh(x)`, `abs(x)` |
| Compute signed angles | `TensorMeta::atan2(y, x)` |
| Transform layout | `slice(axis, start, stop, step = 1)`, `slice(ranges)`, `permute(order)`, `reshape(shape)`, `transpose(dim1 = -1, dim2 = -2)`, `T()`, `squeeze(dim = 0)`, `unsqueeze(dim = 0)` |
| Reduce for reporting | `sum(dims, keepDims)`, `mean(dims, keepDims)`, `min(dims, keepDims)`, `max(dims, keepDims)` |

`TensorMeta` arithmetic takes place outside the differentiation graph. Layout transformations return owning values. Reductions default to all axes and drop reduced dimensions unless `keepDims` is true. Negative axes count from the end. An all-axis reduction without `keepDims` uses scalar shape `{1}`. [Visual guide to reductions and singleton axes](../tutorials/01-tensors.md#reduce-and-keep-an-axis)

| Operation | Parameters and constraints | Result |
| --- | --- | --- |
| `TensorMeta(data, shape)` | Row-major values and nonnegative dimensions. The value count equals the product of the dimensions. The shape must fit the library's integer indexing range. | Owning values. `TensorMeta(shape)` zero-initializes them. |
| `size(axis)`, `shape()`, `ndim()` | `axis` selects one dimension and can count from the end. | Axis length, copy of the shape vector, or rank. |
| `sum(dims = {}, keepDims = false)` and the other reductions | Axes select the reduced dimensions. An empty axis list selects all axes. | An owning `TensorMeta` with the selected axes removed or set to length one. |
| `squeeze(dim = 0)`, `unsqueeze(dim = 0)` | Squeeze removes the selected axis if its length is one. Unsqueeze selects where to insert a new length-one axis. Both accept negative axes. | Owning values with the requested rank change. |

```cpp
rash::TensorMeta values({1, 2, 3, 4, 5, 6}, {2, 3});
auto rowSums = values.sum({1}, true);  // shape {2, 1}, values {6, 15}
auto average = values.mean();         // shape {1}, value 3.5
```

