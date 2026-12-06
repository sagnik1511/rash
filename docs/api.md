# API reference

[Quickstart](quickstart.md) · [Architecture](architecture.md)

Include `rash/rash.hpp` for the public types in the `rash` namespace. Programs link a CBLAS library such as OpenBLAS.

## Tensor

A `Tensor` is a shared handle. Copies refer to the same value, gradient, and backward node.

| Task | API | Behavior |
| --- | --- | --- |
| Construct a value | `Tensor(double, bool, std::string)`, `Tensor(TensorMeta, bool, std::string)`, or `Tensor(std::vector<double>, std::vector<int>, bool, std::string)` | The Boolean enables gradient tracking. The string labels the tensor. A scalar uses shape `{1}`. Dimensions must be nonnegative and fit the library’s `int` indexing range. |
| Initialize values | `Tensor(shape, requiresGrad = false)`, `tensor.init(mode)`, `tensor.init(mode, engine)` | Construct a zero-filled tensor and refill it in place. See [initialization](#initialization). |
| Create a random tensor | `Tensor::rand(shape, requiresGrad = false, tensorTag = "")` | Allocates a tensor and fills it with uniform values in `[0, 1)`. |
| Read shape or storage | `shape()`, `fetchData()`, `fetchGrad()` | Data and gradient reads return copies. Reading a gradient before accumulation returns a zero-filled snapshot. |
| Apply elementwise operations | Binary `+`, `-`, `*`, `/`, unary `-`, [unary math](#unary-math), and [`atan2(y, x)`](#two-argument-arctangent) | Binary arithmetic accepts broadcast-compatible tensor operands. These operations can record backward. |
| Compare values | `>`, `>=`, `<`, `<=` | Returns a tensor of numeric mask values with gradient tracking disabled. |
| Apply a matrix operation | `Tensor::matmul(left, right)`, `T()` | Matmul supports vectors, matrices, and batches. `T()` reverses axes and creates a new value. |
| Slice or reorder axes | `slice(axis, start, stop, step = 1)`, `slice(ranges)`, `permute(order)` | Return a new contiguous tensor and record backward when enabled. See [slicing and axis order](#slicing-and-axis-order). |
| Train | `backward()`, `zeroGrad()`, `applyGradient(learningRate)`, `updateData(TensorMeta)` | Backward consumes the recorded graph and seeds each root element with one. Reset leaf gradients before the next step as needed. Update parameters after backward. Values passed to `updateData()` or `updateGrad()` must match the tensor shape. `applyGradient()` subtracts the scaled, stored gradient in place and leaves the gradient available for inspection. A tensor with no stored gradient stays unchanged. |

The [gradient contract](architecture.md#gradient-contract) explains the all-ones seed, shared branches, and operand lifetimes. Use `fetchData().sum()` for a reporting-only reduction. [Broadcast and matrix multiplication diagrams](tutorials/01-tensors.md#see-the-broadcast-and-matrix-multiply)

### Slicing and axis order

`Tensor` and `TensorMeta` support the same slicing and permutation syntax.

- `x.slice(axis, start, stop, step = 1)` selects a range on one axis. The start is included and the stop is excluded. Negative axes and indices count from the end. Bounds are clipped to the axis. A negative step walks backward, and zero throws `std::invalid_argument`. Use `std::nullopt` for either bound to extend to that edge in the direction of the step.
- `x.slice({{start, stop, step}, ...})` selects ranges on successive axes starting with axis zero. An empty range `{}` selects the whole axis, as do omitted trailing ranges. Slicing preserves the rank and keeps axes of length one or zero.
- `x.permute(order)` lists the original axis for each output axis. Each input axis must appear exactly once. Negative axes count from the end. For image batches, `x.permute({0, 2, 3, 1})` converts `N × C × H × W` to `N × H × W × C`.

Both operations create owning results. For `Tensor`, slicing scatters gradients back into the selected input positions and permutation applies the inverse axis order in backward. `T()` reverses the order of all axes.

[See slicing and permutation in forward and backward](tutorials/01-tensors.md#slice-and-reorder-axes)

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

[Try seeded initialization](tutorials/01-tensors.md#repeat-an-initialization)

### Unary math

These methods operate on each element, preserve the input shape, and support backward on trainable tensors. Sine, cosine, and tangent take radians. Inverse trigonometric functions return radians. [Unary function curves and domains](tutorials/05-tensor-math.md#read-the-function-curves)

| API | Forward value | Local derivative |
| --- | --- | --- |
| `x.exp()` | e raised to x | e raised to x |
| `x.exp2()` | 2 raised to x | ln(2) × exp2(x) |
| `x.expm1()` | e raised to x minus 1, computed accurately near zero | exp(x) |
| `x.pow(n)` | x raised to the scalar exponent `n` | n × x raised to n − 1. A zero exponent gives zero gradient. |
| `x.sqrt()` | Square root | 1 / (2 × sqrt(x)) |
| `x.log()` | Natural logarithm | 1 / x |
| `x.log2()` | Base-2 logarithm | 1 / (x × ln(2)) |
| `x.log10()` | Base-10 logarithm | 1 / (x × ln(10)) |
| `x.log1p()` | Natural logarithm of 1 + x, computed accurately near zero | 1 / (1 + x) |
| `x.sin()` | Sine | cos(x) |
| `x.cos()` | Cosine | −sin(x) |
| `x.tan()` | Tangent | 1 + tan(x)² |
| `x.asin()` | Arcsine | 1 / sqrt(1 − x²) |
| `x.acos()` | Arccosine | −1 / sqrt(1 − x²) |
| `x.atan()` | Arctangent | 1 / (1 + x²) |
| `x.sinh()` | Hyperbolic sine | cosh(x) |
| `x.cosh()` | Hyperbolic cosine | sinh(x) |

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

See the [tensor math tutorial](tutorials/05-tensor-math.md) for a full example with broadcasting and weighted gradients.

[Signed angles in four quadrants](tutorials/05-tensor-math.md)

## TensorMeta

`TensorMeta` owns a shape and contiguous row-major doubles. It is also the return type for data and gradient snapshots.

| Task | API |
| --- | --- |
| Create storage | `TensorMeta(double)`, `TensorMeta(std::vector<int> shape)`, `TensorMeta(std::vector<double> data, std::vector<int> shape)` |
| Inspect layout | `shape()`, `ndim()`, `size(axis)`, `rawData` |
| Fill existing storage | `init(mode)`, `init(mode, engine)`, `fillRandomData(engine, distribution)` |
| Multiply matrices | `TensorMeta::matmul(left, right)` |
| Apply unary math | `TensorMeta::exp(x)`, `exp2(x)`, `expm1(x)`, `pow(x, n)`, `sqrt(x)`, `log(x)`, `log2(x)`, `log10(x)`, `log1p(x)`, `sin(x)`, `cos(x)`, `tan(x)`, `asin(x)`, `acos(x)`, `atan(x)`, `sinh(x)`, `cosh(x)`, `abs(x)` |
| Compute signed angles | `TensorMeta::atan2(y, x)` |
| Transform layout | `slice(axis, start, stop, step = 1)`, `slice(ranges)`, `permute(order)`, `transpose(dim1 = -1, dim2 = -2)`, `T()`, `squeeze(dim = 0)`, `unsqueeze(dim = 0)` |
| Reduce for reporting | `sum(dims, keepDims)`, `mean(dims, keepDims)`, `min(dims, keepDims)`, `max(dims, keepDims)` |

`TensorMeta` arithmetic takes place outside the differentiation graph. Layout transformations return owning values. Reductions default to all axes and drop reduced dimensions unless `keepDims` is true. Negative axes count from the end. An all-axis reduction without `keepDims` uses scalar shape `{1}`. [Visual guide to reductions and singleton axes](tutorials/01-tensors.md#reduce-and-keep-an-axis)

## Activations

Include `rash/nn/activations/activation.hpp` for the activation family, or use the `rash/nn.hpp` umbrella for all neural network components. Activation objects are callable with a `Tensor`. Each returns a tensor of the same shape and participates in backward when its input requires gradients. [Activation curves and row-wise Softmax](tutorials/03-activations.md)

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

## DataLoader

Include `rash/dataLoader.hpp` for the loader or `rash/rash.hpp` to use it with tensors. Derive from `rash::DataLoader<Sample>`, pass the batch size to its constructor, and override `std::optional<Sample> fetch_item(int index)`. The index starts at zero. Return `std::nullopt` at EOF. The loader reads only as far as it needs to produce the current batch.

The callable form is also available. `rash::DataLoader(batchSize, fetch)` accepts a callable that returns `std::optional<Sample>` and takes a `std::size_t` index. For a source with a known length, `rash::DataLoader(sampleCount, batchSize, fetch)` accepts a callable that returns a sample directly.

| Method | Behavior |
| --- | --- |
| `next()` | Returns an `std::optional<std::vector<Sample>>`. It fetches indices in order, includes the final partial batch, and returns `std::nullopt` when exhausted. |
| `reset()` | Rewinds the loader's index to zero and clears its end-of-data state. Rewind a custom sequential stream separately. Indexed file readers handle the return to index zero. |
| `setBatchSize(size)` | Sets a positive size for future batches at the current index. |

`next()` owns only the batch it is building and transfers that batch to the caller. A zero or negative batch size throws `std::invalid_argument`. If fetching throws, the loader keeps the same batch position. The reader should signal actual exhaustion with `std::nullopt` and raise errors separately. A retry fetches that batch again, so callbacks with side effects should account for repeated reads.

See the [batching tutorial](tutorials/06-batching.md) for converting samples to inputs and targets.

### TensorDataLoader

Include `rash/tensorDataLoader.hpp` or `rash/rash.hpp`. Derive from `rash::TensorDataLoader`, pass the batch size to its constructor, and implement `std::optional<rash::TensorMeta> fetch_item(int index)`. Return `std::nullopt` at EOF. `next()` returns `std::optional<rash::Tensor>` with gradient tracking disabled.

The first axis is the number of samples actually read. For example, audio samples with shape `{frames, channels}` yield `{batch, frames, channels}`, and images with shape `{channels, height, width}` yield `{batch, channels, height, width}`. Sample shapes must match within a batch. Shape or read errors leave the batch position unchanged. Use `setBatchSize()` and `reset()` as with `DataLoader`.

See the [audio batch example](tutorials/07-dataset-files.md#batch-audio-as-tensors) for converting a decoded clip into a `TensorMeta` sample.

## File readers

These file readers live in `rash::data`. Include a narrow header to use one independently, or use `rash/rash.hpp` to combine built-in readers with tensors and layers.

| Header | Entry point | Result |
| --- | --- | --- |
| `rash/data/csv.hpp` | `CsvReader(path, delimiter = ',', hasHeader = false)` | `next()` and `read(index)` return an optional row of strings. Quoted fields may contain delimiters, escaped quotes, and newlines. A UTF-8 BOM is skipped. `header()` exposes the optional header row. Pass `CsvReader::Columns` as a fourth argument to select fields. |
| `rash/data/text.hpp` | `TextReader(path)` | `next()` and `read(index)` return an optional string. LF and CRLF are accepted, blank lines are preserved, and other bytes pass through unchanged. |
| `rash/data/image.hpp` | `readImage(path)` | An image from binary PGM (P5) or PPM (P6), with `height`, `width`, `channels`, and 8-bit `pixels` in `C × H × W` order. Each RGB channel occupies one contiguous row-major plane. Source samples up to 16 bits are scaled to 0–255. |
| `rash/data/audio.hpp` | `readWav(path)` | A RIFF/WAVE integer-PCM clip with `sampleRate`, `frames`, `channels`, and interleaved `samples` as doubles in `[-1, 1)`. Supports 8-, 16-, 24-, and 32-bit PCM. |
| `rash/data/audio.hpp` with `RASH_ENABLE_FFMPEG_AUDIO` | `readAudio(path)` | The same `Audio` structure from `.wav`, `.mp3`, or `.m4a` (AAC or ALAC). The file extension selects the reader, ignoring case. |

File readers accept `std::filesystem::path`. CSV and text return `std::nullopt` at EOF and support `reset()`. Their `read(int index)` accepts a zero-based index and scans from the current position. An earlier index rewinds the reader. This keeps memory independent of the number of records. Use sequential indexing for training without repeated file scans.

CSV column selection applies to the header and every returned row. Indices are zero-based. Requested order and repeated indices are preserved. An empty `CsvReader::Columns{}` validates records and returns an empty row for each one. A requested column missing from the header or a returned record raises `std::runtime_error`. Skipped rows and unselected fields still undergo CSV syntax validation, including quote and multiline handling. Indexed text reads reuse one buffer for skipped lines and preserve the bytes of the returned line.

For JPEG and PNG, define `RASH_ENABLE_STB_IMAGE` for the target, supply `stb_image.h` on its include path, and use `readStbImage(path, requestedChannels = 0)` from `rash/data/image.hpp`. Define `STB_IMAGE_IMPLEMENTATION` before the first inclusion of the RASH image header in exactly one source file. Channel count zero uses the decoded source channel count. Values 1–4 request grayscale, grayscale with alpha, RGB, or RGBA. The result uses the same `C × H × W` layout. [Upstream stb_image header](https://github.com/nothings/stb/blob/master/stb_image.h)

The optional `readAudio()` function uses FFmpeg 5.1 or newer for MP3 and M4A. The CMake target `RASH::ffmpeg_audio` supplies the feature definition and links the codec libraries. It preserves the decoded sample rate and channel order and returns interleaved doubles. Lossy decoding can leave encoder padding at the end of a clip or produce peaks outside the nominal −1 to 1 range. The output reflects the decoded samples without clipping. See the [audio setup](tutorials/07-dataset-files.md#read-mp3-and-m4a) for linking.

Each image call decodes a single image and each audio call decodes an entire clip. CSV fields and text are kept as strings. Each reader reports file or format errors with an exception. See the [file-loading tutorial](tutorials/07-dataset-files.md) for using the readers inside `fetch_item`.

### Dataset transforms

Apply transforms inside `fetch_item()` after decoding a sample. The functions live in `rash::data` and use the same headers as their file readers.

| Data | Function | Behavior |
| --- | --- | --- |
| Image | `resizeImage(image, height, width, method = Bilinear)` | Resamples pixel centers. Choose `ImageInterpolation::Nearest` for masks or discrete values. |
| Image | `rotateImage(image, degrees, expand = true, fill = 0, method = Bilinear)` | Rotates counterclockwise for positive angles. A fixed canvas is useful when every sample must have the same shape. |
| Image | `cropImage(image, top, left, height, width)`, `flipImage(image, horizontal = true, vertical = false)` | Crops an in-bounds rectangle or mirrors the selected axes. |
| Image | `adjustImage(image, brightness, contrast = 1)` | Adds brightness in byte units, scales contrast around 127.5, and clips the result to 0–255. |
| Audio | `resampleAudio(clip, sampleRate)` | Converts sample rate per channel. Uses linear interpolation when upsampling and a weighted box average when downsampling. |
| Audio | `cropAudio(clip, startFrame, frames)`, `padAudio(clip, frames, fill = 0)`, `shiftAudio(clip, offset, fill = 0)` | Operates on whole interleaved frames. Padding extends the end. Positive shifts delay the signal and keep the original frame count. |
| Audio | `gainAudio(clip, gain)`, `addAudioNoise(clip, standardDeviation, engine)` | Scales amplitude or adds Gaussian noise to the samples. Amplitudes remain doubles with no clipping step. |
| Text | `normalizeText(text, lowercase = false)`, `splitWords(text)`, `joinWords(words)` | Normalizes ASCII whitespace, optionally lowercases ASCII letters, or splits and joins whitespace-delimited tokens. UTF-8 bytes in each token are preserved. |
| Text | `resizeWords(words, size, padding = "<pad>")`, `dropWords(words, probability, engine)`, `swapAdjacentWords(words, engine)` | Truncates or pads a token list, drops tokens independently, or swaps one randomly selected adjacent pair. |

Images stay in `C × H × W` order. Audio stays interleaved as `{frames, channels}`. Configure augmentation inside the dataset so the same reader can supply training and evaluation samples. [Runnable preprocessing and augmentation example](tutorials/07-dataset-files.md#prepare-and-augment-samples) · [Image examples](tutorials/07-dataset-files.md#image-transforms) · [Audio waveforms](tutorials/07-dataset-files.md#audio-transforms) · [Text examples](tutorials/07-dataset-files.md#text-transforms)

## Network and Linear

Derive from `rash::nn::Network` and define `Tensor forwardImpl(Inputs inputs, bool train)`. `Inputs` is a `std::initializer_list<Tensor>`. Use ordinary tensor operations in the body, and pass `train` to child layers. A single-input layer can be called as `layer(input, train)`.

| API | Behavior |
| --- | --- |
| `model.forward({inputs}, true)` | Runs the forward pass and records operations that require gradients. Call `loss.backward()` explicitly to accumulate them. |
| `model.forward({inputs}, false)` | Runs inference with gradient recording disabled for the call and its child calls, then restores the caller's recording mode. |
| `addModule<Layer>(name, args...)` | In a subclass, constructs and owns a child layer and returns a reference to it. Reusing that reference in forward shares the layer's parameters. |
| `registerParameter(name, tensor)` | In a subclass, registers a trainable tensor owned by the layer. Built-in layers register their own parameters. |
| `parameters()`, `namedParameters()` | Collect trainable handles recursively in registration order. Shared tensors appear once, and names use the first registered path, such as `hidden.weight`. |

`rash::nn::Linear(inFeatures, outFeatures)` applies `input × weight + bias` over the last axis. It accepts one input of shape `{..., inFeatures}` and returns `{..., outFeatures}`. The layer initializes weights uniformly within ±1/√inFeatures and biases to zero. Pass a seeded random engine as the third constructor argument to set the draw sequence. `weight()` and `bias()` return shared tensor handles for inspection or initialization.

See the [training tutorial](tutorials/04-training.md) for a complete subclass and both forward modes.

### Convolution, attention, BatchNorm, and Dropout

Include `rash/nn.hpp` for layers, activations, and optimizers in `rash::nn`. The full `rash/rash.hpp` include also provides them. The four newer layers use the `rash::nn::` prefix and the same call convention as `Linear`. Use a family header for a narrow include.

| Layer | Header |
| --- | --- |
| `MultiheadAttention` | `rash/nn/attention/multihead.hpp` |
| `Conv2d` | `rash/nn/convolution/conv2d.hpp` |
| `BatchNorm` | `rash/nn/normalization/batchnorm.hpp` |
| `Dropout` | `rash/nn/regularization/dropout.hpp` |

Established names such as `rash::Network`, `rash::Linear`, and `rash::SGD` remain available.

| Layer | Input and output | Parameters and mode |
| --- | --- | --- |
| `Conv2d(inChannels, outChannels, kernel, stride = 1, padding = 0)` | `[N, C, H, W]` → `[N, outChannels, outH, outW]` | Trainable filters `[outChannels, inChannels, kernelH, kernelW]` and bias. Kernel, stride, and padding may be square integers or height-width pairs. Padding supplies zeros. |
| `MultiheadAttention(features, heads, causal = false)` | `[N, queryTokens, features]` → the same shape | Four trainable `Linear` projections named `query`, `key`, `value`, and `output`. Features must be divisible by the number of heads. |
| `BatchNorm(channels, epsilon = 1e-5, momentum = 0.1)` | Nonempty `[N, C, ...]` → the same shape | Trainable scale and bias. Training uses batch statistics across `N` and spatial axes. Evaluation uses the running mean and variance. |
| `Dropout(probability = 0.5)` or `Dropout(probability, seed)` | Any initialized tensor → the same shape | No parameters. Training keeps each element with probability `1 - probability` and scales surviving elements by its reciprocal. Evaluation is the identity. |

For each Conv2d spatial axis, the output size is `floor((input + 2 * padding - kernel) / stride) + 1`. Filters perform cross-correlation, which keeps the kernel in its original orientation. Weights and biases can be initialized through the shared handles returned by `weight()` and `bias()`.

Attention accepts one input for self-attention or three inputs via `forward({query, key, value}, train)`. The tensors must share batch size and feature count. Key and value must share token count. Causal attention additionally requires equal query and key lengths and masks positions after the query. The score tensor has shape `[N, heads, queryTokens, keyTokens]`.

BatchNorm exposes trainable `weight()` and `bias()` handles and copies of its statistics through `runningMean()` and `runningVariance()`. Training uses population variance for normalization and updates the running variance with the unbiased estimate when a channel has more than one observation. A single observation contributes variance zero. The update weights the new estimate by `momentum`. Running statistics are outside the optimizer's parameter list.

Dropout accepts probabilities from zero through one. Zero preserves the input and one produces zeros with zero input gradients during training. A seeded layer owns its random engine. Evaluation consumes no random draws.

See the [layer tutorial](tutorials/08-layers.md) for a convolution block and an attention example.

## Optimizers

Include `rash/nn/optimizers/optimizer.hpp` for SGD and Adam, or use `rash/nn.hpp`. Construct an optimizer once with an initializer list or vector of trainable tensor handles, such as `model.parameters()`. Each handle shares the parameter storage with your model. Listing two handles to the same tensor registers it once.

| Optimizer | Update | Persistent state per parameter element |
| --- | --- | --- |
| `rash::nn::SGD({parameters}, learningRate = 0.01, momentum = 0.0)` | Subtracts the gradient times the learning rate. With momentum, it first computes the new velocity as `momentum * velocity + gradient` and uses velocity for the update. | None with zero momentum, one double otherwise |
| `rash::nn::Adam({parameters}, learningRate = 0.001, beta1 = 0.9, beta2 = 0.999, epsilon = 1e-8)` | Tracks moving averages of the gradient and its square. It corrects their initial bias, then divides the corrected first moment by the square root of the corrected second moment plus epsilon. | Two doubles, plus two beta powers per tensor |

The learning rate and Adam epsilon must be finite and positive. Momentum and the Adam beta values must be in `[0, 1)`. Passing a tensor with gradient tracking disabled or an invalid option throws `std::invalid_argument`.

- `optimizer.zeroGrad()` clears the registered tensors' stored gradients and preserves optimizer history.
- `optimizer.step()` applies the stored gradients to the registered tensors in place, outside the autograd graph. The gradients remain available for inspection and can accumulate across multiple backward passes before a step.
- A parameter with no stored gradient is skipped. After a gradient has been stored, a zero gradient still counts as an update, so existing momentum or Adam history can continue to move that parameter.

Use `zeroGrad()`, run the forward pass and `backward()`, then call `step()`. See the [training tutorial](tutorials/04-training.md) for a complete example.
