# Devices and CUDA

[API reference](../api.md) · [Quickstart](../quickstart.md)

## Devices and detached data

### `Tensor::to_gpu(index = 0), Tensor::to_cpu()`

**Parameters** Use a nonnegative index for a visible CUDA GPU in a CUDA build. `to_cpu()` takes no arguments. Move between steps, before forward or after backward.

**Returns** A `Tensor&` to the same tensor. Aliases see its new placement, including any accumulated gradient.

```cpp
rash::Tensor batch({2, 3}, false);
batch.to_gpu(0);
batch.to_cpu();
```

### `device_idx()`

**Parameters** Takes no arguments.

**Returns** An `int`. CPU is `-1` and CUDA returns the selected index.

```cpp
rash::Tensor batch({2, 3});
int index = batch.device_idx();  // -1
```

### `Network::to_gpu(index = 0), Network::to_cpu()`

**Parameters** Choose a visible CUDA GPU index or call `to_cpu()` without arguments. The move applies to registered state including child layers.

**Returns** A `Network&` to the same model. Registered parameters and buffers move in place.

```cpp
rash::nn::Linear model(3, 1);
model.to_gpu(0);
model.to_cpu();
```

### `detach(), fetchData(), fetchGrad()`

**Parameters** These take no arguments. A GPU read waits for the copy.

**Returns** An owning CPU `TensorMeta` snapshot of values or gradients. The source tensor stays on its current device.

```cpp
rash::Tensor x(2.0, true, "x");
(x * x).backward();
auto values = x.detach();
auto sameValues = x.fetchData();
auto gradient = x.fetchGrad();  // {4}
```

CUDA is optional and requires CMake with `RASH_ENABLE_CUDA=ON`. Move the model, inputs, targets, and any explicit recurrent state to the same device before building a graph. See the [device placement and CUDA benchmarks](../tutorials/12-cuda.md#where-the-work-runs).

## CUDA layer coverage

All built-in layers and activations support FP64 CUDA forward and backward through their existing APIs. Inputs, outputs, gradients, parameters, and running buffers stay on the selected device.

- **Dense and spatial** use the [convolution](spatial-sequence.md) and [pooling and shape](shape-feature.md) APIs. CUDA uses the same padding, stride, and interpolation settings.
- **Normalization and regularization** include `BatchNorm`, `LayerNorm`, `GroupNorm`, and `Dropout`. BatchNorm updates running values on-device. Seeded CUDA Dropout repeats its CUDA sequence. CPU and CUDA engines produce different masks.
- **Sequence layers** support self-attention, cross-attention, causal masking, and recurrent state on-device. `Embedding` reads a validation flag on the host, and lookup gradients accumulate into the weights. Use the [sequence](spatial-sequence.md) and [feature layer](shape-feature.md) examples.
- **Shape layers** preserve element order. Reshape copies from device to device and routes backward in flat order.
- **Activations** use the same [activation calls](math.md#activations) as CPU, including the Softmax axis.
- **Training utilities** include mean squared error, multiclass cross-entropy, SGD, Adam, and [gradient clipping](training.md#gradient-clipping). Optimizer history stays on the parameter device. [Prepared labels](training.md#cross-entropy-loss) avoid transfers and validation readback inside the loss step.

## Run a batch and retrieve its predictions

```cpp
rash::nn::Linear model(2, 1);
rash::Tensor batch({1, 2, 3, 4}, {2, 2}, false, "batch");
model.to_gpu(0);
batch.to_gpu(0);
model.infer();

auto prediction = model(batch);                 // GPU tensor, shape {2, 1}
const rash::TensorMeta host = prediction.detach(); // CPU snapshot, shape {2, 1}
model.to_cpu();                                 // CPU state for saving a checkpoint
```

The [CUDA tutorial](../tutorials/12-cuda.md) provides a runnable training example, a CPU/GPU memory diagram, and the measured transfer costs.
