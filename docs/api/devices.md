# Devices and CUDA

[API reference](../api.md) · [Quickstart](../quickstart.md)

## Devices and detached data

| Call | Parameters and constraints | Result |
| --- | --- | --- |
| `tensor.to_gpu(index = 0)` | A nonnegative index in the set of visible GPUs. The build must enable CUDA. Move before forward or after backward. | `Tensor&` to the same tensor. Existing aliases see the new placement, including any accumulated gradient. |
| `tensor.to_cpu()` | Move between training steps. | `Tensor&` to the same tensor, with its data and accumulated gradient in CPU memory. |
| `tensor.device_idx()` | Takes no arguments. | `int`. Returns `-1` for CPU or the selected CUDA index. |
| `model.to_gpu(index = 0)`, `model.to_cpu()` | One device for the registered parameters and buffers, including state in child layers. | `Network&` to the same model. Its registered tensors move in place. |
| `tensor.detach()`, `fetchData()`, `fetchGrad()` | Takes no arguments. A GPU read waits for the copy. | An owning CPU `TensorMeta` snapshot. The original tensor keeps its placement. |

CUDA is optional and requires CMake with `RASH_ENABLE_CUDA=ON`. The first backend supports `Linear`, `ReLU`, mean squared error, and SGD with zero momentum. Move the model and data to the same device before building a graph. See the [device placement and CUDA benchmarks](../tutorials/12-cuda.md#where-the-work-runs).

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
