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

CUDA is optional and requires CMake with `RASH_ENABLE_CUDA=ON`. Move the model, inputs, targets, and any explicit recurrent state to the same device before building a graph. See the [device placement and CUDA benchmarks](../tutorials/12-cuda.md#where-the-work-runs).

## CUDA layer coverage

All built-in layers and activations support FP64 CUDA forward and backward through their existing APIs. Inputs, outputs, gradients, parameters, and running buffers stay on the selected device.

| Family | Supported operations | Placement and backward details |
| --- | --- | --- |
| Dense and spatial | `Linear`, `Conv1d`, `Conv2d`, `MaxPool2d`, `AvgPool2d`, `AdaptiveAvgPool2d`, `Resize2d` | Convolution accepts the documented padding and stride. Resize supports both nearest and bilinear interpolation. Folded layers can be prepared on CPU and moved for inference. |
| Normalization and regularization | `BatchNorm`, `LayerNorm`, `GroupNorm`, `Dropout` | BatchNorm updates running statistics on-device in training. Seeded CUDA Dropout repeats its mask sequence on CUDA. The CPU and CUDA random number generators produce different masks. |
| Sequence | `MultiheadAttention`, `Rnn`, `Lstm`, `Gru`, `Embedding` | Self-attention, cross-attention, and causal masking are supported. Recurrent state inputs and Lstm's sequence, hidden, and cell outputs stay on-device. Embedding reads one validation flag on the host to preserve immediate errors for invalid IDs. Gradients accumulate into embedding weights. |
| Shape | `Flatten`, `Unflatten`, `Reshape` | These layers preserve element order. Reshape makes a device-to-device copy and routes backward in flat order. |
| Activation | `ReLU`, `LeakyReLU`, `Sigmoid`, `Tanh`, `Softmax` | Softmax accepts the same axis as on CPU. |
| Training utilities | Mean squared error, multiclass cross-entropy, SGD, Adam, and [gradient clipping](training.md#gradient-clipping) | Adam moments and bias corrections, plus SGD velocity when enabled, stay on the parameter device. Use [prepared class labels](training.md#cross-entropy-loss) for cross-entropy without an in-step label transfer or validation readback. |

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
