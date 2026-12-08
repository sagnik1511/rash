# Project context

[Project overview](README.md) · [Architecture](docs/architecture.md) · [Development](docs/development.md) · [Project memory](MEMORY.md)

**RASH** stands for **Robust Algebraic System for Hypercomputing**. It is a high-performance C++ tensor and autograd library for scientific computing. Its headers implement CPU tensors and reverse-mode autodiff. Users compile a program that includes `rash/rash.hpp` and link against a CBLAS provider. The examples use OpenBLAS and build independently. CMake defaults to C++17, supports C++20, and exposes the `RASH::rash` interface target. The optional CUDA target adds device-resident FP64 tensors and forward and backward for built-in neural network layers. See the [CUDA tutorial](docs/tutorials/12-cuda.md).

## Where to start

| Change area | Start here |
| --- | --- |
| Tensor semantics, shape checks, layout, reductions, or BLAS dispatch | `rash/tensorMeta.hpp` |
| Graph lifecycle, gradient propagation, or public tensor behavior | `rash/tensor.hpp` |
| Activation values or saved masks | `rash/nn/activations/activation.hpp` |
| Child-layer ownership, inference mode, and affine layers | `rash/nn/network.hpp` and `rash/nn/linear.hpp` |
| Model checkpoints and persistent state | `rash/nn/checkpoint.hpp`, `rash/nn/network.hpp`, and `tests/checkpointTests.cpp` |
| Convolution, attention, batch normalization, and dropout in `rash::nn` | `rash/nn/convolution/conv2d.hpp`, `rash/nn/attention/multihead.hpp`, `rash/nn/normalization/batchnorm.hpp`, `rash/nn/regularization/dropout.hpp`, and `tests/layerTests.cpp` |
| Channel-first Conv1d and batched sequence layers | `rash/nn/convolution/conv1d.hpp`, `rash/nn/convolution/convolution.hpp`, `rash/nn/recurrent/`, and `tests/layerTests.cpp` |
| Parameter updates and optimizer history | `rash/nn/optimizers/optimizer.hpp`, `rash/nn/optimizers/state.hpp`, and `tests/optimizerTests.cpp` |
| CPU and CUDA gradient clipping | `rash/nn/optimizers/gradient_clipping.hpp` and `tests/optimizerTests.cpp` |
| CUDA layer dispatch and kernels | `rash/nn/device_layer.hpp`, `rash/backend/cuda_layers.cu`, `rash/backend/cuda_recurrent.cu`, and `tests/cudaTensorTests.cpp` |
| Spatial max and average pooling | `rash/nn/pooling/pool2d.hpp` and `tests/layerTests.cpp` |
| Adaptive pooling, shape layers, and token embeddings | `rash/nn/pooling/adaptive_avg_pool2d.hpp`, `rash/nn/shape/flatten.hpp`, and `rash/nn/embedding/embedding.hpp` |
| Differentiable spatial resize and reshape layers | `rash/nn/spatial/resize2d.hpp`, `rash/nn/shape/reshape.hpp`, and `rash/detail/resize_coordinates.hpp` |
| LayerNorm and GroupNorm | `rash/nn/normalization/layernorm.hpp` and `rash/nn/normalization/groupnorm.hpp` |
| Training loss functions | `rash/nn/criterion.hpp`, `rash/nn/criterion/`, and `tests/layerTests.cpp` |
| Classification metrics and batch loss reporting | `rash/metrics/classification.hpp`, `rash/metrics/mean_loss.hpp`, and `tests/metricsTests.cpp` |
| Indexed datasets and batching | `rash/dataLoader.hpp`, `rash/tensorDataLoader.hpp`, and `tests/dataLoaderTests.cpp` |
| File readers for CSV, Parquet, images, audio, and text | `rash/data/` and the file-reader test suites, including the optional FFmpeg audio target |
| Byte-level BPE training, encoding, and decoding | `rash/data/tokenizer.hpp` and `tests/tokenizerTests.cpp` |
| Long-running loops and output behavior | `tests/aSimpleANNNetwork.cpp` and [optimization demos](docs/development.md#configure-and-test) |
| Tensor and autograd checks | `tests/tensorMetaTests.cpp`, `tests/tensorTests.cpp`, and `tests/tensorRegression.cpp` |

## Contracts to preserve

- `Tensor` aliases share an implementation. `TensorMeta` owns contiguous row-major doubles, and data and gradient fetches return snapshots.
- Inference operations skip graph recording. Recorded nodes can own operands, including constants whose values are needed for derivatives. Callbacks must avoid owning their own result.
- Backward waits for every downstream edge, including repeated edges to one operand. The graph is consumed after backward. Rebuild it for the next training step.
- `Tensor::backward()` seeds all root elements with one. Reductions on detached metadata are ordinary arithmetic. Broadcasting gradients must accumulate into the original operand shape.
- Parameter updates happen after backward. A gradient formula may read current values through an operand handle. Optimizers keep their history outside the graph and reuse it across training steps.

Use [project memory](MEMORY.md) for prior evidence and verification limits. Confirm the current checkout before treating an earlier result as current.
