# Architecture

[Documentation](index.md) · [Quickstart](quickstart.md) · [Development](development.md)

## Runtime boundaries

![The public tensor handle shares a TensorImpl. TensorImpl owns tensor data, a lazy gradient, and optional graph edges. TensorMeta dispatches matrix multiplication to CBLAS.](diagrams/runtime.svg)

| Location | Responsibility |
| --- | --- |
| `rash/rash.hpp` | Public umbrella header. |
| `rash/tensor.hpp` | Shared handles, graph recording, backward scheduling, and gradient accumulation. |
| `rash/tensorMeta.hpp` | Owning row-major storage, shape operations, elementwise arithmetic, reductions, and CBLAS dispatch. |
| `rash/nn/network.hpp`, `rash/nn/linear.hpp` | Named child layers, parameters and buffers, and forward modes. |
| `rash/nn/checkpoint.hpp` | [Model persistence](api/networks.md#save-and-load-a-checkpoint) for registered parameters and buffers. |
| `rash/nn/criterion.hpp` | [Differentiable loss functions](api/training.md#loss-functions) and accumulation into prediction gradients. |
| `rash/metrics/` | [Standalone evaluation functions](api/metrics.md#classification-metrics) for classification and sample-weighted loss reporting. |
| `rash/nn/activations/activation.hpp` | The [activation interface and functions](api/math.md#activations). |
| `tests/` | Standalone examples and the tensor regression executable. |

### Storage and shape

`Tensor` copies share the same `TensorImpl`. For example, calling `updateData()` through one copy updates the value seen through its aliases. `TensorMeta` owns its shape and contiguous `std::vector<double>` payload. Copying it duplicates the payload. Moving it transfers the buffer. `fetchData()` and `fetchGrad()` return owning snapshots. Reshape preserves flat element order, so its backward callback can add values directly to an existing input gradient.

Elementwise operations align shapes from the trailing axis. A singleton axis can expand to match its partner. For example, `{2, 1, 3} + {1, 4, 3}` produces `{2, 4, 3}`. The forward pass reuses offsets for broadcast positions. Backward sums the contributions on expanded axes back into each operand's original shape. [Broadcasting and its gradient](tutorials/01-tensors.md#see-the-broadcast-and-matrix-multiply)

Matrix multiplication has distinct rules for the matrix axes and the leading batch axes:

| Left | Right | Output |
| --- | --- | --- |
| `{M, K}` | `{K, N}` | `{M, N}` |
| `{K}` | `{K}` | `{1}` |
| `{K}` | `{..., K, N}` | `{..., N}` |
| `{..., M, K}` | `{K}` | `{..., M}` |
| `{..., M, K}` | `{..., K, N}` | Broadcast batch axes followed by `{M, N}`. |

![Two left matrices and three right matrices broadcast their singleton batch axes to produce six matrix products.](diagrams/tensor-batched-matmul.svg)

Regular 2D matmul dispatches directly to row-major `cblas_dgemm`. Batched matmul broadcasts the batch axes directly from the two shapes, computes offsets into the input buffers, and calls GEMM for each batch. In backward, the matrix products for the two input gradients pass transpose flags to BLAS. An explicit transpose or permutation creates an owning output. If a permutation preserves storage order, it copies the contiguous values without walking element coordinates. At the metadata level, `transpose()` swaps two axes and `T()` reverses the axes. [Slice and permutation diagrams](tutorials/01-tensors.md#slice-and-reorder-axes)

## Network forward modes

A network owns its child layers. Trainable layers own their parameter tensors and expose them through recursive registration. Intermediate tensors belong to each forward call and its autograd graph. The training loop builds a fresh graph, calls `loss.backward()`, and updates the registered parameters.

A single-input module receives the batch tensor by reference through `forwardImpl(const Tensor&, bool)`. Multi-input modules use the list callback, for example when attention receives separate query, key, and value tensors.

`model.train()` and `model.infer()` set the mode for the model and all registered descendants. A child added later inherits the parent's mode. Each forward call uses that mode unless it is supplied explicitly.

An inference call scopes gradient recording to the current thread for the duration of forward. Standard tensor operations and activations skip graph construction inside that scope, including nested child calls. A layer's parameter handles retain their gradient-tracking flags for later training calls.

## Optional CUDA storage

![Tensor metadata and the autograd scheduler stay on the host, while the GPU holds the parameters, activations, and gradients used by the training kernels.](diagrams/cuda-training-placement.svg)

`TensorMeta` remains an owning host snapshot. With CUDA enabled, a `TensorImpl` can instead keep its values and gradients in device buffers while the shape and graph edges stay on the host. The backend orders allocation, operations, and release on one CUDA stream per device. Backward dispatches CUDA callbacks using the same dependency counts as CPU callbacks. Linear and recurrent projections use FP64 cuBLAS GEMM. Attention uses strided batched GEMM over the heads and reuses the score buffer for softmax. Device kernels handle spatial layers, normalization, embedding, activations, mean squared error, cross-entropy, SGD, and Adam. Optimizers own the history buffers and initialize them on the device of each parameter. Adam alternates between two pairs of bias-correction powers so one update kernel can advance the powers and transform the weights. The recurrent backward kernels carry hidden gradients, and Lstm carries cell gradients, between timesteps on the device. Model transfers stage all registered state before replacing the existing buffers. The optimizer follows a moved parameter on its next update.

`detach()` and gradient fetches are explicit host reads. The [CUDA tutorial](tutorials/12-cuda.md) lists the supported operations and shows how to benchmark with and without per-batch transfers.

## Reverse-mode autograd

A differentiable result holds the operands its callback may need. Graph edges point from result to operand, including constant operands when their values matter. The callback receives its result node by reference, which avoids the former cycle where the callback kept its own result alive.

![Backward flow for a shared intermediate. Left and right each contribute one to the gradient of s. The callback for s runs once, with both contributions present, and its repeated x input adds two contributions to x.](diagrams/backward.svg)

The diagram shows `s = x + x` and `loss = (s + a) + (s + b)` with constant `a` and `b`. Backward counts how many downstream edges are still pending for each reachable gradient-tracked node. Both branches add to the gradient of `s` before its callback runs. Its two edges to `x` are counted separately, so `x` receives a gradient of 4. The pass then releases graph edges and callbacks for the traversed nodes.

### Backward through combined losses

![Forward splits a shared prediction into MSE and MAE, then forms MSE plus half MAE. Backward weights their derivatives by one and one half and adds both into the shared prediction gradient before continuing through the model.](diagrams/criterion-loss-chain.svg)

Each loss callback scales its derivative by the gradient it receives from the objective. The prediction's callback waits for both contributions, then sends their sum through the model. See the [loss API](api/training.md#loss-functions) and the [gradient buffer flow](performance.md#loss-backward).

### Gradient contract

- `backward()` seeds every element of the root with 1. For a tensor-valued root, the resulting gradients are the derivatives of the sum of its elements.
- Gradients accumulate across calls on fresh graphs using the same parameters. Call `zeroGrad()` before a training step when you want only that step's contribution. After a reset, `fetchGrad()` returns a zero-filled snapshot until backward contributes a gradient. When that contribution matches the existing buffer layout, it can overwrite the storage. Later contributions add to it.
- Perform parameter updates after backward. Some derivatives read the forward input or output through a shared handle, so mutating those tensors between forward and backward can change the derivative.
- Backward follows operations on `Tensor`. Working on a `TensorMeta` snapshot, such as calling `loss.fetchData().sum()` for logging, leaves that calculation outside the graph.
