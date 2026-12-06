# Project context

[Project overview](README.md) · [Architecture](docs/architecture.md) · [Development](docs/development.md) · [Project memory](MEMORY.md)

RASH is a small CPU tensor and reverse-mode autodiff library. The headers are the implementation. Users compile a program that includes `rash/rash.hpp` and link against a CBLAS provider. The examples use OpenBLAS and build independently. CMake defaults to C++17, supports C++20, and exposes the `RASH::rash` interface target.

## Where to start

| Change area | Start here |
| --- | --- |
| Tensor semantics, shape checks, layout, reductions, or BLAS dispatch | `rash/tensorMeta.hpp` |
| Graph lifecycle, gradient propagation, or public tensor behavior | `rash/tensor.hpp` |
| Activation values or saved masks | `rash/nn/activation.hpp` |
| Long-running loops and output behavior | `tests/aSimpleANNNetwork.cpp` and [optimization demos](docs/development.md#run-the-test-programs) |
| Expected derivatives, object lifetimes, or batched products | `tests/tensorRegression.cpp` |

## Contracts to preserve

- `Tensor` aliases share an implementation. `TensorMeta` owns contiguous row-major doubles, and data and gradient fetches return snapshots.
- Inference operations skip graph recording. Recorded nodes can own operands, including constants whose values are needed for derivatives. Callbacks must avoid owning their own result.
- Backward waits for every downstream edge, including repeated edges to one operand. The graph is consumed after backward. Rebuild it for the next training step.
- `Tensor::backward()` seeds all root elements with one. Reductions on detached metadata are ordinary arithmetic. Broadcasting gradients must accumulate into the original operand shape.
- Parameter updates happen after backward. A gradient formula may read current values through an operand handle.

Use [project memory](MEMORY.md) for prior evidence and verification limits. Confirm the current checkout before treating an earlier result as current.
