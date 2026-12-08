<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/brand/graphite-dark.svg">
    <img src="docs/assets/brand/glacier-light.svg" alt="RASH — Robust Algebraic System for Hypercomputing" width="1120">
  </picture>
</h1>

**RASH** stands for **Robust Algebraic System for Hypercomputing**. It is a high-performance C++ tensor and autograd library for scientific computing. The library is header-only. It started as a way to learn how tensor libraries and neural network training work from the inside. Its matrix multiplication uses a CBLAS implementation such as OpenBLAS.

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce) and (prefers-color-scheme: dark)" srcset="docs/assets/brand/logo-graphite.png">
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/brand/logo-glacier.png">
    <source media="(prefers-color-scheme: dark)" type="image/webp" srcset="docs/assets/brand/ribbon-graphite-readme.webp">
    <source type="image/webp" srcset="docs/assets/brand/ribbon-glacier-readme.webp">
    <img src="docs/assets/brand/logo-glacier.png" alt="RASH ribbon logo" width="192" height="192">
  </picture>
</p>

## Features

- **Tensor operations.** CPU tensors, reverse-mode autograd, broadcasting, matrix multiplication, slicing, permutation, and differentiable reshape. [Tensor guide](docs/tutorials/01-tensors.md)
- **Data pipelines.** Indexed batching, file readers for CSV, text, images, audio, and optional Parquet, and preprocessing such as area image resize. [Dataset guide](docs/tutorials/07-dataset-files.md)
- **Neural networks.** Linear, convolution, multi-head attention, BatchNorm, and Dropout, with training and inference modes. [Layer guide](docs/tutorials/08-layers.md)
- **Training and evaluation.** SGD and Adam, chainable losses under `rash::nn::criterion`, and standalone classification metrics under `rash::metrics`. [Train, save, and evaluate a classifier](docs/quickstart.md#train-save-and-evaluate-a-classifier)
- **Model checkpoints.** Save and restore parameters and persistent buffers, including BatchNorm running statistics. [Checkpoint API](docs/api/networks.md#save-and-load-a-checkpoint)

## Start here

| I want to | Read |
| --- | --- |
| Compile a first program or run the ANN example | [Quickstart](docs/quickstart.md) |
| Learn RASH by building and running examples | [Tutorials](docs/tutorials/index.md) |
| Understand tensor storage, forward execution, and gradients | [Architecture](docs/architecture.md) |
| Look up public APIs | [API reference](docs/api.md) |
| Build and run the tests or contribute a change | [Development](docs/development.md) |
| Investigate allocation counts or memory growth | [Performance and memory](docs/performance.md) |
| Orient a contributor or coding agent | [Project context](CONTEXT.md) and [project memory](MEMORY.md) |
| Read release changes and verification status | [Releases](docs/releases/index.md) |
| Find RASH logos and banners | [Brand assets](docs/branding.md) |

## Your first tensor

```cpp
#include <iostream>
#include "rash/rash.hpp"

int main() {
    rash::Tensor x(3.0, true, "x");
    auto loss = x.pow(2);
    loss.backward();
    std::cout << static_cast<double>(x.fetchGrad()) << '\n';  // 6
}
```

C++17 is the minimum and CMake default. The single-file Makefile defaults to C++20. Link against OpenBLAS or use the CMake target `RASH::rash`. The [quickstart](docs/quickstart.md) covers direct compiler commands and the test suite.

## Documentation site

The [documentation index](docs/index.md) maps the guides to common tasks. Preview the Zensical site locally with the [documentation build commands](docs/development.md#build-the-documentation).

## Contributing

Issues and pull requests are welcome. For major changes, open an issue first to discuss the approach. See the [development guide](docs/development.md) for the current verification workflow.

RASH is [MIT licensed](LICENSE) and was inspired by PyTorch.
