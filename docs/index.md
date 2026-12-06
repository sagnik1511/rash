# Documentation

<div class="rash-brand-hero">
  <img class="rash-light-art" src="assets/brand/glacier-light.svg" width="1120" height="280"
       alt="RASH — Robust Algebraic System for Hypercomputing">
  <img class="rash-dark-art" src="assets/brand/graphite-dark.svg" width="1120" height="280"
       alt="RASH — Robust Algebraic System for Hypercomputing">
</div>

**RASH** stands for **Robust Algebraic System for Hypercomputing**. It is a high-performance C++ tensor and autograd library for scientific computing. It combines contiguous CPU tensors, OpenBLAS-backed matrix multiplication, and a small reverse-mode differentiation engine.

| Goal | Guide |
| --- | --- |
| Build a first program, find the macOS GCC command, or run the ANN in Docker | [Quickstart](quickstart.md) |
| Build tensors, follow gradients, and train a model step by step | [Tutorials](tutorials/index.md) |
| See what a tensor owns, where BLAS runs, and how branches meet in backward | [Architecture](architecture.md) |
| Look up tensor and activation methods | [API reference](api.md) |
| Choose and run checks for a change | [Development](development.md) |
| Distinguish memory retention, allocation volume, and resident memory | [Performance and memory](performance.md) |
| Read release changes and verification status | [Releases](releases/index.md) |

The diagrams follow the code from [tensor operations](architecture.md#runtime-boundaries) through [backward](architecture.md#reverse-mode-autograd) and [one training step](quickstart.md#run-the-ann-example).
