# Documentation

<div class="rash-brand-hero">
  <img class="rash-light-art" src="assets/brand/glacier-light.svg" width="1120" height="280"
       alt="RASH — Robust Algebraic System for Hypercomputing">
  <img class="rash-dark-art" src="assets/brand/graphite-dark.svg" width="1120" height="280"
       alt="RASH — Robust Algebraic System for Hypercomputing">
</div>

**RASH** stands for **Robust Algebraic System for Hypercomputing**. It is a high-performance C++ tensor and autograd library for scientific computing. It combines contiguous CPU tensors, OpenBLAS-backed matrix multiplication, and a small reverse-mode differentiation engine.

## What you can build

| Feature | Where to start |
| --- | --- |
| **Tensors and autograd** with slicing, permutation, and differentiable reshape | [Tensor shapes](tutorials/01-tensors.md#reshape-without-reordering) and [gradient flow](tutorials/02-autograd.md) |
| **Data pipelines** that batch tensors from CSV, text, images, and audio. PNG and JPEG use the optional image adapter. MP3 and M4A use FFmpeg. Parquet uses Apache Arrow | [Dataset files and transforms](tutorials/07-dataset-files.md) |
| **Neural networks** with Linear, Conv2d, multi-head attention, BatchNorm, and Dropout | [Network layers](tutorials/08-layers.md) |
| **Training and evaluation** with SGD or Adam, weighted losses in `rash::nn::criterion`, and standalone classification metrics | [Combine losses](tutorials/09-losses.md) and [evaluate a model](tutorials/10-checkpoints-and-metrics.md) |
| **Model checkpoints** that restore named parameters and persistent buffers such as BatchNorm's running statistics | [Restore a trained model](tutorials/10-checkpoints-and-metrics.md#train-and-save-the-model) |

See the [pending 0.0.0.18 release](releases/0.0.0.18.md) for the working-tree changes and verification record.

## Find a guide

| Goal | Guide |
| --- | --- |
| Build a first program, find the macOS GCC command, or run the ANN in Docker | [Quickstart](quickstart.md) |
| Build tensors, follow gradients, and train a model step by step | [Tutorials](tutorials/index.md) |
| See what a tensor owns, where BLAS runs, and how branches meet in backward | [Architecture](architecture.md) |
| Look up public APIs | [API reference](api.md) |
| Choose and run checks for a change | [Development](development.md) |
| Distinguish memory retention, allocation volume, and resident memory | [Performance and memory](performance.md) |
| Read release changes and verification status | [Releases](releases/index.md) |

The diagrams follow the code from [tensor operations](architecture.md#runtime-boundaries) through [backward](architecture.md#reverse-mode-autograd) and [one training step](quickstart.md#run-the-ann-example).
