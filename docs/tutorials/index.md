# Tutorials

[Documentation](../index.md) · [Quickstart](../quickstart.md) · [API reference](../api.md)

Work through these short programs to learn RASH. The CPU lessons include runnable C++ examples and expected output. The CUDA lesson includes commands to build, test, and benchmark on an NVIDIA GPU.

| Lesson | What you will do |
| --- | --- |
| [Tensors and shapes](01-tensors.md) | Broadcast and multiply matrices, reduce a row, and track gradients through slicing, permutation, and reshape. |
| [Following gradients](02-autograd.md) | Trace two branches through a shared tensor and reset gradients before the next pass. |
| [Activations and probabilities](03-activations.md) | Apply Softmax to a batch and backpropagate a weighted score. |
| [Train a linear model](04-training.md) | Fit a line with a `Network` subclass, update its parameters, and run inference. |
| [Why training improves predictions](11-why-training-works.md) | Fit a quadratic and see how individual inputs, gradients, and optimizer steps shape the predictions. |
| [Run a RASH model on CUDA](12-cuda.md) | Move a model and tensors to the GPU, then compare CPU and CUDA training and inference in Colab. |
| [Differentiate tensor math](05-tensor-math.md) | Differentiate fractional powers, exponentials, and logarithms, then backpropagate through broadcasted angles. |
| [Train in batches](06-batching.md) | Fetch samples on demand and train a linear model on full and partial batches. |
| [Read dataset files](07-dataset-files.md) | Read CSV, Parquet, image, audio, and text files and feed samples to a batch. |
| [Build with neural network layers](08-layers.md) | Compose Conv2d, BatchNorm, and Dropout, resize and reshape feature maps, build token features, and train a Conv1d–Gru sequence model. |
| [Choose and combine loss functions](09-losses.md) | Use regression or classification losses and backpropagate once through a weighted objective. |
| [Restore a model and evaluate it in batches](10-checkpoints-and-metrics.md) | Restore a checkpoint with BatchNorm statistics, then accumulate classification counts and sample-weighted loss. |

## Build and run a lesson

Install a C++17 or C++20 compiler, OpenBLAS, and `pkg-config`. Run these commands from the RASH repository root. Save the C++ block for the example you want to run as `build/tutorials/main.cpp` before compiling.

```sh
mkdir -p build/tutorials
make build/tutorials/main.cpp OUTPUT=build/tutorials/lesson
OPENBLAS_NUM_THREADS=1 ./build/tutorials/lesson
```

The Makefile defaults to C++20. To build the lessons in C++17, change `CXX_STANDARD ?= 20` to `CXX_STANDARD ?= 17` in the root Makefile, or pass `CXX_STANDARD=17` for one build. Set `CXX` to select `g++-14` or `clang++`. See the [Linux](../quickstart.md#linux), [macOS](../quickstart.md#macos), or [Windows](../quickstart.md#windows) setup. In the Windows UCRT64 shell, run `./build/tutorials/lesson.exe`.

[Start with tensors and shapes](01-tensors.md)
