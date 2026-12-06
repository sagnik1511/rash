# Tutorials

[Documentation](../index.md) · [Quickstart](../quickstart.md) · [API reference](../api.md)

Work through four small programs to learn RASH. Each lesson contains a complete C++ source file and shows the expected output.

| Lesson | What you will do |
| --- | --- |
| [Tensors and shapes](01-tensors.md) | Store a matrix, broadcast a bias, and multiply matrices. |
| [Following gradients](02-autograd.md) | Trace two branches through a shared tensor and reset gradients before the next pass. |
| [Activations and probabilities](03-activations.md) | Apply Softmax to a batch and backpropagate a weighted score. |
| [Train a linear model](04-training.md) | Fit a line end to end with a forward pass, backward pass, and parameter updates. |

## Build and run a lesson

Install a C++17 or C++20 compiler, OpenBLAS, and `pkg-config`. Run these commands from the RASH repository root. Save the lesson's C++ block as `build/tutorials/main.cpp` before compiling.

```sh
mkdir -p build/tutorials
g++ -std=c++17 -O2 -I. build/tutorials/main.cpp \
  $(pkg-config --cflags-only-I --libs openblas) -o build/tutorials/lesson
OPENBLAS_NUM_THREADS=1 ./build/tutorials/lesson
```

Use `-std=c++20` to build the same lesson in C++20 mode. If your compiler is installed as `g++-14` or `clang++`, substitute that executable. For the Homebrew OpenBLAS path and local GCC workaround, see the [macOS setup](../quickstart.md#macos).

[Start with tensors and shapes](01-tensors.md)
