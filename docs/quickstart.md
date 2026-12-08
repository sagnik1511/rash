# Quickstart

[Documentation](index.md) · [Architecture](architecture.md) · [Development](development.md)

RASH is a header-only library with a C++17 baseline, C++20 support, and an OpenBLAS dependency. Install a compiler, OpenBLAS, and `pkg-config`. The CMake workflow also requires CMake 3.21 or newer. Run the examples from the repository root.

| Environment | Language mode | Verification |
| --- | --- | --- |
| macOS arm64, Homebrew GCC 14 or Apple Clang 21 | C++20 and C++17 | Locally tested with OpenBLAS 0.3.29. |
| Ubuntu 24.04, GCC and Clang | C++20, plus GCC C++17 | Covered by the C++ workflow. See the [release record](releases/0.0.0.11.md#validation) for run status. |
| Windows, MSYS2 UCRT64 with GCC | C++17 and C++20 | Makefile regression checks configured in CI. |
| Ubuntu Docker test image | C++17 and C++20 | Covered by the Docker jobs. |

For a guided introduction, start with the [runnable tutorials](tutorials/index.md).

## Compile one source file

Use the Makefile for a single C++ source. It finds OpenBLAS, adds the RASH include path, and writes the executable under `build/bin/`. On macOS, run the [project launcher](#macos) as `./make`.

```sh
./make tests/aSimpleANNNetwork.cpp
OPENBLAS_NUM_THREADS=1 ./build/bin/aSimpleANNNetwork 20000
```

Pass a different `.cpp` path as the first argument to compile it. Use `OUTPUT` to choose the executable path. Plain `make` builds the ANN. With a source argument, `make compile path/to/example.cpp` builds that source directly. The Makefile uses C++20 by default. To compile and train with C++17, change `CXX_STANDARD ?= 20` to `CXX_STANDARD ?= 17` in the root Makefile and run the same commands. You can also pass `CXX_STANDARD=17` for a single build. Use `CXX` or `CXXFLAGS` to reuse a compiler and extra flags across builds.

### Control executable size

The normal build commands use compact linking on supported macOS, Linux, and Windows UCRT64 toolchains. For a build that preserves linker symbols, opt out with `SMALL=0` or `-DRASH_SMALL_BINARIES=OFF`.

```sh
make tests/aSimpleANNNetwork.cpp SMALL=0 OUTPUT=build/bin/ann-symbols

cmake -S . -B build/with-symbols -DCMAKE_BUILD_TYPE=Release -DRASH_SMALL_BINARIES=OFF
cmake --build build/with-symbols --target aSimpleANNNetwork
```

Compact linking uses your usual optimization level. If a CMake directory has cached `RASH_SMALL_BINARIES=OFF`, reconfigure it with `-DRASH_SMALL_BINARIES=ON` to enable compact linking. To also optimize code generation for size, append `-Os` to `CXXFLAGS` with Make or choose `-DCMAKE_BUILD_TYPE=MinSizeRel` with CMake. Programs that call matrix multiplication still link OpenBLAS. On Windows UCRT64, the Makefile adds `.exe` to the output name. See the [size comparison](performance.md#compact-executable-builds) for measured sizes and runtime.

### Linux

On Debian or Ubuntu, install the compiler, GNU Make, pkg-config, and OpenBLAS development headers. Then use the same positional source command from the repository root.

```sh
sudo apt install build-essential pkg-config libopenblas-dev
make tests/aSimpleANNNetwork.cpp
OPENBLAS_NUM_THREADS=1 ./build/bin/aSimpleANNNetwork 20000
```

### macOS

Install the Xcode Command Line Tools and the Homebrew packages `openblas` and `pkgconf`. From the repository root, run the launcher with the source path.

```sh
./make tests/aSimpleANNNetwork.cpp
```

`./make` starts GNU Make directly from the standalone tools when they are installed, so it can bypass a broken system `make` launcher. The Makefile uses Homebrew GCC 14 when available and falls back to Clang. It configures the macOS compatibility flags and finds Homebrew OpenBLAS. You can still select a compiler with `CXX`. Pass `compile` before a source path if you prefer that spelling.

For CMake builds, set the compiler when configuring a fresh build directory. With Homebrew GCC 14, set `CXX=g++-14` and include `-D_Alignof=alignof` in `CXXFLAGS`. Export the OpenBLAS pkg-config path if Homebrew's package metadata is outside the search path.

```sh
export PKG_CONFIG_PATH="$(brew --prefix openblas)/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
```

### Windows

Install [MSYS2](https://www.msys2.org/) and open its [UCRT64 environment](https://www.msys2.org/docs/environments/). Use that shell to install the compiler and OpenBLAS, build the program, and run it. The UCRT64 shell puts the dependency DLLs on `PATH`.

```sh
pacman -S --needed make mingw-w64-ucrt-x86_64-gcc \
  mingw-w64-ucrt-x86_64-pkgconf mingw-w64-ucrt-x86_64-openblas
make tests/aSimpleANNNetwork.cpp
OPENBLAS_NUM_THREADS=1 ./build/bin/aSimpleANNNetwork.exe 20000
```

The Makefile adds `.exe` to Windows outputs. Package details are available for [GCC](https://packages.msys2.org/packages/mingw-w64-ucrt-x86_64-gcc), [pkgconf](https://packages.msys2.org/packages/mingw-w64-ucrt-x86_64-pkgconf), and [OpenBLAS](https://packages.msys2.org/packages/mingw-w64-ucrt-x86_64-openblas).

## Build the next-token experiment

If you have the next-token experiment in your checkout, run
`make next-token` from the repository root. It builds
`trainNextTokenPrediction` and `evalNextTokenPrediction` under
`build/next-token/`. The target configures CMake in C++20 by default and
uses the installed OpenBLAS, Arrow, and Parquet C++ libraries.

On macOS with Homebrew, install the Arrow and Parquet C++ packages with
`brew install apache-arrow`. For a custom installation, set
`CMAKE_PREFIX_PATH` to its installation prefix.

The target uses CMake's platform compiler on the first configuration.
On macOS this is normally Apple Clang, which matches the C++ libraries
shipped with common Arrow packages. If you set `CXX`, use a compiler
compatible with your Arrow build and a fresh build directory.

Run `make next-token-toy` to build the toy version under
`build/next-token-toy/`. It needs CMake and OpenBLAS. On Windows, use the
UCRT64 shell and add `.exe` when invoking the binaries.

## Run the ANN example

On Debian or Ubuntu, install `g++`, `cmake`, `pkg-config`, and `libopenblas-dev`. Then build and run:

```sh
cmake -S . -B build/cpp17 -DCMAKE_BUILD_TYPE=Release
cmake --build build/cpp17 --target aSimpleANNNetwork
OPENBLAS_NUM_THREADS=1 ./build/cpp17/aSimpleANNNetwork 20000
```

CMake defaults to C++17. For a C++20 build, configure a fresh directory with `-B build/cpp20 -DCMAKE_CXX_STANDARD=20`.

The example trains a two-layer [network](api/networks.md#network-and-linear) to approximate `sin(x)` using [SGD](api/training.md#optimizers) over the full dataset. It prints the sum of squared errors every 1,000 steps and at the final step. Pass a positive iteration count for a short smoke run, or omit it to use the default configured in `tests/aSimpleANNNetwork.cpp`. Weight initialization and data order are randomized.

![One ANN step. The code reuses inputs and parameters, clears parameter gradients, runs the forward pass, backpropagates from squared errors, and updates the parameters.](diagrams/training-loop.svg)

## Use RASH in your own program

Include a RASH header in your source. Use `rash/rash.hpp` for the full API or a focused header such as `rash/tensor.hpp` for tensor operations. RASH is header-only, so the compiler reads the header and compiles the operations your program uses into the executable. Compact linking keeps this include workflow.

For a direct build, add the repository root to your include search path and link OpenBLAS. With CMake, add the checkout via `add_subdirectory(path/to/rash)` and link your executable with `target_link_libraries(my_app PRIVATE RASH::rash)`. The build setup still requires the OpenBLAS development files because the tensor headers include CBLAS declarations.

At runtime, the system loads the OpenBLAS shared library when it appears in the executable's dynamic dependencies. Code that uses matrix multiplication needs that dependency. An executable that contains only elementwise tensor operations may drop it with compact linking. On macOS, check the linker's result with `otool -L`.

```cpp
#include <iostream>
#include "rash/rash.hpp"

int main() {
    rash::Tensor x(3.0, true, "x");
    auto loss = x.pow(2);
    loss.backward();
    std::cout << static_cast<double>(x.fetchData()) << ' '
              << static_cast<double>(x.fetchGrad()) << '\n';  // 3 6
}
```

Use `requiresGrad = false` for inference inputs and constants that do not need gradients. Inference skips backward graph recording when all operands have gradients disabled. Each backward pass consumes its recorded graph. To train again, clear parameter gradients, build a fresh graph, call backward, and then update the parameters. See the [gradient contract](architecture.md#gradient-contract).

For training, see the [loss functions](api/training.md#loss-functions) and [model checkpoints](api/networks.md#save-and-load-a-checkpoint). The focused [classification metrics headers](api/metrics.md#classification-metrics) compile with the standard library alone.

For file-only programs, the built-in [file-reader headers](api/file-readers.md#file-readers) and `rash/dataLoader.hpp` compile with the standard library alone. See the [dataset tutorial](tutorials/07-dataset-files.md) for connecting an on-disk dataset to batches and enabling JPEG or PNG.

## Train, save, and evaluate a classifier

This example fits a two-class `Linear` model on four rows, saves its learned state, and reloads it into a fresh model. It reports accuracy on those same four rows. Use held-out data to measure how a model generalizes.

Save this as `build/quickstart_classifier.cpp` from the repository root.

```cpp
#include <iostream>
#include <vector>

#include "rash/rash.hpp"

int main() {
    const rash::Tensor input({-2.0, -1.0, 1.0, 2.0}, {4, 1}, false, "input");
    const std::vector<int> labels{0, 0, 1, 1};
    rash::nn::Linear model(1, 2);
    model.weight().updateData(rash::TensorMeta({0.0, 0.0}, {1, 2}));
    rash::nn::SGD optimizer(model.parameters(), 0.1);

    model.train();
    for (int step = 0; step < 20; ++step) {
        optimizer.zeroGrad();
        const auto logits = model(input);
        auto loss = rash::nn::criterion::crossEntropy(logits, labels);
        loss.backward();
        optimizer.step();
    }

    model.infer();
    const auto trained = model(input).fetchData();
    const char* checkpoint = "build/quickstart_classifier.rash";
    rash::nn::saveModel(model, checkpoint);

    rash::nn::Linear restored(1, 2);
    rash::nn::loadModel(restored, checkpoint);
    restored.infer();
    const auto scores = restored(input).fetchData();
    const auto predictions = rash::metrics::predictClasses(scores.rawData, 2);
    const auto counts = rash::metrics::confusionMatrix(predictions, labels, 2);

    std::cout << "Restored logits match " << std::boolalpha
              << (trained.rawData == scores.rawData) << '\n';
    std::cout << rash::metrics::correctCount(counts) << '/' << counts.samples()
              << " correct\n";
}
```

```sh
mkdir -p build
make build/quickstart_classifier.cpp
OPENBLAS_NUM_THREADS=1 ./build/bin/quickstart_classifier
```

```text
Restored logits match true
4/4 correct
```

The model returns raw logits. Training passes them to cross-entropy and records a graph for `backward()`. Call `infer()` before evaluation so subsequent model calls skip recording a graph. Class prediction takes the highest score in each row. For larger datasets, see the [batching tutorial](tutorials/06-batching.md) and [file readers](tutorials/07-dataset-files.md). For weighted objectives, follow the [loss tutorial](tutorials/09-losses.md). For checkpointing BatchNorm and reporting metrics across partial batches, follow the [model evaluation tutorial](tutorials/10-checkpoints-and-metrics.md).

## Read Parquet files

Install Apache Arrow and Parquet C++ development libraries, configure with `-DRASH_ENABLE_PARQUET=ON`, and link your CMake target to `RASH::parquet`. The [Parquet tutorial](tutorials/07-dataset-files.md#batch-parquet-rows) shows a complete program that batches projected columns into tensors.

## Run on an NVIDIA GPU

The [CUDA tutorial](tutorials/12-cuda.md) shows how to enable the optional backend, move a model and data, and compare CPU and CUDA performance on Colab. The default Makefile and CMake builds target the CPU.

## Run tests in Docker

The optional Ubuntu image builds RASH and the tests in C++17 mode by default. It runs CTest when started.

```sh
docker build -t rash-test .
docker run --rm rash-test
```

To build the C++20 image, use `docker build --build-arg RASH_CXX_STANDARD=20 -t rash-test .`. To run just the ANN inside the image, use `docker run --rm -e OPENBLAS_NUM_THREADS=1 rash-test ./build/aSimpleANNNetwork 20000`.
