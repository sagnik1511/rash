# Quickstart

[Documentation](index.md) · [Architecture](architecture.md) · [Development](development.md)

RASH is a header-only library with a C++17 baseline, C++20 support, and an OpenBLAS dependency. Install a compiler, OpenBLAS, and, for the CMake workflow, CMake 3.21 or newer and `pkg-config`. Run the examples from the repository root.

| Environment | Language mode | Verification |
| --- | --- | --- |
| macOS arm64, Homebrew GCC 14 or Apple Clang 21 | C++20 and C++17 | Locally tested with OpenBLAS 0.3.29. |
| Ubuntu 24.04, GCC and Clang | C++20, plus GCC C++17 | Covered by the C++ workflow. See the [release record](releases/0.0.0.11.md#validation) for run status. |
| Ubuntu Docker test image | C++17 and C++20 | Covered by the Docker jobs. |

For a guided introduction, start with the [runnable tutorials](tutorials/index.md).

## Run the ANN example

On Debian or Ubuntu, install `g++`, `cmake`, `pkg-config`, and `libopenblas-dev`. Then build and run:

```sh
cmake -S . -B build/cpp17 -DCMAKE_BUILD_TYPE=Release
cmake --build build/cpp17 --target aSimpleANNNetwork
OPENBLAS_NUM_THREADS=1 ./build/cpp17/aSimpleANNNetwork 20000
```

The default is C++17. For a C++20 build, configure a fresh directory with `-B build/cpp20 -DCMAKE_CXX_STANDARD=20`.

The example trains a two-layer network to approximate `sin(x)`. It prints the sum of squared errors every 1,000 steps and at the final step. Pass a positive iteration count for a short smoke run, or omit it to use the default configured in `tests/aSimpleANNNetwork.cpp`. Weight initialization and data order are randomized.

![One ANN step. The code reuses inputs and parameters, clears parameter gradients, runs the forward pass, backpropagates from squared errors, and updates the parameters.](diagrams/training-loop.svg)

### macOS

With Homebrew OpenBLAS, export its pkg-config path before running CMake:

```sh
export PKG_CONFIG_PATH="$(brew --prefix openblas)/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
```

To compile the example directly with Homebrew GCC 14:

```sh
mkdir -p build
openblas_prefix="$(brew --prefix openblas)"
g++-14 -std=c++20 -O3 \
  -I"$openblas_prefix/include" tests/aSimpleANNNetwork.cpp \
  -L"$openblas_prefix/lib" -lopenblas -o build/rash-ann
OPENBLAS_NUM_THREADS=1 ./build/rash-ann 20000
```

If Apple's tool lookup or a GCC 14 SDK header fails on your installation, the verified local workaround was to prefix the GCC command with `DEVELOPER_DIR=/Library/Developer/CommandLineTools` and add `-D_Alignof=alignof`. For the CMake workflow on that setup, export `DEVELOPER_DIR` for both configure and build, select `CXX=g++-14` before configuring, and pass that definition through `-DCMAKE_CXX_FLAGS=-D_Alignof=alignof` in a fresh build directory.

## Use RASH in your own program

Include `rash/rash.hpp`. For a direct build, add the repository root to your include search path and link OpenBLAS. With CMake, you can add the checkout via `add_subdirectory(path/to/rash)` and link your executable with `target_link_libraries(my_app PRIVATE RASH::rash)`.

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

## Run tests in Docker

The optional Ubuntu image builds RASH and the tests in C++17 mode by default. It runs CTest when started.

```sh
docker build -t rash-test .
docker run --rm rash-test
```

To build the C++20 image, use `docker build --build-arg RASH_CXX_STANDARD=20 -t rash-test .`. To run just the ANN inside the image, use `docker run --rm -e OPENBLAS_NUM_THREADS=1 rash-test ./build/aSimpleANNNetwork 20000`.
