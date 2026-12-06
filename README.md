# RASH

RASH is a header-only C++ library for CPU tensor operations and automatic differentiation. It started as a way to learn how tensor libraries and neural network training work from the inside. Its matrix multiplication uses a CBLAS implementation such as OpenBLAS.

## Start here

| I want to | Read |
| --- | --- |
| Compile a first program or run the ANN example | [Quickstart](docs/quickstart.md) |
| Learn RASH by building and running examples | [Tutorials](docs/tutorials/index.md) |
| Understand tensor storage, forward execution, and gradients | [Architecture](docs/architecture.md) |
| Look up tensor and activation methods | [API reference](docs/api.md) |
| Build and run the tests or contribute a change | [Development](docs/development.md) |
| Investigate allocation counts or memory growth | [Performance and memory](docs/performance.md) |
| Orient a contributor or coding agent | [Project context](CONTEXT.md) and [project memory](MEMORY.md) |
| Read release changes and verification status | [Releases](docs/releases/index.md) |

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

C++17 is the minimum and default. Use `-DCMAKE_CXX_STANDARD=20` to build in C++20 mode. Link against OpenBLAS or use the CMake target `RASH::rash`. The [quickstart](docs/quickstart.md) covers direct compiler commands and the test suite.

## Documentation site

The [documentation index](docs/index.md) maps the guides to common tasks. Preview the Zensical site locally with the [documentation build commands](docs/development.md#build-the-documentation).

## Contributing

Issues and pull requests are welcome. For major changes, open an issue first to discuss the approach. See the [development guide](docs/development.md) for the current verification workflow.

RASH is [MIT licensed](LICENSE) and was inspired by PyTorch.
