# Development and verification

[Documentation](index.md) · [Quickstart](quickstart.md) · [Performance](performance.md) · [Releases](releases/index.md)

## Configure and test

From the repository root, with CMake 3.21 or newer, a C++ compiler, `pkg-config`, and the OpenBLAS development files installed. This uses the C++17 default.

```sh
cmake -S . -B build/cpp17 -DCMAKE_BUILD_TYPE=Release
cmake --build build/cpp17 --parallel
ctest --test-dir build/cpp17 --output-on-failure
```

Use a separate build directory to change compiler or language mode. Set `CXX=g++`, `CXX=clang++`, or an explicit compiler path before configuring. For the C++20 check, use `-B build/cpp20 -DCMAKE_CXX_STANDARD=20`. On macOS, see the [OpenBLAS and GCC setup](quickstart.md#macos).

CTest runs the five standalone examples or regressions plus a two-source-file header integration test. The ANN smoke test uses 20,000 steps. You can pass a different positive step count to the ANN executable. CTest runs plotting demos in separate directories under `test-runs/`, where they write `data.dat` and `plot.gnu`. They also generate `plot.png` when `gnuplot` is installed.

| Change | Checks to prioritize |
| --- | --- |
| Graph ownership, branching, or accumulation | `tensorRegression` and `aBitMoreComplexFunction`. Check abandoned outputs, repeated operands, and expected derivatives. |
| Layout, reductions, broadcasting, or BLAS | `tensorRegression` and `fairlyEasyMatmulOperationWithTensorMeta`. Check shapes, values, and invalid-input paths. |
| Activation or training-step behavior | `tensorRegression` and `aSimpleANNNetwork`. ANN completion is a smoke test with randomized initialization. |
| Headers and build integration | `headerLink`. It includes public headers in separate source files and links both into one executable. |
| Memory or throughput | Use a matched before/after workload and report the compiler, BLAS thread count, tensor shapes, and metric. See [Performance](performance.md). |
| Documentation | Build the Zensical site in strict mode and check the changed guide links and diagrams. |

For a sanitizer pass on a Clang setup that supports AddressSanitizer and UndefinedBehaviorSanitizer:

```sh
CXX=clang++ cmake -S . -B build/sanitized -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_CXX_FLAGS="-O1 -g -fsanitize=address,undefined"
cmake --build build/sanitized --target tensorRegression
ctest --test-dir build/sanitized -R '^tensorRegression$' --output-on-failure
```

## Release verification

1. Run CTest in both the C++17 baseline and C++20 modes, and the sanitizer pass. Check the language mode and compiler in each build directory.
2. Run the Docker test image if Docker is available. On GitHub, the C++ workflow checks Linux GCC and Clang, macOS Apple Clang, and both language modes in the Ubuntu Docker image. Record which checks ran locally and which are awaiting CI.
3. Build the docs in strict mode and verify the release page from the site navigation.
4. Add or update the [release record](releases/index.md) with changes, compatibility, verified checks, and any remaining rollout gates. Use a four-part version and record the actual implementation commit and date when available.

## Build the documentation

Use Python 3.12 to match the GitHub Pages workflow. From the repository root:

```sh
python3 -m venv build/docs-venv
build/docs-venv/bin/python -m pip install -r requirements-docs.txt
build/docs-venv/bin/zensical build --clean --strict
```

The generated site is in `build/site/`. To preview it, run `build/docs-venv/bin/zensical serve --dev-addr 127.0.0.1:8004` and open the URL printed in the terminal. Edit Markdown in `docs/` and site navigation in `zensical.toml`. On pushes to `main`, the documentation workflow publishes to the existing `gh-pages` branch.

Diagrams are stored as SVG for both the repository and the generated site. After editing a Graphviz source in `docs/diagrams/`, regenerate its matching SVG:

```sh
dot -Tsvg docs/diagrams/backward.dot -o docs/diagrams/backward.svg
```
