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

CTest runs four standalone examples, three tensor test suites, an optimizer suite, a classification metrics suite, network, layer, and checkpoint suites, a data loader suite, four file-reader suites with image, audio, and text transform checks, and a two-source-file header integration test. The ANN smoke test uses 20,000 steps. You can pass a different positive step count to the ANN executable. CTest runs plotting demos in separate directories under `test-runs/`, where they write `data.dat` and `plot.gnu`. They also generate `plot.png` when `gnuplot` is installed.

Every test source directly includes at least one public RASH header. Use the narrow header for the API under test, such as `rash/tensor.hpp`, or use the umbrella header `rash/rash.hpp`. CMake checks the registered sources, including both files in the header integration test. The positional Makefile checks sources under `tests/` before compiling.

| Change | Checks to prioritize |
| --- | --- |
| Graph ownership, branching, or accumulation | `tensorTests` and `tensorRegression`. Check one-shot backward, fresh graph accumulation, abandoned outputs, and repeated operands. |
| Layout, reductions, broadcasting, or BLAS | `tensorMetaTests` and `tensorRegression`. Check shapes, values, invalid inputs, and empty or independently broadcast batches. Run `tensorTests` for gradient scattering through slices and inverse permutation. |
| Activation or training-step behavior | `tensorTests`, `tensorRegression`, and `aSimpleANNNetwork`. ANN completion is a smoke test with randomized initialization. |
| Optimizer updates and state | `optimizerTests` checks gradient retention, aliased parameters, momentum, Adam bias correction, and invalid settings. |
| Training losses | `layerTests` checks scalar values, backward scaling, shared predictions in combined objectives, finite differences, fixed targets, stable logits, and invalid inputs. |
| Classification evaluation | `metricsTests` checks batch aggregation, confusion orientation, class ties, optional loss, and invalid input. |
| Data loading | `dataLoaderTests` checks lazy reads, partial batches, resizing, exhaustion, and retry behavior, as well as stacked tensor shapes and values, partial tensor batches, and mismatched sample shapes. The CSV, image, audio, and text suites decode real fixture files and check values and errors. |
| Network modules and forward modes | `networkTests` checks parameter ownership and inference scope. `layerTests` checks convolution, attention, normalization, dropout, pooling, shape transforms, embedding lookup, and recurrent values, state gradients, and graph lifetimes. `checkpointTests` checks persistence and invalid file handling. |
| Headers and build integration | `headerLink`. It includes public headers in separate source files and links both into one executable. |
| Memory or throughput | Use a matched before/after workload and report the compiler, BLAS thread count, tensor shapes, and metric. See [Performance](performance.md). |
| Documentation | Build the Zensical site in strict mode and check the changed guide links and diagrams. |

### Run just the dataset tests

```sh
cmake --build build/cpp17 --target dataLoaderTests csvFileTests imageFileTests audioFileTests textFileTests
ctest --test-dir build/cpp17 -L '^dataloader$' --output-on-failure
```

### Test the optional MP3 and M4A reader

Install FFmpeg 5.1 or newer and its development headers. The test fixture generator uses the FFmpeg command-line tool with its libmp3lame, AAC, and ALAC encoders.

```sh
cmake -S . -B build/ffmpeg -DRASH_ENABLE_FFMPEG_AUDIO=ON
cmake --build build/ffmpeg --target compressedAudioTests
ctest --test-dir build/ffmpeg -R '^compressedAudioTests$' --output-on-failure
```

### Test the optional Parquet reader

Install the Apache Arrow and Parquet C++ development packages, then run:

```sh
cmake -S . -B build/parquet -DRASH_ENABLE_PARQUET=ON -DCMAKE_CXX_STANDARD=20
cmake --build build/parquet --target parquetFileTests
ctest --test-dir build/parquet -R '^parquetFileTests$' --output-on-failure
```

The suite writes and reads real Parquet files using Arrow. It checks projection, typed and null values, row-group seeking, and tensor batches.

### Test text tokenization

The built-in tokenizer is part of the dataset tests.

```sh
cmake -S . -B build/tokenizer -DCMAKE_CXX_STANDARD=17
cmake --build build/tokenizer --target tokenizerTests
ctest --test-dir build/tokenizer -R '^tokenizerTests$' --output-on-failure
```

Use a separate build directory and `-DCMAKE_CXX_STANDARD=20` to check C++20.

### Run just the network tests

```sh
cmake --build build/cpp17 --target networkTests layerTests checkpointTests
ctest --test-dir build/cpp17 -L '^network$' --output-on-failure
```

### Run just the optimizer tests

```sh
cmake --build build/cpp17 --target optimizerTests
ctest --test-dir build/cpp17 -L '^optimizer$' --output-on-failure
```

### Run just the tensor tests

```sh
ctest --test-dir build/cpp17 -L '^tensor$' --output-on-failure
```

`tensorMetaTests` tests storage and numerical operations directly. `tensorTests` checks the public tensor API and compares analytical gradients with central finite differences for composed arithmetic, fractional powers, unary math, broadcasted `atan2()`, batched matmul, and Softmax. The numerical checks use fixed inputs and nonuniform output weights to exercise backward beyond the all-ones seed. `tensorRegression` preserves earlier named regressions, including graph lifetime, activation behavior, and in-place parameter updates.

For a single-file build, use [the Makefile](quickstart.md#compile-one-source-file):

```sh
./make tests/tensorMetaTests.cpp tests/tensorTests.cpp
OPENBLAS_NUM_THREADS=1 ./build/bin/tensorMetaTests
OPENBLAS_NUM_THREADS=1 ./build/bin/tensorTests
```

For a sanitizer pass on a Clang setup that supports AddressSanitizer and UndefinedBehaviorSanitizer:

```sh
CXX=clang++ cmake -S . -B build/sanitized -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_CXX_FLAGS="-O1 -g -fsanitize=address,undefined"
cmake --build build/sanitized --target tensorMetaTests tensorTests tensorRegression
ctest --test-dir build/sanitized -L '^tensor$' --output-on-failure
```

## Test CUDA layers

With an NVIDIA runtime, configure with `-DRASH_ENABLE_CUDA=ON`, then build and run `cudaTensorTests`. This suite compares layer outputs, input and parameter gradients, and a composed training step against CPU results. It exercises train and inference modes, recurrent state, and invalid mixed-device calls. See the [Kaggle commands](tutorials/12-cuda.md#test-and-benchmark-on-kaggle).

## Compact build verification

Fresh CMake builds enable compact linking for executables that link `RASH::rash` on supported macOS, Linux, and MinGW toolchains. The Makefile enables it on the same platforms. Use `-DRASH_SMALL_BINARIES=OFF` or `SMALL=0` when you need linker symbols for debugging.

## Performance check before handoff

Run one `rash-opz` pass after each completed development change. Pick a workload that exercises the affected path and compare it with the pre-change baseline under matching conditions. Check runtime and memory where the path can affect them, and record the results and reproduction steps. If the change has no measurable workload or the comparison is blocked, record the reason. See [Performance and memory](performance.md#record-optimization-results).

## Release verification

1. Run CTest in both the C++17 baseline and C++20 modes, and the sanitizer pass. Check the language mode and compiler in each build directory.
2. Run the Docker test image if Docker is available. On GitHub, the C++ workflow checks Linux GCC and Clang, macOS Apple Clang, the tensor, metrics, optimizer, network, layer, checkpoint, and dataset suites in both language modes on Windows UCRT64, and both language modes in the Ubuntu Docker image. Record which checks ran locally and which are awaiting CI.
3. Build the docs in strict mode and verify the release page from the site navigation.
4. Add or update the [release record](releases/index.md) with changes, compatibility, verified checks, and any remaining rollout gates. Use a four-part version and record the actual implementation commit and date when available.

## Build the documentation

When a change adds or alters public tensor operations or training behavior, update any affected [tutorials](tutorials/index.md) and verify their expected output in both language modes.

Use Python 3.12 to match the GitHub Pages workflow. From the repository root:

```sh
python3 -m venv build/docs-venv
build/docs-venv/bin/python -m pip install -r requirements-docs.txt
build/docs-venv/bin/zensical build --clean --strict
```

The generated site is in `build/site/`. To preview it, run `build/docs-venv/bin/zensical serve --dev-addr 127.0.0.1:8504` and open the URL printed in the terminal. Edit Markdown in `docs/` and site navigation in `zensical.toml`. On pushes to `main`, the documentation workflow publishes to the existing `gh-pages` branch.

The repository and site use SVG diagrams. Keep any Graphviz source locally. Git ignores `.dot` files under `docs/diagrams/`. When a local source is available, regenerate its matching SVG as shown below.

```sh
dot -Tsvg docs/diagrams/backward.dot -o docs/diagrams/backward.svg
```

The tensor function plots share one Gnuplot source. Regenerate them from the repository root.

```sh
gnuplot docs/diagrams/tensor-functions.gnuplot
```

The augmentation figures use example outputs from the RASH transform functions. Generate their inputs and rebuild the figures from the repository root.

```sh
mkdir -p build/augmentation
c++ -std=c++17 -O2 -I. docs/diagrams/augmentation-examples.cpp -o build/augmentation/examples
build/augmentation/examples
gnuplot docs/diagrams/augmentation-audio.gnuplot
```
