# Performance and memory

[Documentation](index.md) · [Architecture](architecture.md) · [Development](development.md)

## Identify what is growing

| Observation | Measure | Check |
| --- | --- | --- |
| A discarded result survives after its final handle is destroyed | Object lifetime | Hold a `std::weak_ptr` to the result's implementation and check whether it expires. The regression test covers inference output and an abandoned training graph. |
| A single operation creates large temporary buffers | Allocation events and buffer sizes | Use an isolated operation after setup. Count only the allocations inside the operation and inspect where the output and temporaries are created. |
| A long loop gradually uses more memory | Resident memory across several iteration counts | Compare the same workload, shape, build mode, and BLAS thread count. Check retained tensor handles, graph edges, and accumulated history. RSS includes allocator and library memory. |
| A training step is slow | Elapsed time per step at a fixed shape and thread count | Measure forward, backward, and output/logging separately when they could dominate different parts of the run. |

An inference result can be destroyed when its last handle goes away. A training result keeps operands alive for backward. If you intentionally keep a series of training results, their payloads and any unconsumed graphs can remain live. Keep just the scalar or summary values you actually need for logging.

## Reproduce a lifetime check

```cpp
#include <memory>
#include "rash/rash.hpp"

int main() {
    rash::Tensor input(2.0, false, "input");
    std::weak_ptr<rash::TensorImpl> output;
    {
        auto result = input + input;
        output = result.impl;
    }
    return output.expired() ? 0 : 1;
}
```

The fixed code exits successfully. The original callback captured its result strongly, which made the weak pointer remain live. An unreachable training branch hit the same ownership problem. `tests/tensorRegression.cpp` includes both checks.

## Record optimization results

Use the same benchmark for the baseline and the optimized build. Fix the input or seed, shape, iteration count, compiler and language mode, build flags, OpenBLAS version and thread count, and logging settings. Measure the affected phase separately when a whole-program timing would hide the change. For a timing comparison, record the number of runs and the statistic used. For memory growth, compare several iteration counts and distinguish current RSS, peak RSS, and allocation events.

Add a short entry to this guide for each optimization session. Include the revision or working-tree state, the reproduction command, the workload and environment, and the correctness checks that passed. Report each metric with units and both measurements.

| Workload | Metric | Baseline | After | Interpretation |
| --- | --- | ---: | ---: | --- |
| Operation or loop with fixed inputs | Elapsed time, RSS, or allocation count | Measured value | Measured value | Scope, variability, or tradeoff |

If the difference is within measurement noise, record that result. If a profile cannot run, state the blocker and mark the metric pending. Keep previous measurements tied to their original workload and revision.

## Recorded comparison

These measurements characterize one workload on one machine. Use them to understand the mechanisms and repeat the experiment with your own shapes when making performance claims.

The RSS probe built the same program against the original `5297697` headers and the revised headers. Each iteration zeroed a 256-element parameter's gradient, built a shared intermediate and an unused exponential branch, then backpropagated through a separate multiplication loss. The release build used Clang, OpenBLAS with one thread, and macOS `task_info` for RSS.

| Iteration | Original RSS | Revised RSS |
| ---: | ---: | ---: |
| 1,000 | 8.8 MiB | 2.17 MiB |
| 10,000 | 67.4 MiB | 2.20 MiB |
| 20,000 | 132.5 MiB | 2.20 MiB |

A separate release-build allocation probe on `512 × 512` double tensors counted 51 → 2 allocations for 2D matmul, 262,155 → 7 for transpose, and 40 → 3 for inference ReLU. Each revised operation made one payload-sized allocation. These counts describe allocation events during the operation. Measure peak RSS and elapsed time separately when comparing those metrics.

## CPU hot-path pass

The `0.0.0.12` candidate was compared with source commit `6c8ec5e` on macOS arm64 using Apple Clang 21, C++20, `-O3 -DNDEBUG`, and OpenBLAS 0.3.29 with one thread. The workloads use fixed values, no per-step logging, and a warmup before measurement. Times are medians of five separate runs per build, alternating the order. Allocation counts come from a separate build that counts C++ `operator new` calls, excluding OpenBLAS's internal allocations.

| Workload | Baseline ms | After ms | Baseline allocations | After allocations |
| --- | ---: | ---: | ---: | ---: |
| Two-layer training, 30,000 steps | 588.64 | 420.34 | 4,230,042 | 1,650,036 |
| Add a 512-element bias to 1,024 rows, 240 calls | 301.22 | 34.40 | 1,204 | 1,204 |
| Reduce a broadcast gradient of the same shape, 240 calls | 291.70 | 21.58 | 484 | 484 |
| Sum 1,024 rows of 512 elements, 240 calls | 519.20 | 95.10 | 1,682 | 722 |
| Plain 384 × 384 GEMM, 100 calls | 106.45 | 106.31 | 202 | 202 |
| Softmax with weighted backward on 256 × 128 logits, 500 calls | 182.06 | 113.77 | 14,006 | 10,006 |
| Discarded exponential branch, 20,000 steps | 42.67 | 38.96 | 580,007 | 420,007 |

The training workload's final loss checksum was identical in both builds. In a separate phase-timed run, the forward, backward, and update totals moved from 268.68, 288.03, and 29.01 ms to 214.33, 193.12, and 1.27 ms, respectively. These phase measurements use three runs and a separate timer around each phase.

The plain GEMM comparison was within observed timing variability. In the discarded-branch workload, resident memory stayed flat at approximately 2.30 MiB before and 2.25 MiB after, sampled at 1,000, 10,000, and 20,000 steps. The small RSS difference does not establish a peak-memory improvement.

### Reproduce the comparison

From the repository root, compile the same benchmark against the baseline headers and the current headers. The baseline macro selects the previous ANN weight layout and parameter update expression. Other workloads use the same public operations in both builds.

```sh
mkdir -p build/profile/base
git archive 6c8ec5e rash | tar -x -C build/profile/base
cxx=${CXX:-c++}
"$cxx" -std=c++20 -O3 -DNDEBUG -DRASH_BENCH_BASELINE -Ibuild/profile/base \
  benchmarks/profile.cpp $(pkg-config --cflags-only-I --libs openblas) -o build/profile/before
"$cxx" -std=c++20 -O3 -DNDEBUG -I. \
  benchmarks/profile.cpp $(pkg-config --cflags-only-I --libs openblas) -o build/profile/after
OPENBLAS_NUM_THREADS=1 build/profile/before training
OPENBLAS_NUM_THREADS=1 build/profile/after training
```

Use `broadcast`, `broadcast-gradient`, `reduce`, `matmul`, `softmax`, or `retention` to run the other workloads. Build separate binaries with `-DRASH_BENCH_ALLOCATIONS` for allocation counts. Use `training --phases` to collect phase timings. The retention workload reports RSS checkpoints on macOS. For local compiler setup, see [macOS](quickstart.md#macos).

## Optimizer API pass

This pass compared four direct `Tensor::applyGradient()` calls, as used in `b3fdb17`, with one grouped plain `SGD::step()` in the optimizer working tree. Both paths used the current headers, the same gradient clearing and update rules, and the deterministic two-layer ANN workload with 100 samples and 30,000 measured steps. The macOS arm64 build used Apple Clang 21, C++20, `-O3 -DNDEBUG`, and OpenBLAS 0.3.29 with one thread. Timing is the median of seven runs per mode with alternating order. Allocation counts come from separate instrumented builds and include setup for the measured run.

| Metric | Direct updates | Grouped SGD |
| --- | ---: | ---: |
| Median training time | 415.65 ms | 416.43 ms |
| Observed timing range | 407.91–421.52 ms | 415.76–449.46 ms |
| C++ allocation calls | 1,650,036 | 1,650,043 |
| Median RSS at 1,000, 10,000, and 20,000 steps | 2.52 MiB at each sample | 2.52 MiB at each sample |
| Final loss checksum | 17.37187758945599 | 17.37187758945599 |

The median time difference was within run-to-run variation. The grouped API simplifies the training loop by clearing gradients and updating all parameters through two calls. Plain SGD still uses the existing in-place update for each parameter, with registration performed once. The seven extra allocations are a fixed setup cost in this workload. RSS stayed flat over the sampled steps. These measurements cover plain SGD. Momentum and Adam retain their own fixed-size state buffers. The C++17 optimizer and ANN tests passed after the profile.

### Reproduce the optimizer comparison

```sh
mkdir -p build/profile
cxx=${CXX:-c++}
"$cxx" -std=c++20 -O3 -DNDEBUG -I. benchmarks/profile.cpp \
  $(pkg-config --cflags-only-I --libs openblas) -o build/profile/direct
"$cxx" -std=c++20 -O3 -DNDEBUG -DRASH_BENCH_GROUPED_SGD -I. benchmarks/profile.cpp \
  $(pkg-config --cflags-only-I --libs openblas) -o build/profile/grouped
OPENBLAS_NUM_THREADS=1 build/profile/direct training
OPENBLAS_NUM_THREADS=1 build/profile/grouped training
```

Repeat with `-DRASH_BENCH_ALLOCATIONS` on both builds to count allocations. The training workload reports RSS checkpoints on macOS.

## Power backward pass

The fractional-power change uses one pass to scale the incoming gradient for general exponents. The comparison uses commit `15d2c0a` as the baseline, with fixed inputs on macOS arm64, Apple Clang 21, C++20, `-O3 -DNDEBUG`, and OpenBLAS 0.3.29 with one thread. Times are medians of seven runs per build with alternating order. Allocation counts come from a separate build that counts C++ `operator new` calls. Both workloads include a warmup.

| Workload | Baseline time | Updated time | Baseline allocations | Updated allocations |
| --- | ---: | ---: | ---: | ---: |
| Cubic forward and backward, 4,096 elements, 2,000 steps | 91.08 ms | 87.80 ms | 24,008 | 16,008 |
| Two-layer ANN with squared loss, 30,000 steps | 430.27 ms | 426.65 ms | 1,650,036 | 1,650,036 |

The cubic workload used 33% fewer C++ allocations and produced the same final gradient checksum. The first fused implementation replaced the multiply-based square used by cubic backward with a general `std::pow()` call and ran at roughly 165 ms. The final implementation preserves the multiplication. The final timing ranges overlapped in both workloads. The ANN's final loss checksum matched, and median resident memory held at about 2.50 MiB before and 2.53 MiB after at 1,000, 10,000, and 20,000 steps.

### Reproduce the power comparison

```sh
mkdir -p build/profile/power-base
git archive 15d2c0a rash | tar -x -C build/profile/power-base
cxx=${CXX:-c++}
"$cxx" -std=c++20 -O3 -DNDEBUG -Ibuild/profile/power-base \
  benchmarks/profile.cpp $(pkg-config --cflags-only-I --libs openblas) -o build/profile/power-before
"$cxx" -std=c++20 -O3 -DNDEBUG -I. \
  benchmarks/profile.cpp $(pkg-config --cflags-only-I --libs openblas) -o build/profile/power-after
OPENBLAS_NUM_THREADS=1 build/profile/power-before power
OPENBLAS_NUM_THREADS=1 build/profile/power-after power
```

Run each binary with `training` to compare the ANN's squared-loss path. Repeat with `-DRASH_BENCH_ALLOCATIONS` on both builds to count allocations.

## Atan2 backward pass

The initial `atan2()` implementation built each broadcasted partial derivative, then allocated a second tensor for multiplication by the incoming gradient. The final implementation multiplies into the partial derivative's existing buffer. Both use the same coordinate scaling and broadcast reduction and compute gradients for both operands.

The workload broadcasts coordinates of shapes `{64, 1}` and `{1, 64}`, then runs forward and backward for 20,000 steps after warmup. Both builds used fixed inputs on macOS arm64, Apple Clang 21, C++20, `-O3 -DNDEBUG`, and OpenBLAS 0.3.29 with one thread. Times are medians of seven runs per build with alternating order. A separate build counted C++ `operator new` calls.

| Metric | Initial implementation | Updated implementation |
| --- | ---: | ---: |
| Median time | 827.89 ms | 798.47 ms |
| Observed time range | 820.31–832.70 ms | 788.67–1,074.10 ms |
| C++ allocation calls | 540,028 | 460,028 |
| Median RSS at 1,000, 10,000, and 20,000 steps | 2.31 MiB at each sample | 2.28 MiB at each sample |

Both builds produced the same gradient checksum. Scaling in place saved 80,000 allocation calls over the run. The observed timing ranges overlapped, and median resident memory stayed flat at the sampled steps.

### Reproduce the atan2 comparison

Copy the current headers into a scratch include directory. In the copied `rash/tensor.hpp`, replace the loop that scales `partial.rawData` and the following `return partial;` inside `atan2Gradient()` with `return partial * incoming;`.

```sh
mkdir -p build/profile/atan2-base
cp -R rash build/profile/atan2-base/
# Make the replacement described above in the copied tensor.hpp.
cxx=${CXX:-c++}
"$cxx" -std=c++20 -O3 -DNDEBUG -DRASH_BENCH_ATAN2 -Ibuild/profile/atan2-base \
  benchmarks/profile.cpp $(pkg-config --cflags-only-I --libs openblas) -o build/profile/atan2-before
"$cxx" -std=c++20 -O3 -DNDEBUG -DRASH_BENCH_ATAN2 -I. \
  benchmarks/profile.cpp $(pkg-config --cflags-only-I --libs openblas) -o build/profile/atan2-after
OPENBLAS_NUM_THREADS=1 build/profile/atan2-before atan2
OPENBLAS_NUM_THREADS=1 build/profile/atan2-after atan2
```

Repeat with `-DRASH_BENCH_ALLOCATIONS` on both builds for allocation counts. The workload reports resident memory checkpoints on macOS.

## Exp2 backward pass

The initial `exp2()` implementation computed the exponential in both the forward and backward passes. The final implementation reuses the forward value for the derivative. Both versions use a scaled calculation at the forward overflow boundary, where the derivative can still be finite.

The workload runs forward and backward on a 1,024-element tensor for 20,000 steps after warmup. Both builds used fixed inputs on macOS arm64, Apple Clang 21, C++20, `-O3 -DNDEBUG`, and OpenBLAS 0.3.29 with one thread. Times are medians of seven runs per build with alternating order. A separate build counted C++ `operator new` calls.

| Metric | Recompute in backward | Reuse the forward value |
| --- | ---: | ---: |
| Median time | 129.57 ms | 79.97 ms |
| Observed time range | 125.66–131.26 ms | 79.71–80.24 ms |
| C++ allocation calls | 160,008 | 160,008 |
| Median RSS at 1,000, 10,000, and 20,000 steps | 2.23 MiB at each sample | 2.22 MiB at each sample |

Reusing the forward values reduced median runtime by about 38% on this workload. Both builds produced the same gradient checksum, and median resident memory stayed flat at the sampled steps.

### Reproduce the exp2 comparison

Copy the current headers into a scratch include directory. In the copied `rash/tensor.hpp`, change the ordinary slope branch in `Tensor::exp2()` from `result * ln2` to `std::exp2(value) * ln2`.

```sh
mkdir -p build/profile/exp2-base
cp -R rash build/profile/exp2-base/
# Make the replacement described above in the copied tensor.hpp.
cxx=${CXX:-c++}
"$cxx" -std=c++20 -O3 -DNDEBUG -DRASH_BENCH_EXP2 -Ibuild/profile/exp2-base \
  benchmarks/profile.cpp $(pkg-config --cflags-only-I --libs openblas) -o build/profile/exp2-before
"$cxx" -std=c++20 -O3 -DNDEBUG -DRASH_BENCH_EXP2 -I. \
  benchmarks/profile.cpp $(pkg-config --cflags-only-I --libs openblas) -o build/profile/exp2-after
OPENBLAS_NUM_THREADS=1 build/profile/exp2-before exp2
OPENBLAS_NUM_THREADS=1 build/profile/exp2-after exp2
```

Repeat with `-DRASH_BENCH_ALLOCATIONS` on both builds for allocation counts. The workload reports resident memory checkpoints on macOS.

## Mixed arithmetic backward pass

The initial screen used fixed workloads for two-layer training, a mixed elementwise expression, matrix products with and without backward, broadcasting, broadcast reduction, a standalone reduction, Softmax, cubic power, and long-loop retention. The workloads have different shapes and iteration counts. In the mixed expression, separate instrumentation around each backward callback attributed about 138 ms and 200,000 allocation calls to division and about 89 ms and 80,000 calls to multiplication over 20,000 steps. These were the two largest callback times in that expression.

The updated path accumulates same-shape multiplication and division numerator gradients into existing buffers. For the denominator of a division, it computes the broadcasted derivative in one buffer and scales it in place. The existing broadcast reduction adds contributions back to the operand shape.

The comparison uses commit `c9da119` as the baseline. Both builds used macOS arm64, Apple Clang 21 in C++20 mode, `-O3 -DNDEBUG`, and OpenBLAS 0.3.29 with one thread. Inputs are fixed, there is no per-step logging, and each workload warms up before measurement. Timings are medians of seven alternating runs. Allocation calls come from separate instrumented binaries and count C++ `operator new` calls.

| Workload | Baseline time | Updated time | Baseline allocations | Updated allocations |
| --- | ---: | ---: | ---: | ---: |
| Mixed arithmetic forward and backward, 20,000 steps | 526.19 ms | 439.45 ms | 980,036 | 780,036 |
| Long-loop graph retention, 20,000 steps | 40.83 ms | 38.08 ms | 420,007 | 380,007 |
| Two-layer ANN, 30,000 steps | 411.25 ms | 410.31 ms | 1,650,036 | 1,650,036 |
| 32 × 32 matmul forward and backward, 20,000 steps | 145.25 ms | 145.21 ms | 200,024 | 200,024 |
| Softmax forward and backward, 500 steps | 112.23 ms | 111.43 ms | 10,006 | 10,006 |

The mixed expression ran about 16% faster and saved 200,000 allocation calls. Its timing ranges were 519.27–528.01 ms before and 438.14–452.38 ms after. The ANN, matmul, and Softmax timings were within run-to-run variation. All reported checksums matched. The mixed expression's median RSS was flat at about 2.84 MiB before and 2.80 MiB after, sampled at 1,000, 10,000, and 20,000 steps. These are resident memory samples.

### Reproduce the comparison

```sh
mkdir -p build/profile/arithmetic-base
git archive c9da119 rash | tar -x -C build/profile/arithmetic-base
cxx=${CXX:-c++}
"$cxx" -std=c++20 -O3 -DNDEBUG -Ibuild/profile/arithmetic-base \
  benchmarks/profile.cpp $(pkg-config --cflags-only-I --libs openblas) -o build/profile/arithmetic-before
"$cxx" -std=c++20 -O3 -DNDEBUG -I. \
  benchmarks/profile.cpp $(pkg-config --cflags-only-I --libs openblas) -o build/profile/arithmetic-after
OPENBLAS_NUM_THREADS=1 build/profile/arithmetic-before arithmetic
OPENBLAS_NUM_THREADS=1 build/profile/arithmetic-after arithmetic
```

Run both binaries with `training`, `retention`, `matmul-backward`, or `softmax` for the comparison workloads. Use `training --phases` to report its phases, and repeat with `-DRASH_BENCH_ALLOCATIONS` on both builds to count allocations.

## Tensor initialization pass

The baseline creates a tensor with `Tensor::rand()` and seeds a random engine for each call. The updated default path seeds one engine per thread. The in-place comparison allocates one tensor and fills it repeatedly with `init("uniform")`. All three paths draw from the same uniform distribution. The checksum counts generated values, since the default paths draw from nondeterministically seeded engines. Seeded reference tests verify the sample sequences separately.

The comparison uses commit `1de2a8d` as the baseline. Builds ran on macOS arm64 with Apple Clang 21, C++20, `-O3 -DNDEBUG`, and OpenBLAS 0.3.29 with one thread. Each workload warms up. Times are medians of seven alternating runs per path, with no per-step logging. A separate build counted C++ `operator new` calls.

| Workload | Previous fresh allocation | Updated fresh allocation | Updated in-place fill |
| --- | ---: | ---: | ---: |
| 20,000 tensors of shape `{16, 16}`, median time | 50.13 ms | 28.82 ms | 26.20 ms |
| C++ allocation calls for `{16, 16}` | 60,001 | 60,001 | 4 |
| 300 tensors of shape `{256, 256}`, median time | 101.82 ms | 103.68 ms | 104.56 ms |
| C++ allocation calls for `{256, 256}` | 901 | 901 | 4 |

The in-place counts include creating the tensor once. The smaller workload benefited from reusing the engine and storage. In the larger workload, both updated variants took slightly longer despite the in-place allocation savings. Median resident memory for the smaller workload stayed flat near 2.13 MiB for both fresh-allocation builds and 2.08 MiB for the in-place build at steps 1,000, 10,000, and 20,000.

### Reproduce the initialization comparison

```sh
mkdir -p build/profile/init-base
git archive 1de2a8d rash | tar -x -C build/profile/init-base
cxx=${CXX:-c++}
"$cxx" -std=c++20 -O3 -DNDEBUG -Ibuild/profile/init-base \
  benchmarks/profile.cpp $(pkg-config --cflags-only-I --libs openblas) -o build/profile/init-before
"$cxx" -std=c++20 -O3 -DNDEBUG -I. \
  benchmarks/profile.cpp $(pkg-config --cflags-only-I --libs openblas) -o build/profile/init-after
"$cxx" -std=c++20 -O3 -DNDEBUG -DRASH_BENCH_REINIT -I. \
  benchmarks/profile.cpp $(pkg-config --cflags-only-I --libs openblas) -o build/profile/init-inplace
OPENBLAS_NUM_THREADS=1 build/profile/init-before initialize-small
OPENBLAS_NUM_THREADS=1 build/profile/init-after initialize-small
OPENBLAS_NUM_THREADS=1 build/profile/init-inplace initialize-small
```

Use `initialize-large` for the larger tensors. Repeat with `-DRASH_BENCH_ALLOCATIONS` to count allocations.

## Network forward modes

The training comparison uses commit `f75620b` as the baseline. Both paths use grouped SGD, identical initial weights and inputs, and the same two-layer ANN for 30,000 steps. The second comparison runs the same module and fixed inputs for 30,000 prediction calls, first recording forward graphs and then using inference mode. It measures forward only.

The builds ran on macOS arm64 with Apple Clang 21, C++20, `-O3 -DNDEBUG`, and OpenBLAS 0.3.29 with one thread. Each workload warms up. Timings are medians from seven runs per path with alternating order. Allocation counts come from separate instrumented builds that count C++ `operator new` calls.

| Workload | Mode | Median time | C++ allocation calls |
| --- | --- | ---: | ---: |
| Training | Manual tensor wiring | 411.53 ms | 1,650,043 |
| Training | Network with Linear layers | 416.56 ms | 1,650,068 |
| Prediction | Forward with graph recording | 218.26 ms | 750,046 |
| Prediction | Forward in inference mode | 106.34 ms | 540,046 |

Training loss checksums matched. The module build took about 1.2% longer at the median, with timing ranges of 402.92–414.73 ms for manual wiring and 414.23–420.72 ms for the module. For forward-only prediction, inference reduced median runtime by about 51% and saved 210,000 allocation calls with the same output checksum. Median resident memory stayed flat at the 1,000-, 10,000-, and 20,000-step samples for each path.

### Reproduce the network comparison

```sh
mkdir -p build/profile/network-base
git archive f75620b rash | tar -x -C build/profile/network-base
cxx=${CXX:-c++}
"$cxx" -std=c++20 -O3 -DNDEBUG -DRASH_BENCH_GROUPED_SGD -Ibuild/profile/network-base \
  benchmarks/profile.cpp $(pkg-config --cflags-only-I --libs openblas) -o build/profile/network-before
"$cxx" -std=c++20 -O3 -DNDEBUG -DRASH_BENCH_NETWORK -I. \
  benchmarks/profile.cpp $(pkg-config --cflags-only-I --libs openblas) -o build/profile/network-after
OPENBLAS_NUM_THREADS=1 build/profile/network-before training
OPENBLAS_NUM_THREADS=1 build/profile/network-after training
OPENBLAS_NUM_THREADS=1 build/profile/network-after network-forward-train
OPENBLAS_NUM_THREADS=1 build/profile/network-after network-forward-eval
```

Repeat with `-DRASH_BENCH_ALLOCATIONS` on both builds for allocation counts. The workloads report resident memory checkpoints on macOS.

## Compact executable builds

A small program built with `rash/tensor.hpp` was 81,264 bytes, the same size as the version built with `rash/rash.hpp`. Both programs included RASH at compile time. The linker reduced executable sizes by removing unused code and symbols. The OpenBLAS shared library is external to these executable files.

The comparison rebuilt all ten tests from the same sources with compact linking disabled and enabled. Both runs used Apple Clang 21, C++17, Release settings, and OpenBLAS 0.3.29 on macOS arm64. All ten tests passed in both builds. Sizes are measured in bytes, and the last column shows the compact build's direct dynamic dependencies as inspected by `otool -L`.

| Test executable | Before, bytes | After, bytes | Reduction | OpenBLAS dependency after |
| --- | ---: | ---: | ---: | --- |
| `aBitMoreComplexFunction` | 149,832 | 122,440 | 18.3% | No |
| `aSimpleANNNetwork` | 173,392 | 139,728 | 19.4% | Yes |
| `fairlyEasyMatmulOperationWithTensorMeta` | 39,192 | 36,488 | 6.9% | Yes |
| `fairlySimpleOptimizationTaskUsingTensors` | 103,064 | 89,256 | 13.4% | No |
| `tensorRegression` | 235,136 | 190,624 | 18.9% | Yes |
| `headerLink` | 99,848 | 86,056 | 13.8% | No |
| `tensorMetaTests` | 156,816 | 139,488 | 11.0% | Yes |
| `tensorTests` | 403,320 | 309,000 | 23.4% | Yes |
| `optimizerTests` | 141,680 | 107,072 | 24.4% | No |
| `networkTests` | 195,216 | 158,448 | 18.8% | Yes |
| **Total** | **1,697,496** | **1,378,600** | **18.8%** | |

The compiler dependency files for all 11 test sources list RASH headers. Before compact linking, all ten executables listed OpenBLAS as a dynamic dependency. Four compact executables dropped that unused dependency.

With Homebrew GCC 14 and C++20, the Makefile ANN measured 156,072 bytes with compact linking disabled and 151,648 bytes with compact linking. Apple Clang's ANN measured 105,792 bytes with compact linking, `MinSizeRel`, and `-DCMAKE_INTERPROCEDURAL_OPTIMIZATION=ON`. Link-time optimization support depends on the toolchain.

The Makefile runtime comparison used Apple Clang in C++20 mode and the deterministic 30,000-step network training workload. Across seven alternating runs, median times were 417.76 ms with compact linking disabled, 419.91 ms with compact linking, and 542.90 ms with compact linking plus `-Os`. The linker-only timing difference was within run-to-run variation. All three variants produced the same loss checksum. Median resident memory stayed flat at the sampled steps, at about 2.52, 2.55, and 2.41 MiB, respectively.

### Reproduce the build comparison

```sh
cmake -S . -B build/size-release -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=17 -DRASH_SMALL_BINARIES=OFF
cmake -S . -B build/size-compact -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=17 -DRASH_SMALL_BINARIES=ON
cmake --build build/size-release --parallel
cmake --build build/size-compact --parallel
for build_dir in build/size-release build/size-compact; do
  ctest --test-dir "$build_dir" --output-on-failure
  for executable in aBitMoreComplexFunction aSimpleANNNetwork fairlyEasyMatmulOperationWithTensorMeta \
    fairlySimpleOptimizationTaskUsingTensors tensorRegression headerLink tensorMetaTests tensorTests \
    optimizerTests networkTests; do
    wc -c "$build_dir/$executable"
  done
done
```

On macOS, use `otool -L` on the outputs to see their dynamic dependencies.

For the training timing comparison, build the same benchmark three ways and run the `training` workload with `OPENBLAS_NUM_THREADS=1`.

```sh
make benchmarks/profile.cpp SMALL=0 CXXFLAGS="${CXXFLAGS:+$CXXFLAGS }-DRASH_BENCH_NETWORK -DNDEBUG" OUTPUT=build/bin/profile-no-strip
make benchmarks/profile.cpp SMALL=1 CXXFLAGS="${CXXFLAGS:+$CXXFLAGS }-DRASH_BENCH_NETWORK -DNDEBUG" OUTPUT=build/bin/profile-link-only
make benchmarks/profile.cpp SMALL=1 CXXFLAGS="${CXXFLAGS:+$CXXFLAGS }-DRASH_BENCH_NETWORK -DNDEBUG -Os" OUTPUT=build/bin/profile-size
```

## DataLoader memory profile

The eager baseline materializes the dataset into one vector before processing it in batches. The streaming path fetches the same indexed data through `DataLoader` and releases each batch after processing. Its reader signals EOF when the generated samples run out. Both workloads generate 640,000 rows of 16 doubles and process 20,000 batches of 32 rows. The subclass generates rows on demand through `fetch_item(int index)`.

The builds used Apple Clang 21 in C++20 mode with `-O3 -DNDEBUG` on macOS arm64. Both workloads warm up before measurement. Timings are medians of seven alternating runs. Allocation counts come from a separate build that counts C++ `operator new` calls. Resident memory includes the allocator and process overhead.

| Metric | Eager dataset | Callable reader | `fetch_item()` subclass |
| --- | ---: | ---: | ---: |
| Median runtime | 23.76 ms | 17.46 ms | 17.03 ms |
| Median resident memory at batches 1,000, 10,000, and 20,000 | 84.11 MiB at each sample | 2.05 MiB at each sample | 2.06 MiB at each sample |
| C++ allocation calls | 1 | 20,000 | 20,000 |

All three paths produced the same checksum. The two streaming timings overlapped across runs. The eager path allocates one vector for all rows. Each DataLoader batch allocates a vector sized for at most 32 rows and releases it before the next iteration. The benchmark measures a generated source. File access and decoding can contribute to runtime in other workloads.

### Reproduce the loading comparison

```sh
mkdir -p build/profile
cxx=${CXX:-c++}
"$cxx" -std=c++20 -O3 -DNDEBUG -DRASH_BENCH_DATALOADER -I. \
  benchmarks/profile.cpp $(pkg-config --cflags-only-I --libs openblas) -o build/profile/data-loading
OPENBLAS_NUM_THREADS=1 build/profile/data-loading dataset-eager
OPENBLAS_NUM_THREADS=1 build/profile/data-loading dataset-stream
```

For the callable comparison, replace the subclass construction in `streamedDataset()` with a callable-based loader that calls `fetchDatasetRow(index)` for the same indices and returns `std::nullopt` at the sample count. Repeat with `-DRASH_BENCH_ALLOCATIONS` to count allocations.

## On-disk text batching

This `rash-opz` pass compares a plain C++ eager file reader with the new `TextReader` through `DataLoader`. Both read the same 640,000 LF-terminated lines of 128 bytes. The streaming case releases each batch of 32 lines after consuming it. Both counted 640,000 lines and 81,920,000 payload bytes.

| Path | Wall time, median | Peak RSS, median |
| --- | ---: | ---: |
| Eager `std::getline` into a vector | 82.15 ms | 138.47 MiB |
| `TextReader` in batches of 32 | 62.18 ms | 1.48 MiB |

Five alternating runs per path after warmup, on macOS arm64 with Apple Clang 21, C++20, and `-O3 -DNDEBUG`. This file-only build uses the standard library. The baseline uses the existing C++ eager pattern because RASH previously supplied no file reader. The recorded peak is for the child process on this text workload. CSV has a similar record-at-a-time contract. Image and audio memory depend on the decoded sizes of the files in each batch.

```sh
mkdir -p build
python3 -c "from pathlib import Path; Path('build/lines.txt').write_bytes((b'x' * 128 + b'\\n') * 640000)"
clang++ -std=c++20 -O3 -DNDEBUG -I. benchmarks/textFileProfile.cpp -o build/textFileProfile
# On macOS, run each path several times after a warmup.
/usr/bin/time -l build/textFileProfile eager build/lines.txt
/usr/bin/time -l build/textFileProfile stream build/lines.txt
```

The local run read per-process peak RSS from `os.wait4()` because the sandbox blocked the system query used by `/usr/bin/time -l`.

### WAV decode scratch space

The WAV reader decodes samples in a fixed 16 KiB buffer. A matched alternative replaced only that buffer with `std::vector<unsigned char> buffer(dataSize)`, reading the whole encoded payload before conversion. On macOS arm64 with GCC 14.2, C++20, and `-O3 -DNDEBUG`, five paired runs gave these medians.

| Scratch allocation | Wall time | Peak RSS |
| --- | ---: | ---: |
| Entire encoded payload | 53.79 ms | 35.33 MiB |
| Fixed 16 KiB buffer | 51.22 ms | 24.30 MiB |

To reproduce the workload, generate a stereo 48 kHz, 16-bit PCM WAV with 1,440,000 identical frames `(-1024, 2048)`. Call `readWav()` eight times in a fresh process per run, add the second decoded sample to the checksum each time, and destroy the returned clip before the next call. Both paths produced `0.625`. Use `getrusage(RUSAGE_SELF)` for peak RSS on macOS. The timing ranges overlapped, and the memory result applies to a whole-clip decode of this fixture. The returned sample vector still holds the decoded clip.

For CSV, the straightforward quoted-field parser and a span-scanning alternative both consumed 640,000 rows of 16 fields with the same checksum. The paired timing ranges overlapped (288–437 ms and 297–418 ms), so the simpler parser remains in use.

## MP3 and M4A decode buffers

The optional FFmpeg reader converts each decoded frame directly into the result vector. The comparison build converts into a temporary vector for each frame and appends that vector. This is a comparison between implementations of the new API.

| Frame conversion | Wall time, median | Peak RSS, median |
| --- | ---: | ---: |
| Temporary vector and append | 125.37 ms | 69.08 MiB |
| Direct to the result vector | 122.39 ms | 69.09 MiB |

Seven alternating runs per path after warmup, with Apple Clang 21, C++20, `-O3 -DNDEBUG`, and FFmpeg 7.1.1 on macOS arm64. Both decoded 23,052,288 samples and produced the same checksum of approximately 0.604183. Timing ranges overlapped and peak RSS was effectively unchanged. Direct conversion removes one temporary allocation and copy per decoded frame. The returned clip still owns all decoded samples.

To reproduce, generate a 30-second stereo AAC clip and decode it eight times in a fresh process for each run. Read `samples[1001]` into a checksum and release the clip before the next call. Measure the loop with `std::chrono::steady_clock` and the process peak with `getrusage(RUSAGE_SELF)` on macOS.

```sh
ffmpeg -nostdin -v error -f lavfi \
  -i 'aevalsrc=0.25*sin(2*PI*440*t)|0.125*cos(2*PI*880*t):s=48000:d=30' \
  -c:a aac stereo.m4a
```

## Stacking TensorMeta samples

The tensor loader appends one sample at a time into the output vector. The manual baseline collects a full batch of `TensorMeta` samples first, then copies their values into a reserved output vector. An experimental tensor loader grew its output vector on demand without a reserve hint. All three produced checksum 131008.

| Path | Wall time, median | Peak RSS, median |
| --- | ---: | ---: |
| Collect samples and stack manually | 34.01 ms | 25.44 MiB |
| Direct stacking with normal vector growth | 54.56 ms | 25.78 MiB |
| Direct stacking with a bounded reserve hint | 31.42 ms | 14.13 MiB |

Seven runs per path after warmup, rotating the order, with Apple Clang 21 and C++20 `-O3 -DNDEBUG` on macOS arm64. The direct loader keeps at most one sample payload alongside its growing output. It waits until the second sample before reserving and caps speculative reservation at 16 MiB. The cap only affects the initial reservation. A larger decoded batch can still require additional space.

To reproduce, return 2,048 generated `TensorMeta` samples of shape `{128, 128, 3}`, every value filled with its zero-based sample index. Read 32 samples at a time, sum the first and last value of each batch, and release it. The manual path first calls `DataLoader<TensorMeta>::next()`, reserves the full output size, then copies each sample into that output. For the no-hint comparison, omit the `reserve()` call in `TensorDataLoader`. Time the loop with `std::chrono::steady_clock` and read process peak RSS with `getrusage(RUSAGE_SELF)` on macOS. This measures in-memory collation, independent of file decoding or model execution.

## Channel-first image reads

Both paths below produce the same channel-first image. The baseline reads interleaved pixels with the previous reader and copies them into a separate planar vector. The new PPM path writes into the output planes directly from a 16 KiB read buffer. The PNG adapter still reads the interleaved output supplied by stb_image before writing the channel planes.

| Input | Baseline wall time | Channel-first wall time | Baseline peak RSS | Channel-first peak RSS |
| --- | ---: | ---: | ---: | ---: |
| Binary PPM | 54.93 ms | 54.58 ms | 19.45 MiB | 10.44 MiB |
| PNG via stb_image | 48.46 ms | 48.23 ms | 19.67 MiB | 19.67 MiB |

Medians of seven alternating runs per path after warmup, on macOS arm64 with Apple Clang 21, C++20, and `-O3 -DNDEBUG`. Each process read and released the same 2048 × 1536 RGB image twelve times. Both paths produced checksum 4896 per format. Timing ranges overlapped for both formats.

To reproduce, generate a binary PPM with RGB values `(x % 256, (x / 8) % 256, (47 + 3 * x) % 256)` at column `x` and repeat that row 1,536 times. Encode a lossless RGB PNG from the same fixture. Read the file twelve times, producing `C × H × W` output for both paths. Add samples at plane offsets 111, 555, and 999 in red, green, and blue respectively to the checksum. Measure the loop with `std::chrono::steady_clock` and process peak RSS with `getrusage(RUSAGE_SELF)` on macOS.

## Tensor slicing

Both forward paths reuse the source tensor and allocate one result per slice. The crop copies contiguous runs. The reverse slice reads each strided row into the output before updating its outer indices. The baseline uses dedicated nested loops and reserves the output vector. The first generic implementation instead advanced the full index state for each selected element in strided slices.

| Workload | Dedicated loop | First generic implementation | Final slice | Peak RSS, dedicated / final |
| --- | ---: | ---: | ---: | ---: |
| Crop rows 32–159 and columns 32–223 | 14.70 ms | 8.04 ms | 8.52 ms | 10.31 / 10.36 MiB |
| Read every second column in reverse | 15.59 ms | 120.63 ms | 16.75 ms | 10.31 / 10.36 MiB |

Medians of five rotated runs per path after warmup on macOS arm64 with Apple Clang 21, C++20, and `-O3 -DNDEBUG`. To reproduce, fill a `{16, 192, 256}` tensor with successive doubles starting at 1. Run each operation 100 times and add result elements `(iteration * 557) % outputSize` and `outputSize - 1` to a checksum. Use `x.slice({{}, {32, 160}, {32, 224}})` and `x.slice(-1, std::nullopt, std::nullopt, -2)` for the two cases. Measure elapsed time around the loop with `std::chrono::steady_clock` and peak RSS with `getrusage(RUSAGE_SELF)` on macOS. Checksums matched for every path. The profile covers `TensorMeta` forward slicing. `Tensor::permute()` reuses the existing metadata permutation kernel.

## Consolidated media headers

A file-only executable that calls `readWav()` and `readImage()` was built against the previous and consolidated headers with both optional codecs disabled. Each executable reported 24,000 samples for the same stereo PCM fixture and 9,437,184 pixels for the same RGB PPM fixture.

| Build | Median compile and link time | Stripped executable |
| --- | ---: | ---: |
| Previous headers | 529.29 ms | 38,848 bytes |
| Consolidated headers | 529.59 ms | 38,848 bytes |

Five alternating runs per version after warmup on macOS arm64 with Apple Clang 21, C++20, `-O3 -DNDEBUG`, and `-Wl,-dead_strip,-x`. To reproduce, include `rash/data/audio.hpp` and `rash/data/image.hpp` in one translation unit and call either reader based on a command-line argument. Compile once per run with the appropriate checkout on the include path. Both executables listed only libc++ and libSystem as dynamic dependencies. The timing ranges overlapped. This pass measured build time and binary size because the decoder code was moved without algorithm changes.

## Dataset transform costs

The nearest-neighbor resize fast path copies samples directly. The first implementation used the same interpolation arithmetic as bilinear resize, with both interpolation weights zero. Text normalization folds whitespace in one pass. Its comparison path splits the input into token strings and joins them with spaces.

| Workload | Comparison wall time | Final wall time | Comparison / final peak RSS |
| --- | ---: | ---: | ---: |
| Resize 240 RGB images from 640 × 480 to 224 × 224 with nearest-neighbor sampling | 48.26 ms | 13.32 ms | 2.45 / 2.45 MiB |
| Normalize a whitespace-heavy line 3,500 times | 96.39 ms | 67.57 ms | 2.64 / 2.28 MiB |

Medians of five alternating runs per path after warmup, on macOS arm64 with Apple Clang 21, C++20, and `-O3 -DNDEBUG`. For the resize workload, fill a CHW image with bytes `(17 * index) % 256`. At iteration `i`, sum output pixel `(373 * i) % outputSize`. Both paths produced checksum 31006. For the text workload, build the line from 550 copies of `"   alpha\t beta\n gamma   "`, and at iteration `i` add the output length and byte `(17 * i) % outputSize`. Both paths produced checksum 33043600. Measure the loop with `std::chrono::steady_clock` and peak RSS with `getrusage(RUSAGE_SELF)` on macOS.

For audio downsampling, computing each window's normalization factor once took a median 23.03 ms versus 23.74 ms for dividing every source weight by the window width. Peak RSS was 6.23 MiB versus 6.22 MiB and the timing ranges overlapped. The same build setup resampled five seconds of 48 kHz stereo to 16 kHz 64 times per run. Set source sample `j` to `j % 17` and sum output sample `(37 * iteration) % outputSize` after each conversion. Both paths produced approximately 516.666667.

## Navbar ribbon asset

The first encoded preview used two 96 × 96 WebP files at 20 frames per second. The earlier navbar used a shared 64 × 64 WebP at 16 frames per second. At the rendered 24 px size the animation remains visible through all three crossings. The dark theme recolors the shared file in CSS. Reduced motion uses the static logo.

| WebP asset bytes | 96 px preview | 64 px shared asset |
| --- | ---: | ---: |
| Light theme | 340,478 | 160,422 |
| Dark theme | 319,280 | 160,422 |
| Total on disk | 659,758 | 160,422 |

Measured on macOS with `wc -c` on files produced by the animation generator. The baseline used two palettes, 60 simulation steps, and WebP quality 82. The shared asset uses one palette, 48 steps, and quality 78. These measurements cover encoded size. Regenerate the current asset with `python3 branding/build_ribbon.py`.

The follow-up uses the original publishing PNGs and animated interior overlays at 72 × 72 pixels. The Glacier overlay is 123,390 bytes and Graphite is 98,956 bytes. The navbar requests the current palette only. The per-theme payload is smaller than the shared full-mark WebP. Together the two overlays take 222,346 bytes on disk. Regenerate them with the same command above.

The README composites each PNG with its matching overlay into one transparent WebP. Reducing the first 144 px encode at quality 82 to 112 px at quality 76 reduced Glacier from 485,958 to 315,022 bytes and Graphite from 436,768 to 288,182 bytes. Both encodes use the same 49 frames and single circuit. Chrome verified palette selection and the reduced-motion PNG fallback at the README's 96 px display size. The navbar overlays regenerate byte for byte.

Continuous playback uses 48 distinct frames over three seconds. The WebPs set the repeat count to unlimited and omit the duplicate endpoint. The looping navbar overlays are 128,122 bytes for Glacier and 103,292 bytes for Graphite. The looping README marks are 313,414 and 286,044 bytes, respectively.

## API overhead profile

The current-code baseline is commit `a39ef73`. This profile used macOS arm64, Apple Clang 21, C++20, and `-O3 -DNDEBUG`. Tensor runs used OpenBLAS 0.3.29 with one thread. Times are medians of seven separate runs per path. Comparisons alternate baseline and candidate order. The candidates are isolated probes, and the production headers used by this checkout still use the baseline paths.

| Workload | Current | Probe | What the probe omitted |
| --- | ---: | ---: | --- |
| CSV, every 64th data record | 197.17 ms | 82.84 ms | Constructing field strings and row vectors for skipped records |
| CSV, one column from every record | 197.65 ms | 90.01 ms | Constructing strings for eleven unrequested columns |
| Text, every 64th line | 17.29 ms | 13.48 ms | Reallocating a string for each skipped line |
| Batched matmul, eight 2 × 2 products per call | 258.82 ms | 237.88 ms | Copying two batch-shape prefixes before broadcasting |
| Batched matmul, eight 32 × 32 products per call | 14.74 ms | 14.42 ms | The same shape copies, with overlapping timing ranges |
| Tiny ANN training, 30,000 steps | 347.82 ms | 342.99 ms | Carry bookkeeping for rank-two broadcast rows, with overlapping timing ranges |

The CSV probes still scan skipped bytes and validate separators, quotes, and multiline records. The projection probe materializes only column 11. Its result is a candidate for an opt-in API. Sequential CSV reads that returned all fields were within run-to-run variation when only the skip path changed. Replacing skipped text reads with `std::istream::ignore` took 105.00 ms in a separate comparison against 17.42 ms for the current reader. Reusing a scratch string with `std::getline` performed better in the tested workload. Median reader process peak RSS remained between 1.33 and 1.46 MiB across the probes. These measurements establish a time benefit for the selected fixtures.

The training baseline took 354.20 ms and made 1,650,036 calls to C++ `operator new` in the separate allocation build. Phase instrumentation measured 183.73 ms forward, 160.03 ms backward, and 1.08 ms updating parameters. Training RSS stayed at 2.53 MiB at 1,000, 10,000, and 20,000 steps. The discarded-branch benchmark stayed at 2.25 MiB at the same checkpoints. A four-second macOS sample of the extended ANN run showed ReLU forward, memory initialization, BLAS kernels, and broadcast gradient accumulation among the largest groups of top-of-stack samples. The rank-two broadcast probe improved the isolated bias-add case from 29.93 to 27.63 ms. The full training ranges overlapped.

### Reproduce the workloads

Use `benchmarks/profile.cpp` and the build flags under [CPU hot-path pass](#cpu-hot-path-pass). Run `training --phases`, `training`, `broadcast`, `broadcast-gradient`, and `retention` in separate processes. Build with `-DRASH_BENCH_ALLOCATIONS` for allocation counts. For a longer sampling target, change the benchmark's training iteration count to 650,000 in a temporary copy.

For the reader probes, generate 120,000 CSV records with CRLF separators. Each record starts with `"a ""quoted"", value with embedded\nnewline"` containing a literal newline, then ten `abcdefghijklmnopqrstuvwxyz-0123456789` fields, then `selected-column`. Generate 120,000 text lines by repeating `long text payload ` 24 times per line and ending each line with CRLF. Request indices `0, 64, 128, …` for the sparse cases. Sum the last field's length plus its first byte for CSV, and the line's length plus its first byte for text. The baseline and probes had matching checksums. C++17 reader edge checks covered malformed skipped CSV records, multiline and final records, EOF, and rewinding.

The matmul shapes are `[1, 4, width, width]` and `[2, 1, width, width]`, filled with 0.5 and 0.25. After 1,000 warmup calls, measure 400,000 calls at width 2 and 1,000 calls at width 32. Both paths call the same BLAS routine and produced identical checksums.

## Redundant shape-check pass

The equal-shape branch of `TensorMeta::addBroadcastGradient` used to call `operator+=`, which compared the same shapes again. Both entry points now share the element-wise addition loop after one successful shape comparison. The broadcast path still validates the incoming gradient shape.

| Workload | Current before change | Shared loop | Baseline and changed ranges |
| --- | ---: | ---: | --- |
| Three million equal-shape additions | 18.123 ms | 13.532 ms | 17.991–18.763 / 13.473–13.990 ms |
| ANN, 30,000 training steps | 355.551 ms | 350.382 ms | 349.628–364.523 / 347.488–356.611 ms |
| Mixed arithmetic, 20,000 backward passes | 397.236 ms | 381.363 ms | 381.633–408.979 / 377.568–392.813 ms |
| Matmul backward, 20,000 passes | 125.070 ms | 125.033 ms | 123.347–129.001 / 123.174–125.619 ms |

Medians of eight rotated runs per build using the `a39ef73` baseline, Apple Clang 21 on macOS arm64, C++20, `-O3 -DNDEBUG`, and OpenBLAS 0.3.29 with one thread. Checksums matched. The focused workload creates two `[2, 2, 2, 1]` metadata tensors, fills the incoming gradient with 0.25, and calls `gradient.addBroadcastGradient(incoming)` ten thousand times before timing three million calls. Observe the gradient storage in the loop and accumulate `gradient.rawData[i % 8]` into a checksum. Run `training`, `arithmetic`, and `matmul-backward` with `benchmarks/profile.cpp` for the other cases. Only the focused workload showed a clean timing separation. Median training RSS at 20,000 steps was 2.56 MiB before and after. The separate allocation builds each made 1,650,036 calls to C++ `operator new` during training. The tensor and tensor metadata suites and the tensor regression suite passed in both C++17 and C++20. The regression suite also passed with AddressSanitizer and UndefinedBehaviorSanitizer.

A separate probe replaced the division used to check shape overflow with a widened product and range check. It took 160.34 ms versus 161.33 ms for three million small tensor constructions, with overlapping ranges. The original overflow logic is retained. Matrix debug assertions already compile out in the measured release build.

## CSV and text reader pass

The shipped CSV reader shares syntax validation across full rows, projected rows, and skipped rows. It copies contiguous field contents in chunks and uses the last full row's width as a capped capacity hint. The text reader reuses one scratch string within an indexed scan.

| Workload on 120,000-record fixture | Baseline | Updated | Median peak RSS, before / after |
| --- | ---: | ---: | ---: |
| CSV, return every 64th record | 196.68 ms | 43.35 ms | 1.41 / 1.41 MiB |
| CSV, return every full record | 197.34 ms | 94.77 ms | 1.41 / 1.41 MiB |
| CSV, return one column from every record | 198.19 ms | 49.85 ms | 1.42 / 1.34 MiB |
| CSV, return every full record with one-character fields | 27.18 ms | 17.56 ms | 1.39 / 1.34 MiB |
| Text, return every 64th line | 17.39 ms | 13.73 ms | 1.47 / 1.48 MiB |
| Text, return every line | 17.86 ms | 18.04 ms | 1.47 / 1.48 MiB |

Apple Clang 21 on macOS arm64, C++20, and `-O3 -DNDEBUG`. Times and process peak RSS are medians of seven runs per workload and build after warming the file cache, with baseline and updated runs alternated. Returned-data checksums matched. The sequential text timing ranges overlapped. For the single-column comparison, the baseline builds a full row and consumes only the last field.

Use the fixtures in the [API overhead profile](#reproduce-the-workloads), plus a short-field fixture made from 120,000 copies of `1,2,3,4,5,6,7,8,9,0,1,2\n`. The checked-in benchmark can compile against the original headers and the updated ones.

```sh
mkdir -p build/reader-profile/base
git archive a39ef73 rash/data | tar -x -C build/reader-profile/base
reader_cxx=${CXX:-c++}
"$reader_cxx" -std=c++20 -O3 -DNDEBUG -Ibuild/reader-profile/base \
  benchmarks/readerProfile.cpp -o build/reader-profile/before
"$reader_cxx" -std=c++20 -O3 -DNDEBUG -DRASH_PROFILE_CSV_COLUMNS -I. \
  benchmarks/readerProfile.cpp -o build/reader-profile/after
build/reader-profile/before csv-all records.csv
build/reader-profile/after csv-column records.csv
```

Use `csv-all` or `csv-sparse` for full-row CSV tests and `text-all` or `text-sparse` with the text fixture. CSV and text tests passed under AddressSanitizer and UndefinedBehaviorSanitizer. The updated parser also matched full-row and selected-field results and format errors against the previous reader on 2,000 generated fixtures.

## Neural network layer profile

These baselines use Apple Clang 21 on macOS arm64, C++20, `-O3 -DNDEBUG`, and OpenBLAS 0.3.29 with one thread. Times and process peak RSS are medians of five runs per workload after ten warmup steps. Training includes gradient clearing and backward. Evaluation uses the same input with recording disabled.

| Layer and input | Steps | Training ms / peak MiB | Evaluation ms / peak MiB |
| --- | ---: | ---: | ---: |
| Conv2d, `[2, 3, 24, 24]`, eight 3 × 3 filters | 375 | 194.64 / 2.48 | 52.35 / 2.27 |
| BatchNorm, `[8, 16, 16, 16]` | 400 | 50.32 / 3.52 | 3.63 / 2.66 |
| Dropout, `[8, 16, 16, 16]`, probability 0.25 | 400 | 151.79 / 3.47 | 1.63 / 2.66 |
| Causal attention, `[2, 32, 32]`, four heads | 600 | 90.95 / 3.53 | 46.21 / 2.69 |
| Causal attention, `[2, 32, 32]`, one head | 600 | 62.09 / 3.03 | 24.95 / 2.53 |

Conv2d uses a direct kernel and keeps no unfolded image buffer. BatchNorm saves the mean and inverse standard deviation for each channel. Dropout saves one mask byte per element when backward needs it. Attention materializes a query-by-key score matrix for each head, so its memory use grows with both token counts.

The first attention implementation split and merged the head layout even with one head. Bypassing those copies reduced single-head training from 65.51 to 62.09 ms and evaluation from 26.58 to 24.95 ms. Single-head training peak RSS moved from 3.23 to 3.03 MiB. Four-head runs used the same layout in both builds and timing ranges overlapped. The attention checksums matched.

```sh
mkdir -p build/profile
layer_cxx=${CXX:-c++}
"$layer_cxx" -std=c++20 -O3 -DNDEBUG -I. benchmarks/layerProfile.cpp \
  $(pkg-config --cflags-only-I --libs openblas) -o build/profile/layers
OPENBLAS_NUM_THREADS=1 build/profile/layers attention-one train
```

Use `conv2d`, `batchnorm`, `dropout`, or `attention` as the first argument for the other workloads. Pass `eval` to profile inference.

### Layer header layout

Moving the four layer implementations into family directories produced byte-identical `__TEXT,__text` sections in the before and after `layerProfile.cpp` executables. The builds used Apple Clang 21, C++20, `-O3 -DNDEBUG -Wl,-x`, and OpenBLAS 0.3.29. Five alternating single-thread training runs per build had matching checksums and overlapping timing ranges in every workload. Median times in milliseconds before and after were 213.51 / 222.00 for Conv2d, 59.03 / 58.98 for BatchNorm, 176.47 / 177.37 for Dropout, and 117.23 / 119.35 for four-head attention. Median peak RSS was identical for the first three workloads and 3.50 / 3.55 MiB for attention.

The subsequent `rash::nn` namespace cleanup removed the four flat forwarding headers. Using the same build flags and training workloads, median times before and after were 287.63 / 313.59 ms for Conv2d, 103.79 / 103.70 ms for BatchNorm, 271.00 / 271.91 ms for Dropout, and 162.90 / 162.91 ms for four-head attention. All five-run timing ranges overlapped and the checksums matched. Both stripped benchmarks occupied 139,840 bytes. Median peak RSS stayed the same for the first three layers and moved from 3.52 to 3.63 MiB for attention.

Moving the activation and optimizer headers into family folders produced byte-identical machine-code sections in the `profile.cpp` benchmark built with `-DRASH_BENCH_NETWORK`. Both stripped binaries occupied 189,440 bytes. Five alternating single-thread runs had matching checksums and overlapping timing ranges. The weighted Softmax benchmark moved from 170.54 to 167.92 ms, and two-layer training with SGD moved from 636.22 to 622.01 ms. Median training RSS at 20,000 steps was 2.55 MiB before and 2.52 MiB after. Builds used Apple Clang 21 on macOS arm64, C++20, `-O3 -DNDEBUG -Wl,-x`, and OpenBLAS 0.3.29.


## Shared image and training operations

An image-classifier benchmark switched to RASH's area averaging, differentiable reshape, cross-entropy, flip, and Softmax helpers. Both builds used 32 × 32 RGB inputs and ran 27 training epochs including validation. Their checkpoints, summaries, and prediction files matched byte for byte.

| Workload | Local helpers | Shared helpers |
| --- | ---: | ---: |
| Cached training and validation epoch | 0.2646 s | 0.2650 s |
| Replay 150 predictions including PNG decoding | 0.6198 s | 0.6317 s |
| Replay peak RSS | 7.156 MiB | 7.188 MiB |

The builds used Apple Clang 21, C++20, `-O3 -DNDEBUG`, and single-thread OpenBLAS 0.3.29 on macOS arm64. The training values are medians of epochs 2 through 27 of one matched retraining run per build. Replay values are medians of seven alternating runs per build. Replay timing ranges were 0.6175–0.7372 s and 0.6264–0.6408 s. The ranges overlap. The experiment shrank from 414 to 341 lines. The integer-block area path uses the same block averages as the previous experiment.


## Streaming classification metrics

An image-classifier benchmark replaced local metric counters with a shared classification accumulator. The prior and updated experiments trained with seed 2027 on the same 700 training, 150 validation, and 150 test images. Both finished 27 epochs and selected epoch 19. The saved checkpoint, summary, and prediction CSV matched byte for byte.

Median warm-cache epoch time was 0.2669 s before and 0.2668 s after, measured over epochs 2–27 in one matched training run per build. Across seven alternating replays of 150 predictions, including PNG decoding, the medians were 0.6369 s and 0.6321 s with ranges 0.6344–0.6497 s and 0.6301–0.6442 s. Median peak RSS was 7.172 and 7.203 MiB. Both builds used Apple Clang 21, C++20, `-O3 -DNDEBUG`, and single-thread OpenBLAS on macOS arm64. The replay timing ranges overlap.


## Model checkpoint I/O

An image classifier switched from a text checkpoint to `rash::nn::saveModel` and `loadModel`. Both formats restored identical parameter values and produced the same prediction rows byte for byte.

| Checkpoint operation | Experiment text | RASH binary |
| --- | ---: | ---: |
| Save | 8.301 ms | 0.477 ms |
| Load | 6.130 ms | 0.054 ms |
| Median process peak RSS | 2.938 MiB | 3.047 MiB |

Measured on macOS arm64 with Apple Clang 21, C++20, `-O3 -DNDEBUG`, and single-thread OpenBLAS. Seven alternating processes per build each warmed the file once, then timed 20 saves and 20 loads. The table uses the median of the per-process means. The binary save includes creating a temporary sibling file and renaming it over the destination. The loads include parsing and applying the checkpoint to an existing classifier. PNG decoding and inference are outside these timings.

## Standalone metric functions

The pre-refactor `ClassificationMetrics` class updated a separate correct-count field for each sample. The free functions derive the correct count from the confusion matrix when requested. Score batches update the cells directly, without allocating a vector of predicted classes. Mean loss can accumulate independently.

With 1.5 million batches of 16 samples and two scores per sample, the median time to update classification counts and mean loss was 48.14 ms before and 44.83 ms after. Five alternating runs per build used Apple Clang 21, C++20, and `-O3 -DNDEBUG`. The fixed labels alternate between classes, each score row uses the row index modulo 3 and 4, and the first score varies by batch index modulo 3. Each batch reports a mean loss of 0.25. Both builds reported accuracy 0.6875 and mean loss 0.25.

An image-classifier benchmark used the same dataset and seed with a single OpenBLAS 0.3.29 thread on macOS arm64. Both builds selected epoch 19 and reproduced the saved model, summary, and 150 test predictions byte for byte.

| Workload | Before | After |
| --- | ---: | ---: |
| Median cached training and validation epoch | 0.2669 s | 0.2649 s |
| Median replay of 150 predictions, including PNG decoding | 0.6040 s | 0.6084 s |
| Median replay peak RSS | 7.17 MiB | 7.23 MiB |

Warm epoch medians cover epochs 2 through 27. The seven alternating replay runs per build ranged from 0.6026–0.6441 s before and 0.6026–0.8143 s after. Peak RSS for the single matched training run was 11.55 MiB before and 13.47 MiB after. Training RSS needs repeated measurements to establish the size of any change.

Build each version of the experiment with the same C++20 compiler, `-O3 -DNDEBUG`, and the PNG adapter enabled. Reproduce the comparison from the repository root using each executable in turn and a fresh run directory for each training invocation.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$binary" train "$dataset" "$fresh_run" 40
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$binary" predict "$dataset" \
  "$dataset/splits/test.csv" "$saved/model.rash" "$replay_csv"
cmp "$replay_csv" "$saved/test_predictions.csv"
```

## Training loss functions

The fused mean squared error computes the mean and its prediction derivative in one pass. The composed baseline builds subtraction, power, and normalization tensors, then sums the normalized squares for reporting. The fused version saves one derivative tensor for backward. Binary cross-entropy with logits and mean absolute error use the same pointwise traversal. The multiclass cross-entropy kernel moved to `rash::nn::criterion` with the same arithmetic.

| Workload | Median time before → after | Median peak RSS before → after |
| --- | ---: | ---: |
| Mean squared error | 44.14 → 33.75 ms | 2.56 → 2.39 MiB |
| Multiclass cross-entropy | 131.02 → 131.35 ms | 2.38 → 2.39 MiB |

Nine alternating runs used 5,000 forward and backward steps after 20 warmup steps on `[128, 32]` tensors. Both builds used Apple Clang 21 on macOS arm64, C++20, `-O3 -DNDEBUG`, and single-thread OpenBLAS 0.3.29. Loss totals and the checked gradient matched. MSE timings ranged from 43.69–53.66 ms before and 33.58–47.62 ms after. Cross-entropy timings ranged from 129.68–139.84 ms before and 130.07–144.38 ms after.

The baseline is the working tree immediately before `rash::nn::criterion` was introduced. Set `baseline_root` to a copy of that tree and build from the current repository root.

```sh
mkdir -p build/profile
"${CXX:-c++}" -std=c++20 -O3 -DNDEBUG -DCRITERION_BASELINE -I"$baseline_root" \
  benchmarks/criterionProfile.cpp $(pkg-config --cflags --libs openblas) -o build/profile/criterion-before
"${CXX:-c++}" -std=c++20 -O3 -DNDEBUG -I. \
  benchmarks/criterionProfile.cpp $(pkg-config --cflags --libs openblas) -o build/profile/criterion-after
OPENBLAS_NUM_THREADS=1 build/profile/criterion-before mse 5000
OPENBLAS_NUM_THREADS=1 build/profile/criterion-after mse 5000
```

Pass `cross` to benchmark multiclass cross-entropy.

### Loss backward

The earlier criterion callback created a scaled derivative tensor before accumulating it into the prediction. The shared callback now scales and adds directly into an existing gradient, or transfers the saved derivative buffer when the prediction has no gradient buffer yet. For the `[128, 32]` workload, this removes one 32 KiB temporary payload from each loss callback.

![The callback checks for an existing prediction gradient buffer. It transfers the saved derivative buffer on the first materialization or scales and adds directly into the existing buffer. Backward through the model waits for all contributions.](diagrams/criterion-loss-buffer.svg)

| Workload | Median time before → after | Median peak RSS before → after |
| --- | ---: | ---: |
| MSE backward | 23.72 → 6.80 ms | 2.41 → 2.34 MiB |
| Weighted MSE backward | 25.47 → 8.78 ms | 2.45 → 2.39 MiB |
| Weighted cross-entropy backward | 22.28 → 7.78 ms | 2.45 → 2.41 MiB |
| MSE forward and backward | 68.39 → 51.04 ms | 2.41 → 2.36 MiB |
| Cross-entropy forward and backward | 261.78 → 246.31 ms | 2.41 → 2.39 MiB |

The baseline was the working tree immediately before the shared backward callback. Both builds used the compiler and flags above. Seven alternating runs per build used 10,000 steps after 20 warmups, with an existing prediction gradient buffer reused after each reset. Weighted modes backpropagated through a scalar loss weight of 0.5. Backward-only times exclude building the objective and resetting gradients. Peak RSS is for the whole process. Loss totals and the checked gradient matched in every run.

Use the benchmark build commands above with `baseline_root` pointing to the pre-backward working tree and omit `-DCRITERION_BASELINE` so both executables use the criterion API. The optional third argument selects which phase to time.

```sh
OPENBLAS_NUM_THREADS=1 build/profile/criterion-before mse 10000 chained
OPENBLAS_NUM_THREADS=1 build/profile/criterion-after mse 10000 chained
```

Use `backward` for the unweighted loss backward only, or `step` for the full loop. Pass `cross` in place of `mse` to exercise multiclass cross-entropy.

## Image-classifier script simplification

The measured simplification uses dataset-provided split CSVs and keeps area resize and a resized-image cache. Training follows the supplied sample order, picks the checkpoint by validation accuracy, and writes test predictions.

| Workload | Median time before → after | Median peak RSS before → after |
| --- | ---: | ---: |
| Replay 150 saved predictions | 0.621 → 0.612 s | 7.23 → 7.22 MiB |
| Train and evaluate for three epochs | 5.702 → 5.398 s | 12.78 → 12.50 MiB |

The timings use the two script revisions from that simplification pass. Both builds used Apple Clang 21, C++20, `-O3 -DNDEBUG`, and one OpenBLAS 0.3.29 thread on macOS arm64. Five alternating prediction runs per build used the same checkpoint and produced byte-identical CSVs. The ranges overlapped. Three alternating training runs per build included checkpoint writing, reload, and test evaluation. Trainer times also overlapped, and the training policies differed. The tutorial's fresh checkpoint reproduced the predictions from its own training run.

Build both versions with the Makefile command in the experiment README and pass `CXXFLAGS="-O3 -DNDEBUG"`. Set `binary` to the executable under measurement and `dataset` to the supplied root. Use an empty run directory for each training measurement.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$binary" train "$dataset" "$fresh_run" 3
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$binary" predict "$dataset" \
  "$dataset/splits/test.csv" "$saved/model.rash" "$replay_csv"
```

## Building a PNG training example

The teaching script turns on its PNG support, and the positional Makefile finds `vendor/stb/stb_image.h` beside the source. Both `make experiments/cats-dogs/train.cpp` and `make compile experiments/cats-dogs/train.cpp` build only the tutorial. A bare `make` still builds the ANN example.

Three alternating GCC 14 C++20 builds on macOS arm64 compared the previous explicit PNG flags with the new source-local setup. Median build time was 5.35 s before and 5.62 s after, with overlapping ranges of 5.08–6.96 s and 5.59–6.31 s. Median peak build RSS was 472 MiB before and 437 MiB after, also with overlapping ranges. Both executables in that build comparison occupied 276,600 bytes. The C++17 and C++20 tutorial builds reproduced the 150 saved predictions from the existing checkpoint.

From the repository root, reproduce the new build with `make experiments/cats-dogs/train.cpp`. The older version needed `CPPFLAGS="-DRASH_ENABLE_STB_IMAGE -isystem experiments/cats-dogs/vendor/stb"` for the same source target.

## Direct tensor input

Single-input network callbacks receive a reference to the batch tensor. The direct call avoids constructing a one-element list and copying its tensor handle. The list callback still supports multi-input layers and earlier subclasses.

Five alternating image-classifier runs with a fixed checkpoint reproduced all 150 prediction rows byte for byte. Median replay time moved from 0.616 to 0.611 s, with overlapping ranges of 0.607–0.763 s and 0.604–0.619 s. Median peak RSS moved from 7.20 to 7.23 MiB. The replay includes PNG decoding and model inference. Both builds used Apple Clang 21, C++20, `-O3 -DNDEBUG`, and a single OpenBLAS 0.3.29 thread on macOS arm64.

Build the pre-change and direct-input sources with the same flags, then run each executable against the same checkpoint and test manifest.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$binary" predict "$dataset" \
  "$dataset/splits/test.csv" "$saved/model.rash" "$predictions"
```

## Tensor and TensorMeta samples

The tensor batch loader wraps the stacked values once per batch. For `TensorMeta` samples it can move the first sample's storage into the batch buffer. For `Tensor` samples it reads their values and copies them into the owning batch, leaving the source handles and graphs intact.

| Source and loader | Median collation time | Median peak RSS |
| --- | ---: | ---: |
| TensorMeta before the shared loader | 31.20 ms | 14.91 MiB |
| TensorMeta with the shared loader | 31.15 ms | 14.91 MiB |
| Tensor with the shared loader | 32.05 ms | 14.92 MiB |

Nine alternating runs used Apple Clang 21, C++20, and `-O3 -DNDEBUG` on macOS arm64. Each run generated 2,048 samples of shape `[128, 128, 3]` in batches of 32 and summed the first and last values of each batch, following the [tensor batch benchmark](#stacking-tensormeta-samples). For the Tensor case, the fetch callback wrapped the same generated values in a Tensor before returning them. The checksum was 131,008 throughout. Metadata timings overlapped. The Tensor timing includes creating those individual Tensor samples.

### Direct batch return and EOF

`TensorDataLoader::next()` now returns the batch `Tensor` directly. An exhausted loader returns shape `{0}`. Read `batch.size(0)` to check EOF without copying the shape vector.

With the same 2,048 metadata samples and flags as the preceding benchmark, nine alternating runs measured a median of 30.61 ms with an optional return and 30.73 ms with a direct tensor return. Median peak RSS was 14.91 MiB in both builds. The timings overlapped and the checksum was 131,008. To reproduce, stop the earlier loop on an empty optional and the updated loop when `batch.size(0) == 0`.

## Persistent network modes

`train()` and `infer()` update the model and its registered descendants at the mode switch. A forward call reads the stored mode and uses the same graph recording guard as an explicit call.

Five alternating runs used a fixed checkpoint to evaluate 150 test images. The explicit-mode and persistent-mode trainers wrote byte-identical predictions. Median elapsed time was 0.629 s in both builds, with overlapping ranges of 0.622–0.802 s and 0.620–0.631 s. Median peak RSS was 7.25 and 7.20 MiB, respectively. Both builds used Apple Clang 21, C++20, `-O3 -DNDEBUG`, and single-thread OpenBLAS 0.3.29 on macOS arm64.

To reproduce, build the versions before and after the mode change with the same settings and run `predict ROOT MANIFEST CHECKPOINT OUTPUT_CSV` with the same inputs.

## Tensor layout and batch shape pass

Batched matmul now broadcasts the existing shape prefixes directly. Permutations that preserve row-major order copy the flat payload without walking coordinates. Reshape backward adds the flat derivative into an existing input gradient when the layouts allow it. The first contribution still creates an owning gradient with the input shape.

| Workload | Median time before → after | Allocation calls before → after | Median peak RSS before → after |
| --- | ---: | ---: | ---: |
| 400,000 batched calls, eight 2 × 2 products per call | 264.12 → 245.51 ms | 3,600,004 → 2,800,004 | 2.31 → 2.30 MiB |
| 2,000 batched calls, eight 32 × 32 products per call | 29.83 → 29.87 ms | 18,004 → 14,004 | 2.44 → 2.42 MiB |
| 600 storage-order-preserving permutations | 164.20 → 9.99 ms | 3,603 → 2,403 | 4.20 → 4.20 MiB |
| 600 spatial axis swaps | 182.07 → 182.01 ms | 3,603 → 3,603 | 4.20 → 4.20 MiB |
| 1,500 reshape forward and backward steps | 67.83 → 53.44 ms | 12,011 → 9,011 | 4.73 → 4.23 MiB |
| 30,000 ANN training steps | 359.35 → 361.34 ms | 1,650,036 → 1,650,036 | 2.56 → 2.58 MiB |

Seven alternating runs per build used Apple Clang 21, C++20, `-O3 -DNDEBUG`, and one OpenBLAS 0.3.29 thread on macOS arm64. Checksums matched throughout. Allocation counts came from a separate instrumented build. Large batched matmul, spatial axis swaps, and ANN training timings overlapped between the builds. The 2 × 2 matmul ranges were 261.39–272.10 ms before and 243.57–257.94 ms after. The reshape workload reuses an allocated gradient after zeroing it each iteration. Its removed temporary held 512 KiB of doubles for the benchmark shape.

Build `benchmarks/profile.cpp` against the headers immediately before this pass and the updated headers using the same flags. Pass `-DRASH_BENCH_ALLOCATIONS` to a separate build to count allocations.

```sh
OPENBLAS_NUM_THREADS=1 build/profile/before batched-matmul-small
OPENBLAS_NUM_THREADS=1 build/profile/after batched-matmul-small
```

The other workload names are `batched-matmul-large`, `permute-singleton`, `permute-spatial`, `reshape-backward`, and `training`.

An image-classifier replay produced byte-identical predictions for all 150 images. With the same checkpoint and seven alternating runs, replay medians were 0.635 s before and 0.637 s after, and peak RSS medians were 7.20 and 7.25 MiB. The replay includes PNG decoding and model inference.

## Two-convolution cat/dog classifier

The tutorial uses two stride-2 convolutions with ReLU and a linear head on the flattened `[16, 8, 8]` features.

| Metric | Result |
| --- | ---: |
| Trainable parameters | 3,442 |
| Best validation accuracy | 125/150 (83.33%) |
| Median fit time | 11.56 s |
| Median total time including checkpoint reload and test inference | 12.45 s |
| Median peak process RSS | 11.41 MiB |
| Test accuracy after reload | 127/150 (84.67%) |
| Checkpoint size | 27,788 bytes |

Three runs used 40 epochs, batch size 32, seed 2027, and Adam at 0.0015 on the same 700/150/150 train/validation/test images in CSV order. The builds used Apple Clang 21, C++20, `-O3 -DNDEBUG`, and one OpenBLAS 0.3.29 thread on macOS arm64. Fit time includes image decoding, training, validation, and checkpoint writes. The saved run is in `experiments/cats-dogs/runs/tutorial-two-conv/`.

To reproduce the total time from the repository root, choose a fresh run directory and run:

```sh
experiment=experiments/cats-dogs
make "$experiment/train.cpp" SMALL=0 CXX=clang++ CXXFLAGS="-O3 -DNDEBUG"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /usr/bin/time -p ./build/bin/train train "$experiment" "$fresh_run" 40
```
