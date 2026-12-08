# Performance and memory

[Documentation](index.md) · [Architecture](architecture.md) · [Development](development.md)

Each experiment gives the change, its measurements, and testing commands when available. The **Before** and **After** columns compare implementations of the same workload. An em dash indicates a single-configuration measurement.

| After color | How to read it |
| --- | --- |
| <span class="perf-result perf-gain">↓ Green</span> | At least 5% lower, with no reported overlap for timing runs |
| <span class="perf-result perf-slight-gain">↓ Pale green</span> | Lower by less than 5%, or lower with overlapping timing ranges |
| <span class="perf-result perf-loss">↑ Red</span> | At least 5% higher, with no reported overlap for timing runs |
| <span class="perf-result perf-slight-loss">↑ Orange</span> | Higher by less than 5%, or higher with overlapping timing ranges |

The percentages are relative to **Before**. The 5% threshold is a reading aid. The notes report run-to-run variability where available. The lower measured value is bold, including small differences. Equal values and timing ranges are uncolored.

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

| Metric | Details | Before | After |
| --- | --- | ---: | ---: |
| Elapsed time, RSS, or allocation count | Workload and measurement conditions | Measured value with units | Measured value with units |

If the difference is within measurement noise, record that result. If a profile cannot run, state the blocker and mark the metric pending. Keep previous measurements tied to their original workload and revision.

## Recorded comparison

The graph fix releases discarded results and abandoned training branches. The allocation probe also measures temporary storage used by matmul, transpose, and inference ReLU.

| Metric | Details | Before | After |
| --- | --- | ---: | ---: |
| Resident memory | 1,000 steps | 8.8 MiB | <span class="perf-result perf-gain"><strong>2.17 MiB</strong> <small>↓ 75.3%</small></span> |
| Resident memory | 10,000 steps | 67.4 MiB | <span class="perf-result perf-gain"><strong>2.20 MiB</strong> <small>↓ 96.7%</small></span> |
| Resident memory | 20,000 steps | 132.5 MiB | <span class="perf-result perf-gain"><strong>2.20 MiB</strong> <small>↓ 98.3%</small></span> |
| C++ allocation calls | 2D matmul · 512 × 512 doubles | 51 | <span class="perf-result perf-gain"><strong>2</strong> <small>↓ 96.1%</small></span> |
| C++ allocation calls | Transpose · 512 × 512 doubles | 262,155 | <span class="perf-result perf-gain"><strong>7</strong> <small>↓ &gt;99.9%</small></span> |
| C++ allocation calls | Inference ReLU · 512 × 512 doubles | 40 | <span class="perf-result perf-gain"><strong>3</strong> <small>↓ 92.5%</small></span> |

<details>
<summary>Benchmark setup and context</summary>
<p>These measurements characterize one workload on one machine. Use them to understand the mechanisms and repeat the experiment with your own shapes when making performance claims.</p>
<p>The RSS probe built the same program against the original <code>5297697</code> headers and the revised headers. Each iteration zeroed a 256-element parameter&#x27;s gradient, built a shared intermediate and an unused exponential branch, then backpropagated through a separate multiplication loss. The release build used Clang, OpenBLAS with one thread, and macOS <code>task_info</code> for RSS.</p>
</details>

A separate release-build allocation probe on `512 × 512` double tensors counted 51 → **2 allocations** for 2D matmul, 262,155 → **7** for transpose, and 40 → **3** for inference ReLU. Each revised operation made one payload-sized allocation. These counts describe allocation events during the operation. Measure peak RSS and elapsed time separately when comparing those metrics.

## CPU hot-path pass

Faster row-wise broadcast, reduction, and gradient accumulation paths cut work in the two-layer training loop. The plain GEMM case measures the same BLAS operation across builds.

| Metric | Details | Before | After |
| --- | --- | ---: | ---: |
| Elapsed time | Two-layer training, 30,000 steps | 588.64 ms | <span class="perf-result perf-gain"><strong>420.34 ms</strong> <small>↓ 28.6%</small></span> |
| C++ allocation calls | Two-layer training, 30,000 steps | 4,230,042 | <span class="perf-result perf-gain"><strong>1,650,036</strong> <small>↓ 61.0%</small></span> |
| Elapsed time | Add a 512-element bias to 1,024 rows, 240 calls | 301.22 ms | <span class="perf-result perf-gain"><strong>34.40 ms</strong> <small>↓ 88.6%</small></span> |
| C++ allocation calls | Add a 512-element bias to 1,024 rows, 240 calls | 1,204 | 1,204 |
| Elapsed time | Reduce a broadcast gradient of the same shape, 240 calls | 291.70 ms | <span class="perf-result perf-gain"><strong>21.58 ms</strong> <small>↓ 92.6%</small></span> |
| C++ allocation calls | Reduce a broadcast gradient of the same shape, 240 calls | 484 | 484 |
| Elapsed time | Sum 1,024 rows of 512 elements, 240 calls | 519.20 ms | <span class="perf-result perf-gain"><strong>95.10 ms</strong> <small>↓ 81.7%</small></span> |
| C++ allocation calls | Sum 1,024 rows of 512 elements, 240 calls | 1,682 | <span class="perf-result perf-gain"><strong>722</strong> <small>↓ 57.1%</small></span> |
| Elapsed time | Plain 384 × 384 GEMM, 100 calls | 106.45 ms | <span class="perf-result perf-slight-gain"><strong>106.31 ms</strong> <small>↓ 0.1%</small></span> |
| C++ allocation calls | Plain 384 × 384 GEMM, 100 calls | 202 | 202 |
| Elapsed time | Softmax with weighted backward on 256 × 128 logits, 500 calls | 182.06 ms | <span class="perf-result perf-gain"><strong>113.77 ms</strong> <small>↓ 37.5%</small></span> |
| C++ allocation calls | Softmax with weighted backward on 256 × 128 logits, 500 calls | 14,006 | <span class="perf-result perf-gain"><strong>10,006</strong> <small>↓ 28.6%</small></span> |
| Elapsed time | Discarded exponential branch, 20,000 steps | 42.67 ms | <span class="perf-result perf-gain"><strong>38.96 ms</strong> <small>↓ 8.7%</small></span> |
| C++ allocation calls | Discarded exponential branch, 20,000 steps | 580,007 | <span class="perf-result perf-gain"><strong>420,007</strong> <small>↓ 27.6%</small></span> |
| Elapsed time | Two-layer workload · forward phase | 268.68 ms | <span class="perf-result perf-gain"><strong>214.33 ms</strong> <small>↓ 20.2%</small></span> |
| Elapsed time | Two-layer workload · backward phase | 288.03 ms | <span class="perf-result perf-gain"><strong>193.12 ms</strong> <small>↓ 33.0%</small></span> |
| Elapsed time | Two-layer workload · parameter update phase | 29.01 ms | <span class="perf-result perf-gain"><strong>1.27 ms</strong> <small>↓ 95.6%</small></span> |

<details>
<summary>Benchmark setup and context</summary>
<p>The <code>0.0.0.12</code> candidate was compared with source commit <code>6c8ec5e</code> on macOS arm64 using Apple Clang 21, C++20, <code>-O3 -DNDEBUG</code>, and OpenBLAS 0.3.29 with one thread. The workloads use fixed values, no per-step logging, and a warmup before measurement. Times are medians of five separate runs per build, alternating the order. Allocation counts come from a separate build that counts C++ <code>operator new</code> calls, excluding OpenBLAS&#x27;s internal allocations.</p>
</details>

The training workload's final loss checksum was identical in both builds. In a separate phase-timed run, the forward, backward, and update totals moved from 268.68, 288.03, and 29.01 ms to **214.33, 193.12, and 1.27 ms**, respectively. These phase measurements use three runs and a separate timer around each phase.

The plain GEMM comparison was within observed timing variability. In the discarded-branch workload, resident memory stayed flat at approximately 2.30 MiB before and **2.25 MiB** after, sampled at 1,000, 10,000, and 20,000 steps. The small RSS difference does not establish a peak-memory improvement.

### Reproduce the comparison

From the repository root, compile the same benchmark against the baseline headers and the current headers. The baseline macro selects the previous ANN weight layout and parameter update expression. Other workloads use the same public operations in both builds.

**Testing commands**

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

The training loop replaced four direct gradient updates with one grouped SGD step. The grouped path registers parameters once and uses the same in-place update rule.

| Metric | Details | Before | After |
| --- | --- | ---: | ---: |
| Median training time | Direct updates → grouped SGD | **415.65 ms** | <span class="perf-result perf-slight-loss">416.43 ms <small>↑ 0.2%</small></span> |
| Observed timing range | Direct updates → grouped SGD | 407.91–421.52 ms | 415.76–449.46 ms |
| C++ allocation calls | Direct updates → grouped SGD | **1,650,036** | <span class="perf-result perf-slight-loss">1,650,043 <small>↑ &lt;0.1%</small></span> |
| Median RSS at 1,000, 10,000, and 20,000 steps | Direct updates → grouped SGD | 2.52 MiB at each sample | 2.52 MiB at each sample |
| Final loss checksum | Direct updates → grouped SGD | 17.37187758945599 | 17.37187758945599 |

<details>
<summary>Benchmark setup and context</summary>
<p>This pass compared four direct <code>Tensor::applyGradient()</code> calls, as used in <code>b3fdb17</code>, with one grouped plain <code>SGD::step()</code> in the optimizer working tree. Both paths used the current headers, the same gradient clearing and update rules, and the deterministic two-layer ANN workload with 100 samples and 30,000 measured steps. The macOS arm64 build used Apple Clang 21, C++20, <code>-O3 -DNDEBUG</code>, and OpenBLAS 0.3.29 with one thread. Timing is the median of seven runs per mode with alternating order. Allocation counts come from separate instrumented builds and include setup for the measured run.</p>
</details>

The median time difference was within run-to-run variation. The grouped API simplifies the training loop by clearing gradients and updating all parameters through two calls. Plain SGD still uses the existing in-place update for each parameter, with registration performed once. The seven extra allocations are a fixed setup cost in this workload. RSS stayed flat over the sampled steps. These measurements cover plain SGD. Momentum and Adam retain their own fixed-size state buffers. The C++17 optimizer and ANN tests passed after the profile.

### Reproduce the optimizer comparison

**Testing commands**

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

Fractional powers use one pass to scale the incoming gradient. The cubic path keeps its multiply-based square and avoids an extra gradient allocation.

| Metric | Details | Before | After |
| --- | --- | ---: | ---: |
| Elapsed time | Cubic forward and backward, 4,096 elements, 2,000 steps | 91.08 ms | <span class="perf-result perf-slight-gain"><strong>87.80 ms</strong> <small>↓ 3.6%</small></span> |
| C++ allocation calls | Cubic forward and backward, 4,096 elements, 2,000 steps | 24,008 | <span class="perf-result perf-gain"><strong>16,008</strong> <small>↓ 33.3%</small></span> |
| Elapsed time | Two-layer ANN with squared loss, 30,000 steps | 430.27 ms | <span class="perf-result perf-slight-gain"><strong>426.65 ms</strong> <small>↓ 0.8%</small></span> |
| C++ allocation calls | Two-layer ANN with squared loss, 30,000 steps | 1,650,036 | 1,650,036 |

<details>
<summary>Benchmark setup and context</summary>
<p>The fractional-power change uses one pass to scale the incoming gradient for general exponents. The comparison uses commit <code>15d2c0a</code> as the baseline, with fixed inputs on macOS arm64, Apple Clang 21, C++20, <code>-O3 -DNDEBUG</code>, and OpenBLAS 0.3.29 with one thread. Times are medians of seven runs per build with alternating order. Allocation counts come from a separate build that counts C++ <code>operator new</code> calls. Both workloads include a warmup.</p>
</details>

The cubic workload used 33% fewer C++ allocations and produced the same final gradient checksum. The first fused implementation replaced the multiply-based square used by cubic backward with a general `std::pow()` call and ran at roughly 165 ms. The final implementation preserves the multiplication. The final timing ranges overlapped in both workloads. The ANN's final loss checksum matched, and median resident memory held at about **2.50 MiB** before and 2.53 MiB after at 1,000, 10,000, and 20,000 steps.

### Reproduce the power comparison

**Testing commands**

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

Backward scales each broadcasted partial derivative in its existing buffer. The calculation still uses the same coordinate scaling and gradient reduction.

| Metric | Details | Before | After |
| --- | --- | ---: | ---: |
| Median time | Separate partial-derivative buffer → in-place scaling | 827.89 ms | <span class="perf-result perf-slight-gain"><strong>798.47 ms</strong> <small>↓ 3.6%</small></span> |
| Observed time range | Separate partial-derivative buffer → in-place scaling | 820.31–832.70 ms | 788.67–1,074.10 ms |
| C++ allocation calls | Separate partial-derivative buffer → in-place scaling | 540,028 | <span class="perf-result perf-gain"><strong>460,028</strong> <small>↓ 14.8%</small></span> |
| Median RSS at 1,000, 10,000, and 20,000 steps | Separate partial-derivative buffer → in-place scaling | 2.31 MiB at each sample | <span class="perf-result perf-slight-gain"><strong>2.28 MiB at each sample</strong> <small>↓ 1.3%</small></span> |

<details>
<summary>Benchmark setup and context</summary>
<p>The initial <code>atan2()</code> implementation built each broadcasted partial derivative, then allocated a second tensor for multiplication by the incoming gradient. The final implementation multiplies into the partial derivative&#x27;s existing buffer. Both use the same coordinate scaling and broadcast reduction and compute gradients for both operands.</p>
<p>The workload broadcasts coordinates of shapes <code>{64, 1}</code> and <code>{1, 64}</code>, then runs forward and backward for 20,000 steps after warmup. Both builds used fixed inputs on macOS arm64, Apple Clang 21, C++20, <code>-O3 -DNDEBUG</code>, and OpenBLAS 0.3.29 with one thread. Times are medians of seven runs per build with alternating order. A separate build counted C++ <code>operator new</code> calls.</p>
</details>

Both builds produced the same gradient checksum. Scaling in place saved 80,000 allocation calls over the run. The observed timing ranges overlapped, and median resident memory stayed flat at the sampled steps.

### Reproduce the atan2 comparison

Copy the current headers into a scratch include directory. In the copied `rash/tensor.hpp`, replace the loop that scales `partial.rawData` and the following `return partial;` inside `atan2Gradient()` with `return partial * incoming;`.

**Testing commands**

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

Backward reuses the forward exponential value, with the same scaled calculation at the overflow boundary.

| Metric | Details | Before | After |
| --- | --- | ---: | ---: |
| Median time | Recompute exponential → reuse forward value | 129.57 ms | <span class="perf-result perf-gain"><strong>79.97 ms</strong> <small>↓ 38.3%</small></span> |
| Observed time range | Recompute exponential → reuse forward value | 125.66–131.26 ms | 79.71–80.24 ms |
| C++ allocation calls | Recompute exponential → reuse forward value | 160,008 | 160,008 |
| Median RSS at 1,000, 10,000, and 20,000 steps | Recompute exponential → reuse forward value | 2.23 MiB at each sample | <span class="perf-result perf-slight-gain"><strong>2.22 MiB at each sample</strong> <small>↓ 0.4%</small></span> |

<details>
<summary>Benchmark setup and context</summary>
<p>The initial <code>exp2()</code> implementation computed the exponential in both the forward and backward passes. The final implementation reuses the forward value for the derivative. Both versions use a scaled calculation at the forward overflow boundary, where the derivative can still be finite.</p>
<p>The workload runs forward and backward on a 1,024-element tensor for 20,000 steps after warmup. Both builds used fixed inputs on macOS arm64, Apple Clang 21, C++20, <code>-O3 -DNDEBUG</code>, and OpenBLAS 0.3.29 with one thread. Times are medians of seven runs per build with alternating order. A separate build counted C++ <code>operator new</code> calls.</p>
</details>

Reusing the forward values reduced median runtime by about 38% on this workload. Both builds produced the same gradient checksum, and median resident memory stayed flat at the sampled steps.

### Reproduce the exp2 comparison

Copy the current headers into a scratch include directory. In the copied `rash/tensor.hpp`, change the ordinary slope branch in `Tensor::exp2()` from `result * ln2` to `std::exp2(value) * ln2`.

**Testing commands**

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

Multiplication and division write same-shape gradients into existing buffers. The denominator derivative uses one broadcasted buffer, which is scaled in place.

| Metric | Details | Before | After |
| --- | --- | ---: | ---: |
| Elapsed time | Mixed arithmetic forward and backward, 20,000 steps | 526.19 ms | <span class="perf-result perf-gain"><strong>439.45 ms</strong> <small>↓ 16.5%</small></span> |
| C++ allocation calls | Mixed arithmetic forward and backward, 20,000 steps | 980,036 | <span class="perf-result perf-gain"><strong>780,036</strong> <small>↓ 20.4%</small></span> |
| Elapsed time | Long-loop graph retention, 20,000 steps | 40.83 ms | <span class="perf-result perf-gain"><strong>38.08 ms</strong> <small>↓ 6.7%</small></span> |
| C++ allocation calls | Long-loop graph retention, 20,000 steps | 420,007 | <span class="perf-result perf-gain"><strong>380,007</strong> <small>↓ 9.5%</small></span> |
| Elapsed time | Two-layer ANN, 30,000 steps | 411.25 ms | <span class="perf-result perf-slight-gain"><strong>410.31 ms</strong> <small>↓ 0.2%</small></span> |
| C++ allocation calls | Two-layer ANN, 30,000 steps | 1,650,036 | 1,650,036 |
| Elapsed time | 32 × 32 matmul forward and backward, 20,000 steps | 145.25 ms | <span class="perf-result perf-slight-gain"><strong>145.21 ms</strong> <small>↓ &lt;0.1%</small></span> |
| C++ allocation calls | 32 × 32 matmul forward and backward, 20,000 steps | 200,024 | 200,024 |
| Elapsed time | Softmax forward and backward, 500 steps | 112.23 ms | <span class="perf-result perf-slight-gain"><strong>111.43 ms</strong> <small>↓ 0.7%</small></span> |
| C++ allocation calls | Softmax forward and backward, 500 steps | 10,006 | 10,006 |

<details>
<summary>Benchmark setup and context</summary>
<p>The initial screen used fixed workloads for two-layer training, a mixed elementwise expression, matrix products with and without backward, broadcasting, broadcast reduction, a standalone reduction, Softmax, cubic power, and long-loop retention. The workloads have different shapes and iteration counts. In the mixed expression, separate instrumentation around each backward callback attributed about 138 ms and 200,000 allocation calls to division and about 89 ms and 80,000 calls to multiplication over 20,000 steps. These were the two largest callback times in that expression.</p>
<p>The updated path accumulates same-shape multiplication and division numerator gradients into existing buffers. For the denominator of a division, it computes the broadcasted derivative in one buffer and scales it in place. The existing broadcast reduction adds contributions back to the operand shape.</p>
<p>The comparison uses commit <code>c9da119</code> as the baseline. Both builds used macOS arm64, Apple Clang 21 in C++20 mode, <code>-O3 -DNDEBUG</code>, and OpenBLAS 0.3.29 with one thread. Inputs are fixed, there is no per-step logging, and each workload warms up before measurement. Timings are medians of seven alternating runs. Allocation calls come from separate instrumented binaries and count C++ <code>operator new</code> calls.</p>
</details>

The mixed expression ran about 16% faster and saved 200,000 allocation calls. Its timing ranges were 519.27–528.01 ms before and 438.14–452.38 ms after. The ANN, matmul, and Softmax timings were within run-to-run variation. All reported checksums matched. The mixed expression's median RSS was flat at about 2.84 MiB before and **2.80 MiB** after, sampled at 1,000, 10,000, and 20,000 steps. These are resident memory samples.

### Reproduce the comparison

**Testing commands**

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

Tensor initialization reuses a thread-local random engine. The in-place variant also reuses the tensor allocation across fills.

| Metric | Details | Before | After |
| --- | --- | ---: | ---: |
| Elapsed time | 20,000 tensors of shape `{16, 16}`, median time. Updated fresh allocation | 50.13 ms | <span class="perf-result perf-gain"><strong>28.82 ms</strong> <small>↓ 42.5%</small></span> |
| Elapsed time | 20,000 tensors of shape `{16, 16}`, median time. Updated in-place fill | 50.13 ms | <span class="perf-result perf-gain"><strong>26.20 ms</strong> <small>↓ 47.7%</small></span> |
| C++ allocation calls | C++ allocation calls for `{16, 16}`. Updated fresh allocation | 60,001 | 60,001 |
| C++ allocation calls | C++ allocation calls for `{16, 16}`. Updated in-place fill | 60,001 | <span class="perf-result perf-gain"><strong>4</strong> <small>↓ &gt;99.9%</small></span> |
| Elapsed time | 300 tensors of shape `{256, 256}`, median time. Updated fresh allocation | **101.82 ms** | <span class="perf-result perf-slight-loss">103.68 ms <small>↑ 1.8%</small></span> |
| Elapsed time | 300 tensors of shape `{256, 256}`, median time. Updated in-place fill | **101.82 ms** | <span class="perf-result perf-slight-loss">104.56 ms <small>↑ 2.7%</small></span> |
| C++ allocation calls | C++ allocation calls for `{256, 256}`. Updated fresh allocation | 901 | 901 |
| C++ allocation calls | C++ allocation calls for `{256, 256}`. Updated in-place fill | 901 | <span class="perf-result perf-gain"><strong>4</strong> <small>↓ 99.6%</small></span> |

<details>
<summary>Benchmark setup and context</summary>
<p>The baseline creates a tensor with <code>Tensor::rand()</code> and seeds a random engine for each call. The updated default path seeds one engine per thread. The in-place comparison allocates one tensor and fills it repeatedly with <code>init(&quot;uniform&quot;)</code>. All three paths draw from the same uniform distribution. The checksum counts generated values, since the default paths draw from nondeterministically seeded engines. Seeded reference tests verify the sample sequences separately.</p>
<p>The comparison uses commit <code>1de2a8d</code> as the baseline. Builds ran on macOS arm64 with Apple Clang 21, C++20, <code>-O3 -DNDEBUG</code>, and OpenBLAS 0.3.29 with one thread. Each workload warms up. Times are medians of seven alternating runs per path, with no per-step logging. A separate build counted C++ <code>operator new</code> calls.</p>
</details>

The in-place counts include creating the tensor once. The smaller workload benefited from reusing the engine and storage. In the larger workload, both updated variants took slightly longer despite the in-place allocation savings. Median resident memory for the smaller workload stayed flat near 2.13 MiB for both fresh-allocation builds and **2.08 MiB** for the in-place build at steps 1,000, 10,000, and 20,000.

### Reproduce the initialization comparison

**Testing commands**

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

The training case compares manual tensor wiring with a Network containing Linear layers. The prediction case runs the same forward pass with graph recording enabled or disabled.

| Metric | Details | Before | After |
| --- | --- | ---: | ---: |
| Elapsed time | Training. Manual tensor wiring → Network with Linear layers | **411.53 ms** | <span class="perf-result perf-slight-loss">416.56 ms <small>↑ 1.2%</small></span> |
| C++ allocation calls | Training. Manual tensor wiring → Network with Linear layers | **1,650,043** | <span class="perf-result perf-slight-loss">1,650,068 <small>↑ &lt;0.1%</small></span> |
| Elapsed time | Prediction. Forward with graph recording → Forward in inference mode | 218.26 ms | <span class="perf-result perf-gain"><strong>106.34 ms</strong> <small>↓ 51.3%</small></span> |
| C++ allocation calls | Prediction. Forward with graph recording → Forward in inference mode | 750,046 | <span class="perf-result perf-gain"><strong>540,046</strong> <small>↓ 28.0%</small></span> |

<details>
<summary>Benchmark setup and context</summary>
<p>The training comparison uses commit <code>f75620b</code> as the baseline. Both paths use grouped SGD, identical initial weights and inputs, and the same two-layer ANN for 30,000 steps. The second comparison runs the same module and fixed inputs for 30,000 prediction calls, first recording forward graphs and then using inference mode. It measures forward only.</p>
<p>The builds ran on macOS arm64 with Apple Clang 21, C++20, <code>-O3 -DNDEBUG</code>, and OpenBLAS 0.3.29 with one thread. Each workload warms up. Timings are medians from seven runs per path with alternating order. Allocation counts come from separate instrumented builds that count C++ <code>operator new</code> calls.</p>
</details>

Training loss checksums matched. The module build took about 1.2% longer at the median, with timing ranges of 402.92–414.73 ms for manual wiring and 414.23–420.72 ms for the module. For forward-only prediction, inference reduced median runtime by about 51% and saved 210,000 allocation calls with the same output checksum. Median resident memory stayed flat at the 1,000-, 10,000-, and 20,000-step samples for each path.

### Reproduce the network comparison

**Testing commands**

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

Compact linking strips unused code and symbols from the test executables. The OpenBLAS shared library is external to the measured files.

| Metric | Details | Before | After |
| --- | --- | ---: | ---: |
| Executable size | `aBitMoreComplexFunction`. 18.3% smaller. OpenBLAS after build · no | 149,832 bytes | <span class="perf-result perf-gain"><strong>122,440 bytes</strong> <small>↓ 18.3%</small></span> |
| Executable size | `aSimpleANNNetwork`. 19.4% smaller. OpenBLAS after build · yes | 173,392 bytes | <span class="perf-result perf-gain"><strong>139,728 bytes</strong> <small>↓ 19.4%</small></span> |
| Executable size | `fairlyEasyMatmulOperationWithTensorMeta`. 6.9% smaller. OpenBLAS after build · yes | 39,192 bytes | <span class="perf-result perf-gain"><strong>36,488 bytes</strong> <small>↓ 6.9%</small></span> |
| Executable size | `fairlySimpleOptimizationTaskUsingTensors`. 13.4% smaller. OpenBLAS after build · no | 103,064 bytes | <span class="perf-result perf-gain"><strong>89,256 bytes</strong> <small>↓ 13.4%</small></span> |
| Executable size | `tensorRegression`. 18.9% smaller. OpenBLAS after build · yes | 235,136 bytes | <span class="perf-result perf-gain"><strong>190,624 bytes</strong> <small>↓ 18.9%</small></span> |
| Executable size | `headerLink`. 13.8% smaller. OpenBLAS after build · no | 99,848 bytes | <span class="perf-result perf-gain"><strong>86,056 bytes</strong> <small>↓ 13.8%</small></span> |
| Executable size | `tensorMetaTests`. 11.0% smaller. OpenBLAS after build · yes | 156,816 bytes | <span class="perf-result perf-gain"><strong>139,488 bytes</strong> <small>↓ 11.0%</small></span> |
| Executable size | `tensorTests`. 23.4% smaller. OpenBLAS after build · yes | 403,320 bytes | <span class="perf-result perf-gain"><strong>309,000 bytes</strong> <small>↓ 23.4%</small></span> |
| Executable size | `optimizerTests`. 24.4% smaller. OpenBLAS after build · no | 141,680 bytes | <span class="perf-result perf-gain"><strong>107,072 bytes</strong> <small>↓ 24.4%</small></span> |
| Executable size | `networkTests`. 18.8% smaller. OpenBLAS after build · yes | 195,216 bytes | <span class="perf-result perf-gain"><strong>158,448 bytes</strong> <small>↓ 18.8%</small></span> |
| Executable size | Total. 18.8% smaller | 1,697,496 bytes | <span class="perf-result perf-gain"><strong>1,378,600 bytes</strong> <small>↓ 18.8%</small></span> |
| Executable size | Makefile ANN · GCC 14 C++20, compact linking | 156,072 bytes | <span class="perf-result perf-slight-gain"><strong>151,648 bytes</strong> <small>↓ 2.8%</small></span> |
| Executable size | Apple Clang ANN · compact linking, MinSizeRel and IPO | — | 105,792 bytes |
| Elapsed time | Makefile ANN · compact linking | **417.76 ms** | <span class="perf-result perf-slight-loss">419.91 ms <small>↑ 0.5%</small></span> |
| Elapsed time | Makefile ANN · compact linking and -Os | **417.76 ms** | <span class="perf-result perf-loss">542.90 ms <small>↑ 30.0%</small></span> |
| Resident memory | Makefile ANN · compact linking | **2.52 MiB** | <span class="perf-result perf-slight-loss">2.55 MiB <small>↑ 1.2%</small></span> |
| Resident memory | Makefile ANN · compact linking and -Os | 2.52 MiB | <span class="perf-result perf-slight-gain"><strong>2.41 MiB</strong> <small>↓ 4.4%</small></span> |

<details>
<summary>Benchmark setup and context</summary>
<p>A small program built with <code>rash/tensor.hpp</code> was 81,264 bytes, the same size as the version built with <code>rash/rash.hpp</code>. Both programs included RASH at compile time. The linker reduced executable sizes by removing unused code and symbols. The OpenBLAS shared library is external to these executable files.</p>
<p>The comparison rebuilt all ten tests from the same sources with compact linking disabled and enabled. Both runs used Apple Clang 21, C++17, Release settings, and OpenBLAS 0.3.29 on macOS arm64. All ten tests passed in both builds. Sizes are measured in bytes, and the last column shows the compact build&#x27;s direct dynamic dependencies as inspected by <code>otool -L</code>.</p>
</details>

The compiler dependency files for all 11 test sources list RASH headers. Before compact linking, all ten executables listed OpenBLAS as a dynamic dependency. Four compact executables dropped that unused dependency.

With Homebrew GCC 14 and C++20, the Makefile ANN measured 156,072 bytes with compact linking disabled and **151,648 bytes** with compact linking. Apple Clang's ANN measured 105,792 bytes with compact linking, `MinSizeRel`, and `-DCMAKE_INTERPROCEDURAL_OPTIMIZATION=ON`. Link-time optimization support depends on the toolchain.

The Makefile runtime comparison used Apple Clang in C++20 mode and the deterministic 30,000-step network training workload. Across seven alternating runs, median times were **417.76 ms** with compact linking disabled, 419.91 ms with compact linking, and 542.90 ms with compact linking plus `-Os`. The linker-only timing difference was within run-to-run variation. All three variants produced the same loss checksum. Median resident memory stayed flat at the sampled steps, at about 2.52, 2.55, and **2.41 MiB**, respectively.

### Reproduce the build comparison

**Testing commands**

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

The eager reader materializes the whole dataset. The two streaming readers fetch indexed samples and release each batch after it is processed.

| Metric | Details | Before | After |
| --- | --- | ---: | ---: |
| Median runtime | Eager dataset → Callable reader | 23.76 ms | <span class="perf-result perf-gain"><strong>17.46 ms</strong> <small>↓ 26.5%</small></span> |
| Median runtime | Eager dataset → `fetch_item()` subclass | 23.76 ms | <span class="perf-result perf-gain"><strong>17.03 ms</strong> <small>↓ 28.3%</small></span> |
| Median resident memory at batches 1,000, 10,000, and 20,000 | Eager dataset → Callable reader | 84.11 MiB at each sample | <span class="perf-result perf-gain"><strong>2.05 MiB at each sample</strong> <small>↓ 97.6%</small></span> |
| Median resident memory at batches 1,000, 10,000, and 20,000 | Eager dataset → `fetch_item()` subclass | 84.11 MiB at each sample | <span class="perf-result perf-gain"><strong>2.06 MiB at each sample</strong> <small>↓ 97.6%</small></span> |
| C++ allocation calls | Eager dataset → Callable reader | **1** | <span class="perf-result perf-loss">20,000 <small>↑ 1999900.0%</small></span> |
| C++ allocation calls | Eager dataset → `fetch_item()` subclass | **1** | <span class="perf-result perf-loss">20,000 <small>↑ 1999900.0%</small></span> |

<details>
<summary>Benchmark setup and context</summary>
<p>The eager baseline materializes the dataset into one vector before processing it in batches. The streaming path fetches the same indexed data through <code>DataLoader</code> and releases each batch after processing. Its reader signals EOF when the generated samples run out. Both workloads generate 640,000 rows of 16 doubles and process 20,000 batches of 32 rows. The subclass generates rows on demand through <code>fetch_item(int index)</code>.</p>
<p>The builds used Apple Clang 21 in C++20 mode with <code>-O3 -DNDEBUG</code> on macOS arm64. Both workloads warm up before measurement. Timings are medians of seven alternating runs. Allocation counts come from a separate build that counts C++ <code>operator new</code> calls. Resident memory includes the allocator and process overhead.</p>
</details>

All three paths produced the same checksum. The two streaming timings overlapped across runs. The eager path allocates one vector for all rows. Each DataLoader batch allocates a vector sized for at most 32 rows and releases it before the next iteration. The benchmark measures a generated source. File access and decoding can contribute to runtime in other workloads.

### Reproduce the loading comparison

**Testing commands**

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

The eager reader keeps all lines in a vector. TextReader and DataLoader keep one batch of 32 lines at a time.

| Metric | Details | Before | After |
| --- | --- | ---: | ---: |
| Wall time | Eager `std::getline` into a vector → `TextReader` in batches of 32 | 82.15 ms | <span class="perf-result perf-gain"><strong>62.18 ms</strong> <small>↓ 24.3%</small></span> |
| Peak RSS | Eager `std::getline` into a vector → `TextReader` in batches of 32 | 138.47 MiB | <span class="perf-result perf-gain"><strong>1.48 MiB</strong> <small>↓ 98.9%</small></span> |

<details>
<summary>Benchmark setup and context</summary>
<p>This <code>rash-opz</code> pass compares a plain C++ eager file reader with the new <code>TextReader</code> through <code>DataLoader</code>. Both read the same 640,000 LF-terminated lines of 128 bytes. The streaming case releases each batch of 32 lines after consuming it. Both counted 640,000 lines and 81,920,000 payload bytes.</p>
</details>

Five alternating runs per path after warmup, on macOS arm64 with Apple Clang 21, C++20, and `-O3 -DNDEBUG`. This file-only build uses the standard library. The baseline uses the existing C++ eager pattern because RASH previously supplied no file reader. The recorded peak is for the child process on this text workload. CSV has a similar record-at-a-time contract. Image and audio memory depend on the decoded sizes of the files in each batch.

**Testing commands**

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

The WAV reader converts samples through a fixed 16 KiB scratch buffer. The comparison reads the entire encoded payload into scratch before conversion.

| Metric | Details | Before | After |
| --- | --- | ---: | ---: |
| Wall time | Entire encoded payload → Fixed 16 KiB buffer | 53.79 ms | <span class="perf-result perf-slight-gain"><strong>51.22 ms</strong> <small>↓ 4.8%</small></span> |
| Peak RSS | Entire encoded payload → Fixed 16 KiB buffer | 35.33 MiB | <span class="perf-result perf-gain"><strong>24.30 MiB</strong> <small>↓ 31.2%</small></span> |

<details>
<summary>Benchmark setup and context</summary>
<p>The WAV reader decodes samples in a fixed 16 KiB buffer. A matched alternative replaced only that buffer with <code>std::vector&lt;unsigned char&gt; buffer(dataSize)</code>, reading the whole encoded payload before conversion. On macOS arm64 with GCC 14.2, C++20, and <code>-O3 -DNDEBUG</code>, five paired runs gave these medians.</p>
</details>

To reproduce the workload, generate a stereo 48 kHz, 16-bit PCM WAV with 1,440,000 identical frames `(-1024, 2048)`. Call `readWav()` eight times in a fresh process per run, add the second decoded sample to the checksum each time, and destroy the returned clip before the next call. Both paths produced `0.625`. Use `getrusage(RUSAGE_SELF)` for peak RSS on macOS. The timing ranges overlapped, and the memory result applies to a whole-clip decode of this fixture. The returned sample vector still holds the decoded clip.

For CSV, the straightforward quoted-field parser and a span-scanning alternative both consumed 640,000 rows of 16 fields with the same checksum. The paired timing ranges overlapped (288–437 ms and 297–418 ms), so the simpler parser remains in use.

## MP3 and M4A decode buffers

The FFmpeg reader writes converted samples directly into the result vector, removing the temporary allocation and append for each decoded frame.

| Metric | Details | Before | After |
| --- | --- | ---: | ---: |
| Wall time | Temporary vector and append → Direct to the result vector | 125.37 ms | <span class="perf-result perf-slight-gain"><strong>122.39 ms</strong> <small>↓ 2.4%</small></span> |
| Peak RSS | Temporary vector and append → Direct to the result vector | **69.08 MiB** | <span class="perf-result perf-slight-loss">69.09 MiB <small>↑ &lt;0.1%</small></span> |

<details>
<summary>Benchmark setup and context</summary>
<p>The optional FFmpeg reader converts each decoded frame directly into the result vector. The comparison build converts into a temporary vector for each frame and appends that vector. This is a comparison between implementations of the new API.</p>
</details>

Seven alternating runs per path after warmup, with Apple Clang 21, C++20, `-O3 -DNDEBUG`, and FFmpeg 7.1.1 on macOS arm64. Both decoded 23,052,288 samples and produced the same checksum of approximately 0.604183. Timing ranges overlapped and peak RSS was effectively unchanged. Direct conversion removes one temporary allocation and copy per decoded frame. The returned clip still owns all decoded samples.

To reproduce, generate a 30-second stereo AAC clip and decode it eight times in a fresh process for each run. Read `samples[1001]` into a checksum and release the clip before the next call. Measure the loop with `std::chrono::steady_clock` and the process peak with `getrusage(RUSAGE_SELF)` on macOS.

**Testing commands**

```sh
ffmpeg -nostdin -v error -f lavfi \
  -i 'aevalsrc=0.25*sin(2*PI*440*t)|0.125*cos(2*PI*880*t):s=48000:d=30' \
  -c:a aac stereo.m4a
```

## Stacking TensorMeta samples

Direct stacking appends one sample at a time. A bounded reserve hint reduces output buffer growth, while the manual baseline keeps the entire batch of source samples during the copy.

| Metric | Details | Before | After |
| --- | --- | ---: | ---: |
| Wall time | Collect samples and stack manually → Direct stacking with normal vector growth | **34.01 ms** | <span class="perf-result perf-loss">54.56 ms <small>↑ 60.4%</small></span> |
| Wall time | Collect samples and stack manually → Direct stacking with a bounded reserve hint | 34.01 ms | <span class="perf-result perf-gain"><strong>31.42 ms</strong> <small>↓ 7.6%</small></span> |
| Peak RSS | Collect samples and stack manually → Direct stacking with normal vector growth | **25.44 MiB** | <span class="perf-result perf-slight-loss">25.78 MiB <small>↑ 1.3%</small></span> |
| Peak RSS | Collect samples and stack manually → Direct stacking with a bounded reserve hint | 25.44 MiB | <span class="perf-result perf-gain"><strong>14.13 MiB</strong> <small>↓ 44.5%</small></span> |

<details>
<summary>Benchmark setup and context</summary>
<p>The tensor loader appends one sample at a time into the output vector. The manual baseline collects a full batch of <code>TensorMeta</code> samples first, then copies their values into a reserved output vector. An experimental tensor loader grew its output vector on demand without a reserve hint. All three produced checksum 131008.</p>
</details>

Seven runs per path after warmup, rotating the order, with Apple Clang 21 and C++20 `-O3 -DNDEBUG` on macOS arm64. The direct loader keeps at most one sample payload alongside its growing output. It waits until the second sample before reserving and caps speculative reservation at 16 MiB. The cap only affects the initial reservation. A larger decoded batch can still require additional space.

To reproduce, return 2,048 generated `TensorMeta` samples of shape `{128, 128, 3}`, every value filled with its zero-based sample index. Read 32 samples at a time, sum the first and last value of each batch, and release it. The manual path first calls `DataLoader<TensorMeta>::next()`, reserves the full output size, then copies each sample into that output. For the no-hint comparison, omit the `reserve()` call in `TensorDataLoader`. Time the loop with `std::chrono::steady_clock` and read process peak RSS with `getrusage(RUSAGE_SELF)` on macOS. This measures in-memory collation, independent of file decoding or model execution.

## Channel-first image reads

PPM decoding writes directly into channel planes using a 16 KiB buffer. The PNG adapter still receives interleaved pixels from stb_image before writing the planes.

| Metric | Details | Before | After |
| --- | --- | ---: | ---: |
| Wall time | Binary PPM | 54.93 ms | <span class="perf-result perf-slight-gain"><strong>54.58 ms</strong> <small>↓ 0.6%</small></span> |
| Peak RSS | Binary PPM | 19.45 MiB | <span class="perf-result perf-gain"><strong>10.44 MiB</strong> <small>↓ 46.3%</small></span> |
| Wall time | PNG via stb_image | 48.46 ms | <span class="perf-result perf-slight-gain"><strong>48.23 ms</strong> <small>↓ 0.5%</small></span> |
| Peak RSS | PNG via stb_image | 19.67 MiB | 19.67 MiB |

<details>
<summary>Benchmark setup and context</summary>
<p>Both paths below produce the same channel-first image. The baseline reads interleaved pixels with the previous reader and copies them into a separate planar vector. The new PPM path writes into the output planes directly from a 16 KiB read buffer. The PNG adapter still reads the interleaved output supplied by stb_image before writing the channel planes.</p>
</details>

Medians of seven alternating runs per path after warmup, on macOS arm64 with Apple Clang 21, C++20, and `-O3 -DNDEBUG`. Each process read and released the same 2048 × 1536 RGB image twelve times. Both paths produced checksum 4896 per format. Timing ranges overlapped for both formats.

To reproduce, generate a binary PPM with RGB values `(x % 256, (x / 8) % 256, (47 + 3 * x) % 256)` at column `x` and repeat that row 1,536 times. Encode a lossless RGB PNG from the same fixture. Read the file twelve times, producing `C × H × W` output for both paths. Add samples at plane offsets 111, 555, and 999 in red, green, and blue respectively to the checksum. Measure the loop with `std::chrono::steady_clock` and process peak RSS with `getrusage(RUSAGE_SELF)` on macOS.

## Tensor slicing

Crops copy contiguous runs. Reverse strided slices traverse each row directly, avoiding the per-element index bookkeeping used by the first generic slice.

| Metric | Details | Before | After |
| --- | --- | ---: | ---: |
| Elapsed time | Crop rows 32–159 and columns 32–223. Dedicated → first generic | 14.70 ms | <span class="perf-result perf-gain"><strong>8.04 ms</strong> <small>↓ 45.3%</small></span> |
| Elapsed time | Crop rows 32–159 and columns 32–223. Dedicated → final | 14.70 ms | <span class="perf-result perf-gain"><strong>8.52 ms</strong> <small>↓ 42.0%</small></span> |
| Peak RSS | Crop rows 32–159 and columns 32–223. Dedicated → final | **10.31 MiB** | <span class="perf-result perf-slight-loss">10.36 MiB <small>↑ 0.5%</small></span> |
| Elapsed time | Read every second column in reverse. Dedicated → first generic | **15.59 ms** | <span class="perf-result perf-loss">120.63 ms <small>↑ 673.8%</small></span> |
| Elapsed time | Read every second column in reverse. Dedicated → final | **15.59 ms** | <span class="perf-result perf-loss">16.75 ms <small>↑ 7.4%</small></span> |
| Peak RSS | Read every second column in reverse. Dedicated → final | **10.31 MiB** | <span class="perf-result perf-slight-loss">10.36 MiB <small>↑ 0.5%</small></span> |

<details>
<summary>Benchmark setup and context</summary>
<p>Both forward paths reuse the source tensor and allocate one result per slice. The crop copies contiguous runs. The reverse slice reads each strided row into the output before updating its outer indices. The baseline uses dedicated nested loops and reserves the output vector. The first generic implementation instead advanced the full index state for each selected element in strided slices.</p>
</details>

Medians of five rotated runs per path after warmup on macOS arm64 with Apple Clang 21, C++20, and `-O3 -DNDEBUG`. To reproduce, fill a `{16, 192, 256}` tensor with successive doubles starting at 1. Run each operation 100 times and add result elements `(iteration * 557) % outputSize` and `outputSize - 1` to a checksum. Use `x.slice({{}, {32, 160}, {32, 224}})` and `x.slice(-1, std::nullopt, std::nullopt, -2)` for the two cases. Measure elapsed time around the loop with `std::chrono::steady_clock` and peak RSS with `getrusage(RUSAGE_SELF)` on macOS. Checksums matched for every path. The profile covers `TensorMeta` forward slicing. `Tensor::permute()` reuses the existing metadata permutation kernel.

## Consolidated media headers

Audio and image headers were consolidated without changing decoder algorithms. The comparison measures compile time and stripped executable size.

| Metric | Details | Before | After |
| --- | --- | ---: | ---: |
| Compile and link time | Previous headers → Consolidated headers | **529.29 ms** | <span class="perf-result perf-slight-loss">529.59 ms <small>↑ 0.1%</small></span> |
| Stripped executable size | Previous headers → Consolidated headers | 38,848 bytes | 38,848 bytes |

<details>
<summary>Benchmark setup and context</summary>
<p>A file-only executable that calls <code>readWav()</code> and <code>readImage()</code> was built against the previous and consolidated headers with both optional codecs disabled. Each executable reported 24,000 samples for the same stereo PCM fixture and 9,437,184 pixels for the same RGB PPM fixture.</p>
</details>

Five alternating runs per version after warmup on macOS arm64 with Apple Clang 21, C++20, `-O3 -DNDEBUG`, and `-Wl,-dead_strip,-x`. To reproduce, include `rash/data/audio.hpp` and `rash/data/image.hpp` in one translation unit and call either reader based on a command-line argument. Compile once per run with the appropriate checkout on the include path. Both executables listed only libc++ and libSystem as dynamic dependencies. The timing ranges overlapped. This pass measured build time and binary size because the decoder code was moved without algorithm changes.

## Dataset transform costs

Nearest resize copies a single sample per output pixel, and text normalization folds whitespace in one pass. The audio probe tests computing the normalization factor once per window.

| Metric | Details | Before | After |
| --- | --- | ---: | ---: |
| Wall time | Resize 240 RGB images from 640 × 480 to 224 × 224 with nearest-neighbor sampling | 48.26 ms | <span class="perf-result perf-gain"><strong>13.32 ms</strong> <small>↓ 72.4%</small></span> |
| Peak RSS | Resize 240 RGB images from 640 × 480 to 224 × 224 with nearest-neighbor sampling | 2.45 MiB | 2.45 MiB |
| Wall time | Normalize a whitespace-heavy line 3,500 times | 96.39 ms | <span class="perf-result perf-gain"><strong>67.57 ms</strong> <small>↓ 29.9%</small></span> |
| Peak RSS | Normalize a whitespace-heavy line 3,500 times | 2.64 MiB | <span class="perf-result perf-gain"><strong>2.28 MiB</strong> <small>↓ 13.6%</small></span> |
| Elapsed time | Audio downsampling · per-weight division → precomputed window factor | 23.74 ms | <span class="perf-result perf-slight-gain"><strong>23.03 ms</strong> <small>↓ 3.0%</small></span> |
| Peak RSS | Audio downsampling · same decoded clips | **6.22 MiB** | <span class="perf-result perf-slight-loss">6.23 MiB <small>↑ 0.2%</small></span> |

<details>
<summary>Benchmark setup and context</summary>
<p>The nearest-neighbor resize fast path copies samples directly. The first implementation used the same interpolation arithmetic as bilinear resize, with both interpolation weights zero. Text normalization folds whitespace in one pass. Its comparison path splits the input into token strings and joins them with spaces.</p>
</details>

Medians of five alternating runs per path after warmup, on macOS arm64 with Apple Clang 21, C++20, and `-O3 -DNDEBUG`. For the resize workload, fill a CHW image with bytes `(17 * index) % 256`. At iteration `i`, sum output pixel `(373 * i) % outputSize`. Both paths produced checksum 31006. For the text workload, build the line from 550 copies of `"   alpha\t beta\n gamma   "`, and at iteration `i` add the output length and byte `(17 * i) % outputSize`. Both paths produced checksum 33043600. Measure the loop with `std::chrono::steady_clock` and peak RSS with `getrusage(RUSAGE_SELF)` on macOS.

For audio downsampling, computing each window's normalization factor once took a median **23.03 ms** versus 23.74 ms for dividing every source weight by the window width. Peak RSS was 6.23 MiB versus **6.22 MiB** and the timing ranges overlapped. The same build setup resampled five seconds of 48 kHz stereo to 16 kHz 64 times per run. Set source sample `j` to `j % 17` and sum output sample `(37 * iteration) % outputSize` after each conversion. Both paths produced approximately 516.666667.

## Navbar ribbon asset

The navbar moved from separate 96 px animations to a shared 64 px asset, then to palette-specific interior overlays. The README uses composited WebP marks.

| Metric | Details | Before | After |
| --- | --- | ---: | ---: |
| WebP asset size | Light theme | 340,478 bytes | <span class="perf-result perf-gain"><strong>160,422 bytes</strong> <small>↓ 52.9%</small></span> |
| WebP asset size | Dark theme | 319,280 bytes | <span class="perf-result perf-gain"><strong>160,422 bytes</strong> <small>↓ 49.8%</small></span> |
| WebP asset size | Total on disk | 659,758 bytes | <span class="perf-result perf-gain"><strong>160,422 bytes</strong> <small>↓ 75.7%</small></span> |
| WebP asset size | Navbar · shared 64 px WebP → Glacier interior overlay | 160,422 bytes | <span class="perf-result perf-gain"><strong>123,390 bytes</strong> <small>↓ 23.1%</small></span> |
| WebP asset size | Navbar · shared 64 px WebP → Graphite interior overlay | 160,422 bytes | <span class="perf-result perf-gain"><strong>98,956 bytes</strong> <small>↓ 38.3%</small></span> |
| WebP asset size | README Glacier · first 144 px encode → 112 px encode | 485,958 bytes | <span class="perf-result perf-gain"><strong>315,022 bytes</strong> <small>↓ 35.2%</small></span> |
| WebP asset size | README Graphite · first 144 px encode → 112 px encode | 436,768 bytes | <span class="perf-result perf-gain"><strong>288,182 bytes</strong> <small>↓ 34.0%</small></span> |
| WebP asset size | Glacier navbar · overlay → continuous loop | **123,390 bytes** | <span class="perf-result perf-slight-loss">128,122 bytes <small>↑ 3.8%</small></span> |
| WebP asset size | Graphite navbar · overlay → continuous loop | **98,956 bytes** | <span class="perf-result perf-slight-loss">103,292 bytes <small>↑ 4.4%</small></span> |
| WebP asset size | Glacier README · 112 px encode → continuous loop | 315,022 bytes | <span class="perf-result perf-slight-gain"><strong>313,414 bytes</strong> <small>↓ 0.5%</small></span> |
| WebP asset size | Graphite README · 112 px encode → continuous loop | 288,182 bytes | <span class="perf-result perf-slight-gain"><strong>286,044 bytes</strong> <small>↓ 0.7%</small></span> |

<details>
<summary>Benchmark setup and context</summary>
<p>The first encoded preview used two 96 × 96 WebP files at 20 frames per second. The earlier navbar used a shared 64 × 64 WebP at 16 frames per second. At the rendered 24 px size the animation remains visible through all three crossings. The dark theme recolors the shared file in CSS. Reduced motion uses the static logo.</p>
</details>

Measured on macOS with `wc -c` on files produced by the animation generator. The baseline used two palettes, 60 simulation steps, and WebP quality 82. The shared asset uses one palette, 48 steps, and quality 78. These measurements cover encoded size. Regenerate the current asset with `python3 branding/build_ribbon.py`.

The follow-up uses the original publishing PNGs and animated interior overlays at 72 × 72 pixels. The Glacier overlay is **123,390 bytes** and Graphite is **98,956 bytes**. The navbar requests the current palette only. The per-theme payload is smaller than the shared full-mark WebP. Together the two overlays take 222,346 bytes on disk. Regenerate them with the same command above.

The README composites each PNG with its matching overlay into one transparent WebP. Reducing the first 144 px encode at quality 82 to 112 px at quality 76 reduced Glacier from 485,958 to **315,022 bytes** and Graphite from 436,768 to **288,182 bytes**. Both encodes use the same 49 frames and single circuit. Chrome verified palette selection and the reduced-motion PNG fallback at the README's 96 px display size. The navbar overlays regenerate byte for byte.

Continuous playback uses 48 distinct frames over three seconds. The WebPs set the repeat count to unlimited and omit the duplicate endpoint. The looping navbar overlays are 128,122 bytes for Glacier and 103,292 bytes for Graphite. The looping README marks are 313,414 and 286,044 bytes, respectively.

**Testing command**

```sh
python3 branding/build_ribbon.py
```

## API overhead profile

Isolated probes skip unused CSV and text allocations, remove shape-prefix copies from batched matmul, and simplify broadcast-row bookkeeping. The table compares each probe with the current path.

| Metric | Details | Before | After |
| --- | --- | ---: | ---: |
| Elapsed time | CSV, every 64th data record. Constructing field strings and row vectors for skipped records | 197.17 ms | <span class="perf-result perf-gain"><strong>82.84 ms</strong> <small>↓ 58.0%</small></span> |
| Elapsed time | CSV, one column from every record. Constructing strings for eleven unrequested columns | 197.65 ms | <span class="perf-result perf-gain"><strong>90.01 ms</strong> <small>↓ 54.5%</small></span> |
| Elapsed time | Text, every 64th line. Reallocating a string for each skipped line | 17.29 ms | <span class="perf-result perf-gain"><strong>13.48 ms</strong> <small>↓ 22.0%</small></span> |
| Elapsed time | Batched matmul, eight 2 × 2 products per call. Copying two batch-shape prefixes before broadcasting | 258.82 ms | <span class="perf-result perf-gain"><strong>237.88 ms</strong> <small>↓ 8.1%</small></span> |
| Elapsed time | Batched matmul, eight 32 × 32 products per call. The same shape copies, with overlapping timing ranges | 14.74 ms | <span class="perf-result perf-slight-gain"><strong>14.42 ms</strong> <small>↓ 2.2%</small></span> |
| Elapsed time | Tiny ANN training, 30,000 steps. Carry bookkeeping for rank-two broadcast rows, with overlapping timing ranges | 347.82 ms | <span class="perf-result perf-slight-gain"><strong>342.99 ms</strong> <small>↓ 1.4%</small></span> |
| Elapsed time | Skipped text reads · per-line scratch → stream ignore | **17.42 ms** | <span class="perf-result perf-loss">105.00 ms <small>↑ 502.8%</small></span> |
| Elapsed time | Rank-two broadcast · isolated bias add | 29.93 ms | <span class="perf-result perf-gain"><strong>27.63 ms</strong> <small>↓ 7.7%</small></span> |

<details>
<summary>Benchmark setup and context</summary>
<p>The current-code baseline is commit <code>a39ef73</code>. This profile used macOS arm64, Apple Clang 21, C++20, and <code>-O3 -DNDEBUG</code>. Tensor runs used OpenBLAS 0.3.29 with one thread. Times are medians of seven separate runs per path. Comparisons alternate baseline and candidate order. The candidates are isolated probes, and the production headers used by this checkout still use the baseline paths.</p>
</details>

The CSV probes still scan skipped bytes and validate separators, quotes, and multiline records. The projection probe materializes only column 11. Its result is a candidate for an opt-in API. Sequential CSV reads that returned all fields were within run-to-run variation when only the skip path changed. Replacing skipped text reads with `std::istream::ignore` took 105.00 ms in a separate comparison against **17.42 ms** for the current reader. Reusing a scratch string with `std::getline` performed better in the tested workload. Median reader process peak RSS remained between 1.33 and 1.46 MiB across the probes. These measurements establish a time benefit for the selected fixtures.

The training baseline took 354.20 ms and made 1,650,036 calls to C++ `operator new` in the separate allocation build. Phase instrumentation measured 183.73 ms forward, 160.03 ms backward, and 1.08 ms updating parameters. Training RSS stayed at 2.53 MiB at 1,000, 10,000, and 20,000 steps. The discarded-branch benchmark stayed at 2.25 MiB at the same checkpoints. A four-second macOS sample of the extended ANN run showed ReLU forward, memory initialization, BLAS kernels, and broadcast gradient accumulation among the largest groups of top-of-stack samples. The rank-two broadcast probe improved the isolated bias-add case from 29.93 to **27.63 ms**. The full training ranges overlapped.

### Reproduce the workloads

Use `benchmarks/profile.cpp` and the build flags under [CPU hot-path pass](#cpu-hot-path-pass). Run `training --phases`, `training`, `broadcast`, `broadcast-gradient`, and `retention` in separate processes. Build with `-DRASH_BENCH_ALLOCATIONS` for allocation counts. For a longer sampling target, change the benchmark's training iteration count to 650,000 in a temporary copy.

For the reader probes, generate 120,000 CSV records with CRLF separators. Each record starts with `"a ""quoted"", value with embedded\nnewline"` containing a literal newline, then ten `abcdefghijklmnopqrstuvwxyz-0123456789` fields, then `selected-column`. Generate 120,000 text lines by repeating `long text payload ` 24 times per line and ending each line with CRLF. Request indices `0, 64, 128, …` for the sparse cases. Sum the last field's length plus its first byte for CSV, and the line's length plus its first byte for text. The baseline and probes had matching checksums. C++17 reader edge checks covered malformed skipped CSV records, multiline and final records, EOF, and rewinding.

The matmul shapes are `[1, 4, width, width]` and `[2, 1, width, width]`, filled with 0.5 and 0.25. After 1,000 warmup calls, measure 400,000 calls at width 2 and 1,000 calls at width 32. Both paths call the same BLAS routine and produced identical checksums.

## Redundant shape-check pass

Equal-shape gradient addition shares the elementwise addition loop after a single successful shape comparison. Broadcasted gradients still require shape validation.

| Metric | Details | Before | After |
| --- | --- | ---: | ---: |
| Elapsed time | Three million equal-shape additions | 18.123 ms | <span class="perf-result perf-gain"><strong>13.532 ms</strong> <small>↓ 25.3%</small></span> |
| Observed timing range | Three million equal-shape additions | 17.991–18.763 ms | 13.473–13.990 ms |
| Elapsed time | ANN, 30,000 training steps | 355.551 ms | <span class="perf-result perf-slight-gain"><strong>350.382 ms</strong> <small>↓ 1.5%</small></span> |
| Observed timing range | ANN, 30,000 training steps | 349.628–364.523 ms | 347.488–356.611 ms |
| Elapsed time | Mixed arithmetic, 20,000 backward passes | 397.236 ms | <span class="perf-result perf-slight-gain"><strong>381.363 ms</strong> <small>↓ 4.0%</small></span> |
| Observed timing range | Mixed arithmetic, 20,000 backward passes | 381.633–408.979 ms | 377.568–392.813 ms |
| Elapsed time | Matmul backward, 20,000 passes | 125.070 ms | <span class="perf-result perf-slight-gain"><strong>125.033 ms</strong> <small>↓ &lt;0.1%</small></span> |
| Observed timing range | Matmul backward, 20,000 passes | 123.347–129.001 ms | 123.174–125.619 ms |
| Elapsed time | Three million tensor constructions · existing overflow check → widened product probe | 161.33 ms | <span class="perf-result perf-slight-gain"><strong>160.34 ms</strong> <small>↓ 0.6%</small></span> |

<details>
<summary>Benchmark setup and context</summary>
<p>The equal-shape branch of <code>TensorMeta::addBroadcastGradient</code> used to call <code>operator+=</code>, which compared the same shapes again. Both entry points now share the element-wise addition loop after one successful shape comparison. The broadcast path still validates the incoming gradient shape.</p>
</details>

Medians of eight rotated runs per build using the `a39ef73` baseline, Apple Clang 21 on macOS arm64, C++20, `-O3 -DNDEBUG`, and OpenBLAS 0.3.29 with one thread. Checksums matched. The focused workload creates two `[2, 2, 2, 1]` metadata tensors, fills the incoming gradient with 0.25, and calls `gradient.addBroadcastGradient(incoming)` ten thousand times before timing three million calls. Observe the gradient storage in the loop and accumulate `gradient.rawData[i % 8]` into a checksum. Run `training`, `arithmetic`, and `matmul-backward` with `benchmarks/profile.cpp` for the other cases. Only the focused workload showed a clean timing separation. Median training RSS at 20,000 steps was 2.56 MiB before and after. The separate allocation builds each made 1,650,036 calls to C++ `operator new` during training. The tensor and tensor metadata suites and the tensor regression suite passed in both C++17 and C++20. The regression suite also passed with AddressSanitizer and UndefinedBehaviorSanitizer.

A separate probe replaced the division used to check shape overflow with a widened product and range check. It took **160.34 ms** versus 161.33 ms for three million small tensor constructions, with overlapping ranges. The original overflow logic is retained. Matrix debug assertions already compile out in the measured release build.

## CSV and text reader pass

The CSV reader validates full, projected, and skipped records with one parser and copies contiguous field contents in chunks. Indexed text reads reuse one scratch string.

| Metric | Details | Before | After |
| --- | --- | ---: | ---: |
| Elapsed time | CSV, return every 64th record | 196.68 ms | <span class="perf-result perf-gain"><strong>43.35 ms</strong> <small>↓ 78.0%</small></span> |
| Peak RSS | CSV, return every 64th record | 1.41 MiB | 1.41 MiB |
| Elapsed time | CSV, return every full record | 197.34 ms | <span class="perf-result perf-gain"><strong>94.77 ms</strong> <small>↓ 52.0%</small></span> |
| Peak RSS | CSV, return every full record | 1.41 MiB | 1.41 MiB |
| Elapsed time | CSV, return one column from every record | 198.19 ms | <span class="perf-result perf-gain"><strong>49.85 ms</strong> <small>↓ 74.8%</small></span> |
| Peak RSS | CSV, return one column from every record | 1.42 MiB | <span class="perf-result perf-gain"><strong>1.34 MiB</strong> <small>↓ 5.6%</small></span> |
| Elapsed time | CSV, return every full record with one-character fields | 27.18 ms | <span class="perf-result perf-gain"><strong>17.56 ms</strong> <small>↓ 35.4%</small></span> |
| Peak RSS | CSV, return every full record with one-character fields | 1.39 MiB | <span class="perf-result perf-slight-gain"><strong>1.34 MiB</strong> <small>↓ 3.6%</small></span> |
| Elapsed time | Text, return every 64th line | 17.39 ms | <span class="perf-result perf-gain"><strong>13.73 ms</strong> <small>↓ 21.0%</small></span> |
| Peak RSS | Text, return every 64th line | **1.47 MiB** | <span class="perf-result perf-slight-loss">1.48 MiB <small>↑ 0.7%</small></span> |
| Elapsed time | Text, return every line | **17.86 ms** | <span class="perf-result perf-slight-loss">18.04 ms <small>↑ 1.0%</small></span> |
| Peak RSS | Text, return every line | **1.47 MiB** | <span class="perf-result perf-slight-loss">1.48 MiB <small>↑ 0.7%</small></span> |

<details>
<summary>Benchmark setup and context</summary>
<p>The shipped CSV reader shares syntax validation across full rows, projected rows, and skipped rows. It copies contiguous field contents in chunks and uses the last full row&#x27;s width as a capped capacity hint. The text reader reuses one scratch string within an indexed scan.</p>
</details>

Apple Clang 21 on macOS arm64, C++20, and `-O3 -DNDEBUG`. Times and process peak RSS are medians of seven runs per workload and build after warming the file cache, with baseline and updated runs alternated. Returned-data checksums matched. The sequential text timing ranges overlapped. For the single-column comparison, the baseline builds a full row and consumes only the last field.

Use the fixtures in the [API overhead profile](#reproduce-the-workloads), plus a short-field fixture made from 120,000 copies of `1,2,3,4,5,6,7,8,9,0,1,2\n`. The checked-in benchmark can compile against the original headers and the updated ones.

**Testing commands**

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

The initial layer measurements cover direct convolution, BatchNorm, Dropout, and causal attention. A follow-up bypasses head-layout copies for one-head attention.

| Metric | Details | Before | After |
| --- | --- | ---: | ---: |
| Elapsed time | Conv2d, `[2, 3, 24, 24]`, eight 3 × 3 filters. Training, 375 steps | — | 194.64 ms |
| Peak RSS | Conv2d, `[2, 3, 24, 24]`, eight 3 × 3 filters. Training, 375 steps | — | 2.48 MiB |
| Elapsed time | Conv2d, `[2, 3, 24, 24]`, eight 3 × 3 filters. Inference, 375 steps | — | 52.35 ms |
| Peak RSS | Conv2d, `[2, 3, 24, 24]`, eight 3 × 3 filters. Inference, 375 steps | — | 2.27 MiB |
| Elapsed time | BatchNorm, `[8, 16, 16, 16]`. Training, 400 steps | — | 50.32 ms |
| Peak RSS | BatchNorm, `[8, 16, 16, 16]`. Training, 400 steps | — | 3.52 MiB |
| Elapsed time | BatchNorm, `[8, 16, 16, 16]`. Inference, 400 steps | — | 3.63 ms |
| Peak RSS | BatchNorm, `[8, 16, 16, 16]`. Inference, 400 steps | — | 2.66 MiB |
| Elapsed time | Dropout, `[8, 16, 16, 16]`, probability 0.25. Training, 400 steps | — | 151.79 ms |
| Peak RSS | Dropout, `[8, 16, 16, 16]`, probability 0.25. Training, 400 steps | — | 3.47 MiB |
| Elapsed time | Dropout, `[8, 16, 16, 16]`, probability 0.25. Inference, 400 steps | — | 1.63 ms |
| Peak RSS | Dropout, `[8, 16, 16, 16]`, probability 0.25. Inference, 400 steps | — | 2.66 MiB |
| Elapsed time | Causal attention, `[2, 32, 32]`, four heads. Training, 600 steps | — | 90.95 ms |
| Peak RSS | Causal attention, `[2, 32, 32]`, four heads. Training, 600 steps | — | 3.53 MiB |
| Elapsed time | Causal attention, `[2, 32, 32]`, four heads. Inference, 600 steps | — | 46.21 ms |
| Peak RSS | Causal attention, `[2, 32, 32]`, four heads. Inference, 600 steps | — | 2.69 MiB |
| Elapsed time | Causal attention, `[2, 32, 32]`, one head. Training, 600 steps | — | 62.09 ms |
| Peak RSS | Causal attention, `[2, 32, 32]`, one head. Training, 600 steps | — | 3.03 MiB |
| Elapsed time | Causal attention, `[2, 32, 32]`, one head. Inference, 600 steps | — | 24.95 ms |
| Peak RSS | Causal attention, `[2, 32, 32]`, one head. Inference, 600 steps | — | 2.53 MiB |
| Elapsed time | One-head attention · bypass head copies in training | 65.51 ms | <span class="perf-result perf-gain"><strong>62.09 ms</strong> <small>↓ 5.2%</small></span> |
| Elapsed time | One-head attention · bypass head copies in inference | 26.58 ms | <span class="perf-result perf-gain"><strong>24.95 ms</strong> <small>↓ 6.1%</small></span> |
| Peak RSS | One-head attention · bypass head copies in training | 3.23 MiB | <span class="perf-result perf-gain"><strong>3.03 MiB</strong> <small>↓ 6.2%</small></span> |

<details>
<summary>Benchmark setup and context</summary>
<p>These baselines use Apple Clang 21 on macOS arm64, C++20, <code>-O3 -DNDEBUG</code>, and OpenBLAS 0.3.29 with one thread. Times and process peak RSS are medians of five runs per workload after ten warmup steps. Training includes gradient clearing and backward. Evaluation uses the same input with recording disabled.</p>
</details>

Conv2d uses a direct kernel and keeps no unfolded image buffer. BatchNorm saves the mean and inverse standard deviation for each channel. Dropout saves one mask byte per element when backward needs it. Attention materializes a query-by-key score matrix for each head, so its memory use grows with both token counts.

The first attention implementation split and merged the head layout even with one head. Bypassing those copies reduced single-head training from 65.51 to **62.09 ms** and evaluation from 26.58 to **24.95 ms**. Single-head training peak RSS moved from 3.23 to **3.03 MiB**. Four-head runs used the same layout in both builds and timing ranges overlapped. The attention checksums matched.

**Testing commands**

```sh
mkdir -p build/profile
layer_cxx=${CXX:-c++}
"$layer_cxx" -std=c++20 -O3 -DNDEBUG -I. benchmarks/layerProfile.cpp \
  $(pkg-config --cflags-only-I --libs openblas) -o build/profile/layers
OPENBLAS_NUM_THREADS=1 build/profile/layers attention-one train
```

Use `conv2d`, `batchnorm`, `dropout`, or `attention` as the first argument for the other workloads. Pass `eval` to profile inference.

### Layer header layout

Layer definitions moved into family headers, then redundant forwarding headers were removed. A later move put activation and optimizer headers into their own families.

| Metric | Details | Before | After |
| --- | --- | ---: | ---: |
| Elapsed time | Family headers. Conv2d, training | **213.51 ms** | <span class="perf-result perf-slight-loss">222.00 ms <small>↑ 4.0%</small></span> |
| Elapsed time | Family headers. BatchNorm, training | 59.03 ms | <span class="perf-result perf-slight-gain"><strong>58.98 ms</strong> <small>↓ 0.1%</small></span> |
| Elapsed time | Family headers. Dropout, training | **176.47 ms** | <span class="perf-result perf-slight-loss">177.37 ms <small>↑ 0.5%</small></span> |
| Elapsed time | Family headers. Four-head attention, training | **117.23 ms** | <span class="perf-result perf-slight-loss">119.35 ms <small>↑ 1.8%</small></span> |
| Peak RSS | Family headers. Four-head attention | **3.50 MiB** | <span class="perf-result perf-slight-loss">3.55 MiB <small>↑ 1.4%</small></span> |
| Elapsed time | Namespace cleanup. Conv2d, training | **287.63 ms** | <span class="perf-result perf-slight-loss">313.59 ms <small>↑ 9.0%</small></span> |
| Elapsed time | Namespace cleanup. BatchNorm, training | 103.79 ms | <span class="perf-result perf-slight-gain"><strong>103.70 ms</strong> <small>↓ 0.1%</small></span> |
| Elapsed time | Namespace cleanup. Dropout, training | **271.00 ms** | <span class="perf-result perf-slight-loss">271.91 ms <small>↑ 0.3%</small></span> |
| Elapsed time | Namespace cleanup. Four-head attention, training | **162.90 ms** | <span class="perf-result perf-slight-loss">162.91 ms <small>↑ &lt;0.1%</small></span> |
| Peak RSS | Namespace cleanup. Four-head attention | **3.52 MiB** | <span class="perf-result perf-slight-loss">3.63 MiB <small>↑ 3.1%</small></span> |
| Stripped executable size | Namespace cleanup | 139,840 bytes | 139,840 bytes |
| Elapsed time | Activation and optimizer folders. Weighted Softmax | 170.54 ms | <span class="perf-result perf-slight-gain"><strong>167.92 ms</strong> <small>↓ 1.5%</small></span> |
| Elapsed time | Activation and optimizer folders. Two-layer SGD training | 636.22 ms | <span class="perf-result perf-slight-gain"><strong>622.01 ms</strong> <small>↓ 2.2%</small></span> |
| Resident memory | Activation and optimizer folders. Training at 20,000 steps | 2.55 MiB | <span class="perf-result perf-slight-gain"><strong>2.52 MiB</strong> <small>↓ 1.2%</small></span> |
| Stripped executable size | Activation and optimizer folders | 189,440 bytes | 189,440 bytes |

Apple Clang 21 on macOS arm64, C++20, `-O3 -DNDEBUG -Wl,-x`, and OpenBLAS 0.3.29 with one thread. Each comparison used five alternating runs. Timing ranges overlapped and checksums matched. Family-header and activation/optimizer moves preserved identical machine-code sections. For both layer-header passes, peak RSS matched for Conv2d, BatchNorm, and Dropout.

### Spatial pooling

Max and average pooling reuse clipped column bounds across planes. Max backward keeps the winning input index, while average pooling retains the window geometry.

| Metric | Details | Before | After |
| --- | --- | ---: | ---: |
| Elapsed time | MaxPool2d training | 141.40 ms | <span class="perf-result perf-slight-gain"><strong>131.46 ms</strong> <small>↓ 7.0%</small></span> |
| Peak RSS | MaxPool2d training | **5.83 MiB** | <span class="perf-result perf-slight-loss">5.86 MiB <small>↑ 0.5%</small></span> |
| Elapsed time | MaxPool2d inference | 113.26 ms | <span class="perf-result perf-gain"><strong>104.08 ms</strong> <small>↓ 8.1%</small></span> |
| Peak RSS | MaxPool2d inference | **3.42 MiB** | <span class="perf-result perf-slight-loss">3.44 MiB <small>↑ 0.6%</small></span> |
| Elapsed time | AvgPool2d training | 174.05 ms | <span class="perf-result perf-gain"><strong>164.12 ms</strong> <small>↓ 5.7%</small></span> |
| Peak RSS | AvgPool2d training | **5.70 MiB** | <span class="perf-result perf-slight-loss">5.77 MiB <small>↑ 1.2%</small></span> |
| Elapsed time | AvgPool2d inference | 76.56 ms | <span class="perf-result perf-gain"><strong>68.66 ms</strong> <small>↓ 10.3%</small></span> |
| Peak RSS | AvgPool2d inference | **3.42 MiB** | <span class="perf-result perf-slight-loss">3.44 MiB <small>↑ 0.6%</small></span> |

<details>
<summary>Benchmark setup and context</summary>
<p>The initial pooling implementation clipped column bounds for every output position. The final implementation computes those bounds once per forward or average-pooling backward pass and reuses them across planes. The temporary bounds take one pair of integers per output column. Max-pooling backward needs one saved input index per output value, while average pooling retains only the dimensions and window settings. Neither layer materializes a tensor of input windows.</p>
<p>Each workload processes <code>[8, 16, 32, 32]</code> with a 3 × 3 kernel, stride 2, and padding 1 for 400 iterations after ten warmup steps. The table reports medians of nine alternating runs on macOS arm64 with Apple Clang 21, C++20, <code>-O3 -DNDEBUG</code>, and OpenBLAS 0.3.29 with one thread. Training includes gradient clearing and backward.</p>
</details>

The forward checksums matched. Max-pooling training times overlapped during a slower run. The other three timing ranges were separate. The peak RSS figures are for the full process.

Use `maxpool2d` or `avgpool2d` with `train` or `eval` in the layer profile command above. To build the prototype, copy the `rash` headers to a separate include root. In `Layout::eachWindow`, remove the column-bounds vector and early return, loop over `int x` from zero to `columns.output`, and pass `columns.window(x)` as the last argument to `visit`. Compile with the same flags and point `-I` to the copied include root.

**Testing commands** · [Build the benchmark](#build-the-layer-benchmark)

```sh
OPENBLAS_NUM_THREADS=1 build/profile/layers maxpool2d train
OPENBLAS_NUM_THREADS=1 build/profile/layers avgpool2d eval
```

### Adaptive pooling, normalization, and embedding

Adaptive pooling recomputes bin geometry. GroupNorm reuses affine values across a spatial channel, and Embedding allocates saved token indices only for backward.

| Metric | Details | Before | After |
| --- | --- | ---: | ---: |
| Elapsed time | AdaptiveAvgPool2d, `[8, 16, 31, 29]` to `11 × 13`. Train, 240 steps | 65.60 ms | <span class="perf-result perf-slight-gain"><strong>65.34 ms</strong> <small>↓ 0.4%</small></span> |
| Peak RSS | AdaptiveAvgPool2d, `[8, 16, 31, 29]` to `11 × 13`. Train, 240 steps | 5.19 MiB | <span class="perf-result perf-slight-gain"><strong>5.17 MiB</strong> <small>↓ 0.4%</small></span> |
| Elapsed time | AdaptiveAvgPool2d, same input. Inference, 240 steps | **28.18 ms** | <span class="perf-result perf-slight-loss">28.37 ms <small>↑ 0.7%</small></span> |
| Peak RSS | AdaptiveAvgPool2d, same input. Inference, 240 steps | 3.22 MiB | 3.22 MiB |
| Elapsed time | LayerNorm, `[8, 64, 128]` over 128 features. Train, 240 steps | 92.10 ms | <span class="perf-result perf-gain"><strong>86.73 ms</strong> <small>↓ 5.8%</small></span> |
| Peak RSS | LayerNorm, `[8, 64, 128]` over 128 features. Train, 240 steps | 4.86 MiB | <span class="perf-result perf-slight-gain"><strong>4.84 MiB</strong> <small>↓ 0.4%</small></span> |
| Elapsed time | LayerNorm, same input. Inference, 240 steps | 46.05 ms | <span class="perf-result perf-gain"><strong>41.43 ms</strong> <small>↓ 10.0%</small></span> |
| Peak RSS | LayerNorm, same input. Inference, 240 steps | 3.19 MiB | 3.19 MiB |
| Elapsed time | GroupNorm, `[4, 32, 24, 24]` with eight groups. Train, 240 steps | 150.38 ms | <span class="perf-result perf-gain"><strong>132.02 ms</strong> <small>↓ 12.2%</small></span> |
| Peak RSS | GroupNorm, `[4, 32, 24, 24]` with eight groups. Train, 240 steps | 5.11 MiB | 5.11 MiB |
| Elapsed time | GroupNorm, same input. Inference, 240 steps | 58.74 ms | <span class="perf-result perf-gain"><strong>39.86 ms</strong> <small>↓ 32.1%</small></span> |
| Peak RSS | GroupNorm, same input. Inference, 240 steps | 3.31 MiB | 3.31 MiB |
| Elapsed time | Embedding, `[32, 128]` IDs and a `[512, 16]` table. Train, 500 steps | 21.27 ms | <span class="perf-result perf-slight-gain"><strong>21.07 ms</strong> <small>↓ 0.9%</small></span> |
| Peak RSS | Embedding, `[32, 128]` IDs and a `[512, 16]` table. Train, 500 steps | 3.47 MiB | 3.47 MiB |
| Elapsed time | Embedding, same input. Inference, 500 steps | 7.92 ms | <span class="perf-result perf-slight-gain"><strong>7.86 ms</strong> <small>↓ 0.8%</small></span> |
| Peak RSS | Embedding, same input. Inference, 500 steps | 2.80 MiB | 2.80 MiB |

<details>
<summary>Benchmark setup and context</summary>
<p>The initial normalization kernel looked up affine parameter indices for each value. The final GroupNorm forward kernel loads scale and bias once per contiguous spatial channel. LayerNorm keeps the per-feature path. Both save one mean and inverse standard deviation per normalized block for backward. Adaptive pooling computes bin bounds directly and saves only input and output geometry. Embedding saves one integer per token for backward and skips that allocation during inference. Flatten and Unflatten use the existing differentiable reshape, with no extra tensor payload pass.</p>
<p>The initial and final builds use Apple Clang 21 on macOS arm64, C++20, <code>-O3 -DNDEBUG</code>, and single-threaded OpenBLAS 0.3.29. The table reports medians of seven alternating runs after ten warmup iterations. Training includes clearing gradients and running backward.</p>
</details>

Forward checksums matched across all runs. Timing ranges overlapped for adaptive pooling and embedding. A trial that precomputed adaptive column bounds also had overlapping timings, so the direct version was kept. Separate specialized normalization loops slowed LayerNorm training in trial runs. The final optimization only groups parameter loads in forward, leaving the shared backward loop in place. The observed LayerNorm timings are local measurements of that shared build.

Use `adaptive-avgpool2d`, `layernorm`, `groupnorm`, or `embedding` with `train` or `eval` in the layer-profile command above. To recreate the initial build, copy the RASH include tree to another include root. Use the per-value normalization loop for all spatial spans. In Embedding, allocate and fill one saved row per token in both modes. Compile the same benchmark with the copied include root, then alternate both executables under the same conditions.

**Testing commands** · [Build the benchmark](#build-the-layer-benchmark)

```sh
OPENBLAS_NUM_THREADS=1 build/profile/layers adaptive-avgpool2d train
OPENBLAS_NUM_THREADS=1 build/profile/layers layernorm train
OPENBLAS_NUM_THREADS=1 build/profile/layers groupnorm eval
OPENBLAS_NUM_THREADS=1 build/profile/layers embedding eval
```

### One-dimensional convolution and recurrent layers

Conv1d and Conv2d share the direct kernel. The recurrent change batches input projections across up to 16 timesteps and reuses the workspace.

| Metric | Details | Before | After |
| --- | --- | ---: | ---: |
| Elapsed time | Conv1d · training | **159.26 ms** | <span class="perf-result perf-slight-loss">160.34 ms <small>↑ 0.7%</small></span> |
| Peak RSS | Conv1d · training | 2.58 MiB | 2.58 MiB |
| Elapsed time | Conv1d · inference | 46.42 ms | <span class="perf-result perf-slight-gain"><strong>45.87 ms</strong> <small>↓ 1.2%</small></span> |
| Peak RSS | Conv1d · inference | 2.30 MiB | <span class="perf-result perf-slight-gain"><strong>2.28 MiB</strong> <small>↓ 0.9%</small></span> |
| Elapsed time | Conv2d · training | **202.55 ms** | <span class="perf-result perf-slight-loss">203.13 ms <small>↑ 0.3%</small></span> |
| Peak RSS | Conv2d · training | **2.48 MiB** | <span class="perf-result perf-slight-loss">2.52 MiB <small>↑ 1.6%</small></span> |
| Elapsed time | Conv2d · inference | **55.12 ms** | <span class="perf-result perf-slight-loss">55.19 ms <small>↑ 0.1%</small></span> |
| Peak RSS | Conv2d · inference | 2.28 MiB | 2.28 MiB |
| Elapsed time | Rnn · training | 34.03 ms | <span class="perf-result perf-gain"><strong>31.07 ms</strong> <small>↓ 8.7%</small></span> |
| Peak RSS | Rnn · training | **2.64 MiB** | <span class="perf-result perf-slight-loss">2.72 MiB <small>↑ 3.0%</small></span> |
| Elapsed time | Rnn · inference | 15.19 ms | <span class="perf-result perf-gain"><strong>11.91 ms</strong> <small>↓ 21.6%</small></span> |
| Peak RSS | Rnn · inference | **2.36 MiB** | <span class="perf-result perf-slight-loss">2.44 MiB <small>↑ 3.4%</small></span> |
| Elapsed time | Lstm · training | 131.64 ms | <span class="perf-result perf-slight-gain"><strong>129.22 ms</strong> <small>↓ 1.8%</small></span> |
| Peak RSS | Lstm · training | **3.11 MiB** | <span class="perf-result perf-slight-loss">3.22 MiB <small>↑ 3.5%</small></span> |
| Elapsed time | Lstm · inference | 59.96 ms | <span class="perf-result perf-gain"><strong>52.06 ms</strong> <small>↓ 13.2%</small></span> |
| Peak RSS | Lstm · inference | **2.44 MiB** | <span class="perf-result perf-slight-loss">2.55 MiB <small>↑ 4.5%</small></span> |
| Elapsed time | Gru · training | 91.24 ms | <span class="perf-result perf-slight-gain"><strong>87.76 ms</strong> <small>↓ 3.8%</small></span> |
| Peak RSS | Gru · training | **3.05 MiB** | <span class="perf-result perf-slight-loss">3.11 MiB <small>↑ 2.0%</small></span> |
| Elapsed time | Gru · inference | 41.93 ms | <span class="perf-result perf-gain"><strong>35.51 ms</strong> <small>↓ 15.3%</small></span> |
| Peak RSS | Gru · inference | **2.42 MiB** | <span class="perf-result perf-loss">2.55 MiB <small>↑ 5.4%</small></span> |

<details>
<summary>Benchmark setup and context</summary>
<p>Conv1d shares the direct convolution kernel with Conv2d. Both traverse contiguous filter segments and use the same backward accumulation. Conv1d stores three-dimensional weights and consumes rank-three signals directly. The Conv2d comparison uses the checkout before extracting the common kernel. The Conv1d comparison uses its initial implementation.</p>
<p>For the recurrent comparison, the initial implementation ran one matrix-vector multiplication per input timestep. The final implementation uses one input matrix multiplication for up to 16 consecutive timesteps and reuses that workspace for the next block. The hidden projection stays sequential. Rnn and Lstm reuse their input-projection gradient for the hidden projection because both receive the same gate gradient. Gru keeps separate gradients because its reset gate acts on the hidden projection. Workspace depends on the hidden size and gate count. The gates and Lstm cells saved for backward still grow with batch size and sequence length. Inference keeps no backward tape.</p>
<p>Times and process peak RSS are medians of seven alternating runs on macOS arm64 with Apple Clang 21, C++20, <code>-O3 -DNDEBUG</code>, and OpenBLAS 0.3.29 with one thread. Each run warms up for ten iterations. The recurrent workload is <code>[8, 32, 24]</code> with 32 hidden features for 120 iterations. Conv1d uses <code>[8, 8, 128]</code> and 16 filters of width 5 for 240 iterations. Conv2d uses the existing 375-iteration workload above.</p>
</details>

Forward checksums matched. Timings overlapped for both convolutions and Lstm training. The recurrent inference ranges were separate. The peak RSS increase includes the whole process, with at most 16 KiB of input-projection scratch for these recurrent shapes.

A separate Lstm probe used the same shape and cleared input and parameter gradients before each forward and backward. It released the output each iteration. macOS current resident memory was 3.61 MiB at iteration 100, 3.64 MiB at 1,000, and 3.64 MiB at 4,000.

Use `conv1d`, `conv2d`, `rnn`, `lstm`, or `gru` with `train` or `eval` in the layer-profile command above. To recreate the recurrent baseline, replace the input tile in a copy of the recurrent header with a single projection vector and call `project` on each input timestep. Give each projection its own gradient vector and copy the shared gate gradient in Rnn and Lstm. Use the same benchmark source and compiler flags with the copied include root.

**Testing commands** · [Build the benchmark](#build-the-layer-benchmark)

```sh
OPENBLAS_NUM_THREADS=1 build/profile/layers conv1d train
OPENBLAS_NUM_THREADS=1 build/profile/layers conv2d eval
OPENBLAS_NUM_THREADS=1 build/profile/layers rnn train
OPENBLAS_NUM_THREADS=1 build/profile/layers lstm eval
OPENBLAS_NUM_THREADS=1 build/profile/layers gru train
```

### Spatial resize and reshape layers

Nearest resize reads one value per output and bypasses interpolation work. A same-size resize uses differentiable reshape, as do the fixed and inferred Reshape layers.

| Metric | Details | Before | After |
| --- | --- | ---: | ---: |
| Elapsed time | Resize2d nearest · training | 29.67 ms | <span class="perf-result perf-slight-gain"><strong>21.99 ms</strong> <small>↓ 25.9%</small></span> |
| Peak RSS | Resize2d nearest · training | 3.69 MiB | <span class="perf-result perf-slight-gain"><strong>3.67 MiB</strong> <small>↓ 0.5%</small></span> |
| Elapsed time | Resize2d nearest · inference | 11.80 ms | <span class="perf-result perf-gain"><strong>6.13 ms</strong> <small>↓ 48.1%</small></span> |
| Peak RSS | Resize2d nearest · inference | **2.83 MiB** | <span class="perf-result perf-slight-loss">2.84 MiB <small>↑ 0.4%</small></span> |
| Elapsed time | Resize2d bilinear · training | **53.91 ms** | <span class="perf-result perf-slight-loss">54.03 ms <small>↑ 0.2%</small></span> |
| Peak RSS | Resize2d bilinear · training | 3.67 MiB | 3.67 MiB |
| Elapsed time | Resize2d bilinear · inference | **19.43 ms** | <span class="perf-result perf-slight-loss">19.46 ms <small>↑ 0.2%</small></span> |
| Peak RSS | Resize2d bilinear · inference | **2.83 MiB** | <span class="perf-result perf-slight-loss">2.84 MiB <small>↑ 0.4%</small></span> |
| Elapsed time | Resize2d same size · training | 13.63 ms | <span class="perf-result perf-gain"><strong>4.07 ms</strong> <small>↓ 70.1%</small></span> |
| Peak RSS | Resize2d same size · training | 3.22 MiB | <span class="perf-result perf-gain"><strong>2.97 MiB</strong> <small>↓ 7.8%</small></span> |
| Elapsed time | Resize2d same size · inference | 5.54 ms | <span class="perf-result perf-gain"><strong>0.97 ms</strong> <small>↓ 82.5%</small></span> |
| Peak RSS | Resize2d same size · inference | 2.59 MiB | <span class="perf-result perf-slight-gain"><strong>2.58 MiB</strong> <small>↓ 0.4%</small></span> |
| Elapsed time | Reshape · training | **4.04 ms** | <span class="perf-result perf-slight-loss">4.06 ms <small>↑ 0.5%</small></span> |
| Peak RSS | Reshape · training | **2.95 MiB** | <span class="perf-result perf-slight-loss">2.98 MiB <small>↑ 1.0%</small></span> |
| Elapsed time | Reshape · inference | 1.07 ms | <span class="perf-result perf-slight-gain"><strong>1.06 ms</strong> <small>↓ 0.9%</small></span> |
| Peak RSS | Reshape · inference | **2.56 MiB** | <span class="perf-result perf-slight-loss">2.59 MiB <small>↑ 1.2%</small></span> |

<details>
<summary>Benchmark setup and context</summary>
<p><code>Resize2d</code> computes one coordinate table per spatial axis and reuses it across the batch and channels. Backward rebuilds those tables from the saved geometry and scatters gradients using the same sampling weights. A nearest-neighbor kernel reads one input pixel per output and skips interpolation checks. When height and width already match, resize uses the existing differentiable reshape path and avoids coordinate generation. <code>Reshape</code> also uses that path for both fixed and inferred shapes.</p>
<p>These measurements use Apple Clang 21 on macOS arm64, C++20, <code>-O3 -DNDEBUG</code>, and single-threaded OpenBLAS 0.3.29. Times and process peak RSS are medians of seven alternating runs. Every workload uses an input of <code>[4, 8, 24, 32]</code>, warms up for ten steps, and runs 300 iterations. The nearest and bilinear workloads resize to <code>37 × 45</code>. Training includes gradient clearing and backward.</p>
</details>

Forward checksums matched. Bilinear and reshape timings overlapped, as did the nearest training ranges. The nearest inference and same-size resize ranges were separate.

Use `resize-nearest`, `resize-bilinear`, `resize-identity`, or `reshape` with `train` or `eval` in the layer-profile command above. To recreate the initial resize build, use the bilinear sample and scatter logic for both modes and remove the same-size shortcut. Nearest coordinates give zero interpolation fractions, so this produces the same outputs and gradients. Compile the same benchmark source against the initial and final headers.

**Testing commands** · [Build the benchmark](#build-the-layer-benchmark)

```sh
OPENBLAS_NUM_THREADS=1 build/profile/layers resize-nearest train
OPENBLAS_NUM_THREADS=1 build/profile/layers resize-bilinear eval
OPENBLAS_NUM_THREADS=1 build/profile/layers resize-identity eval
OPENBLAS_NUM_THREADS=1 build/profile/layers reshape train
```

## Training and inference optimization pass

The baseline was `d221bde`. Each row compares the preceding implementation with a build that adds only the named optimization. Folding uses the same build for both inference runs, with the folded weights prepared before timing. Each comparison used seven alternating runs and ten warmup steps. Numbers are medians of elapsed time and process peak RSS. Training times include gradient reset, forward, and backward. Inputs were identical across each pair, and forward checksums matched within a relative or absolute tolerance of 1e-9.

Builds used Apple Clang 21 on macOS arm64, C++20, `-O3 -DNDEBUG`, and OpenBLAS 0.3.29 with one BLAS thread. Read each pair as before / after.

### Fused Linear

One GEMM covers the leading dimensions. Bias is added in the same output buffer, and one backward callback produces the input, weight, and bias gradients.

| Metric | Details | Before | After |
| --- | --- | ---: | ---: |
| Elapsed time | `linear-small` · training | 69.45 ms | <span class="perf-result perf-gain"><strong>59.52 ms</strong> <small>↓ 14.3%</small></span> |
| Peak RSS | `linear-small` · training | 2.42 MiB | 2.42 MiB |
| Elapsed time | `linear-small` · inference | 17.37 ms | <span class="perf-result perf-gain"><strong>12.06 ms</strong> <small>↓ 30.6%</small></span> |
| Peak RSS | `linear-small` · inference | 2.27 MiB | <span class="perf-result perf-slight-gain"><strong>2.22 MiB</strong> <small>↓ 2.2%</small></span> |
| Elapsed time | `linear-batch` · training | 246.51 ms | <span class="perf-result perf-gain"><strong>161.45 ms</strong> <small>↓ 34.5%</small></span> |
| Peak RSS | `linear-batch` · training | 3.69 MiB | <span class="perf-result perf-gain"><strong>2.95 MiB</strong> <small>↓ 20.1%</small></span> |
| Elapsed time | `linear-batch` · inference | 75.77 ms | <span class="perf-result perf-gain"><strong>55.73 ms</strong> <small>↓ 26.4%</small></span> |
| Peak RSS | `linear-batch` · inference | 2.67 MiB | <span class="perf-result perf-slight-gain"><strong>2.58 MiB</strong> <small>↓ 3.4%</small></span> |

**Testing commands** · [Build the benchmark](#build-the-layer-benchmark)

```sh
OPENBLAS_NUM_THREADS=1 build/profile/layers linear-small train
OPENBLAS_NUM_THREADS=1 build/profile/layers linear-batch train
OPENBLAS_NUM_THREADS=1 build/profile/layers linear-batch eval
```

### Tiled convolution

The tiled path packs up to 64 output positions and applies all filters to that tile with BLAS. Each of its two scratch matrices is bounded at 512 KiB. Narrow convolutions use the direct kernel.

![Direct convolution rereads each overlapping window for each filter. Tiled convolution packs up to 64 windows and applies every output filter with one matrix multiplication.](diagrams/performance-convolution-tiles.svg)

| Metric | Details | Before | After |
| --- | --- | ---: | ---: |
| Elapsed time | `conv1d` · training | 159.92 ms | <span class="perf-result perf-gain"><strong>33.37 ms</strong> <small>↓ 79.1%</small></span> |
| Peak RSS | `conv1d` · training | **2.61 MiB** | <span class="perf-result perf-loss">2.83 MiB <small>↑ 8.4%</small></span> |
| Elapsed time | `conv1d` · inference | 46.76 ms | <span class="perf-result perf-gain"><strong>9.91 ms</strong> <small>↓ 78.8%</small></span> |
| Peak RSS | `conv1d` · inference | **2.33 MiB** | <span class="perf-result perf-loss">2.48 MiB <small>↑ 6.4%</small></span> |
| Elapsed time | `conv2d` · training | 198.52 ms | <span class="perf-result perf-gain"><strong>72.42 ms</strong> <small>↓ 63.5%</small></span> |
| Peak RSS | `conv2d` · training | **2.53 MiB** | <span class="perf-result perf-loss">2.70 MiB <small>↑ 6.7%</small></span> |
| Elapsed time | `conv2d` · inference | 57.99 ms | <span class="perf-result perf-gain"><strong>23.87 ms</strong> <small>↓ 58.8%</small></span> |
| Peak RSS | `conv2d` · inference | **2.28 MiB** | <span class="perf-result perf-loss">2.42 MiB <small>↑ 6.1%</small></span> |
| Elapsed time | `conv-tile` · training | 1000.85 ms | <span class="perf-result perf-gain"><strong>124.68 ms</strong> <small>↓ 87.5%</small></span> |
| Peak RSS | `conv-tile` · training | **3.33 MiB** | <span class="perf-result perf-loss">3.64 MiB <small>↑ 9.3%</small></span> |
| Elapsed time | `conv-tile` · inference | 355.53 ms | <span class="perf-result perf-gain"><strong>42.06 ms</strong> <small>↓ 88.2%</small></span> |
| Peak RSS | `conv-tile` · inference | **2.62 MiB** | <span class="perf-result perf-loss">2.88 MiB <small>↑ 9.9%</small></span> |

Backward adds overlapping input contributions. The direct path preserves the padding behavior for non-finite filters.

**Testing commands** · [Build the benchmark](#build-the-layer-benchmark)

```sh
OPENBLAS_NUM_THREADS=1 build/profile/layers conv1d train
OPENBLAS_NUM_THREADS=1 build/profile/layers conv2d train
OPENBLAS_NUM_THREADS=1 build/profile/layers conv-tile train
OPENBLAS_NUM_THREADS=1 build/profile/layers conv-tile eval
```

### Attention buffers

BLAS reads the key with a transpose flag and applies the score scale. Causal softmax skips masked keys and overwrites the score buffer with probabilities. Backward reuses one score plane across heads and samples.

![Before attention used separate score-sized results for scoring, scaling, masking, and softmax. After, the score buffer is overwritten with probabilities, and a BLAS transpose flag removes the key copy.](diagrams/performance-attention-buffers.svg)

| Metric | Details | Before | After |
| --- | --- | ---: | ---: |
| Elapsed time | `attention-one` · training | 68.24 ms | <span class="perf-result perf-gain"><strong>58.10 ms</strong> <small>↓ 14.9%</small></span> |
| Peak RSS | `attention-one` · training | 2.88 MiB | <span class="perf-result perf-gain"><strong>2.73 MiB</strong> <small>↓ 5.2%</small></span> |
| Elapsed time | `attention-one` · inference | 23.23 ms | <span class="perf-result perf-gain"><strong>16.93 ms</strong> <small>↓ 27.1%</small></span> |
| Peak RSS | `attention-one` · inference | 2.56 MiB | <span class="perf-result perf-slight-gain"><strong>2.47 MiB</strong> <small>↓ 3.5%</small></span> |
| Elapsed time | `attention` · training | 100.43 ms | <span class="perf-result perf-gain"><strong>81.08 ms</strong> <small>↓ 19.3%</small></span> |
| Peak RSS | `attention` · training | 3.41 MiB | <span class="perf-result perf-gain"><strong>3.05 MiB</strong> <small>↓ 10.6%</small></span> |
| Elapsed time | `attention` · inference | 44.42 ms | <span class="perf-result perf-gain"><strong>30.29 ms</strong> <small>↓ 31.8%</small></span> |
| Peak RSS | `attention` · inference | 2.73 MiB | <span class="perf-result perf-slight-gain"><strong>2.61 MiB</strong> <small>↓ 4.4%</small></span> |
| Elapsed time | `attention-causal-long` · training | 197.12 ms | <span class="perf-result perf-gain"><strong>159.07 ms</strong> <small>↓ 19.3%</small></span> |
| Peak RSS | `attention-causal-long` · training | 9.69 MiB | <span class="perf-result perf-gain"><strong>6.78 MiB</strong> <small>↓ 30.0%</small></span> |
| Elapsed time | `attention-causal-long` · inference | 111.18 ms | <span class="perf-result perf-gain"><strong>88.34 ms</strong> <small>↓ 20.5%</small></span> |
| Peak RSS | `attention-causal-long` · inference | 4.27 MiB | <span class="perf-result perf-gain"><strong>3.56 MiB</strong> <small>↓ 16.6%</small></span> |

The forward probability buffer still scales with the product of query and key lengths.

**Testing commands** · [Build the benchmark](#build-the-layer-benchmark)

```sh
OPENBLAS_NUM_THREADS=1 build/profile/layers attention-one train
OPENBLAS_NUM_THREADS=1 build/profile/layers attention train
OPENBLAS_NUM_THREADS=1 build/profile/layers attention-causal-long train
OPENBLAS_NUM_THREADS=1 build/profile/layers attention-causal-long eval
```

### Recurrent batching

Hidden-state projection batches up to eight samples at a timestep. Rnn and Gru group weight-gradient reductions in blocks of 16 timesteps. Lstm keeps direct weight updates after the tiled variant regressed in the training probe.

| Metric | Details | Before | After |
| --- | --- | ---: | ---: |
| Elapsed time | `rnn` · training | 30.17 ms | <span class="perf-result perf-gain"><strong>20.35 ms</strong> <small>↓ 32.5%</small></span> |
| Peak RSS | `rnn` · training | **2.77 MiB** | <span class="perf-result perf-slight-loss">2.83 MiB <small>↑ 2.2%</small></span> |
| Elapsed time | `rnn` · inference | 11.46 ms | <span class="perf-result perf-gain"><strong>7.58 ms</strong> <small>↓ 33.9%</small></span> |
| Peak RSS | `rnn` · inference | **2.45 MiB** | <span class="perf-result perf-slight-loss">2.50 MiB <small>↑ 2.0%</small></span> |
| Elapsed time | `lstm` · training | **116.99 ms** | <span class="perf-result perf-slight-loss">118.21 ms <small>↑ 1.0%</small></span> |
| Peak RSS | `lstm` · training | **3.25 MiB** | <span class="perf-result perf-slight-loss">3.38 MiB <small>↑ 4.0%</small></span> |
| Elapsed time | `lstm` · inference | 51.05 ms | <span class="perf-result perf-gain"><strong>40.61 ms</strong> <small>↓ 20.5%</small></span> |
| Peak RSS | `lstm` · inference | **2.55 MiB** | <span class="perf-result perf-loss">2.69 MiB <small>↑ 5.5%</small></span> |
| Elapsed time | `gru` · training | 86.45 ms | <span class="perf-result perf-gain"><strong>62.38 ms</strong> <small>↓ 27.8%</small></span> |
| Peak RSS | `gru` · training | **3.12 MiB** | <span class="perf-result perf-slight-loss">3.22 MiB <small>↑ 3.2%</small></span> |
| Elapsed time | `gru` · inference | 34.65 ms | <span class="perf-result perf-gain"><strong>27.16 ms</strong> <small>↓ 21.6%</small></span> |
| Peak RSS | `gru` · inference | **2.55 MiB** | <span class="perf-result perf-slight-loss">2.62 MiB <small>↑ 2.7%</small></span> |
| Elapsed time | `lstm-single` · training | **65.01 ms** | <span class="perf-result perf-slight-loss">68.42 ms <small>↑ 5.2%</small></span> |
| Peak RSS | `lstm-single` · training | **2.75 MiB** | <span class="perf-result perf-slight-loss">2.77 MiB <small>↑ 0.7%</small></span> |
| Elapsed time | `lstm-single` · inference | **26.62 ms** | <span class="perf-result perf-slight-loss">26.86 ms <small>↑ 0.9%</small></span> |
| Peak RSS | `lstm-single` · inference | **2.44 MiB** | <span class="perf-result perf-slight-loss">2.45 MiB <small>↑ 0.4%</small></span> |

Lstm training ranges overlapped for both batch sizes. The batch-one candidate had a higher median.

**Testing commands** · [Build the benchmark](#build-the-layer-benchmark)

```sh
OPENBLAS_NUM_THREADS=1 build/profile/layers rnn train
OPENBLAS_NUM_THREADS=1 build/profile/layers lstm train
OPENBLAS_NUM_THREADS=1 build/profile/layers gru train
OPENBLAS_NUM_THREADS=1 build/profile/layers lstm-single train
```

### Lazy gradient reset

Reset marks existing gradient storage logically zero. The first matching contribution overwrites the buffer. Later contributions add to it, and reads immediately after reset still return zeros.

| Metric | Details | Before | After |
| --- | --- | ---: | ---: |
| Elapsed time | `gradient-reset` · training | 325.21 ms | <span class="perf-result perf-gain"><strong>303.59 ms</strong> <small>↓ 6.6%</small></span> |
| Peak RSS | `gradient-reset` · training | 7.33 MiB | <span class="perf-result perf-slight-gain"><strong>7.31 MiB</strong> <small>↓ 0.3%</small></span> |
| Elapsed time | `gradient-reset` · inference | 81.26 ms | <span class="perf-result perf-slight-gain"><strong>81.11 ms</strong> <small>↓ 0.2%</small></span> |
| Peak RSS | `gradient-reset` · inference | 4.17 MiB | 4.17 MiB |
| Elapsed time | `linear-small` · training | 59.52 ms | <span class="perf-result perf-gain"><strong>55.57 ms</strong> <small>↓ 6.6%</small></span> |
| Peak RSS | `linear-small` · training | 2.41 MiB | 2.41 MiB |
| Elapsed time | `linear-small` · inference | 11.92 ms | <span class="perf-result perf-slight-gain"><strong>11.61 ms</strong> <small>↓ 2.6%</small></span> |
| Peak RSS | `linear-small` · inference | 2.23 MiB | 2.23 MiB |
| Elapsed time | `linear-batch` · training | 159.77 ms | <span class="perf-result perf-slight-gain"><strong>157.16 ms</strong> <small>↓ 1.6%</small></span> |
| Peak RSS | `linear-batch` · training | 2.95 MiB | <span class="perf-result perf-slight-gain"><strong>2.94 MiB</strong> <small>↓ 0.3%</small></span> |
| Elapsed time | `linear-batch` · inference | 55.52 ms | <span class="perf-result perf-slight-gain"><strong>55.18 ms</strong> <small>↓ 0.6%</small></span> |
| Peak RSS | `linear-batch` · inference | 2.59 MiB | 2.59 MiB |

**Testing commands** · [Build the benchmark](#build-the-layer-benchmark)

```sh
OPENBLAS_NUM_THREADS=1 build/profile/layers gradient-reset train
OPENBLAS_NUM_THREADS=1 build/profile/layers linear-small train
OPENBLAS_NUM_THREADS=1 build/profile/layers linear-batch train
```

### Folded BatchNorm

Folding combines the stored running statistics and learned affine values with the preceding Conv or Linear. The benchmark times the prepared inference snapshot and the separate-layer forward pass.

| Metric | Details | Before | After |
| --- | --- | ---: | ---: |
| Elapsed time | `batchnorm-after-linear` · inference | 61.39 ms | <span class="perf-result perf-gain"><strong>55.98 ms</strong> <small>↓ 8.8%</small></span> |
| Peak RSS | `batchnorm-after-linear` · inference | **2.69 MiB** | <span class="perf-result perf-slight-loss">2.72 MiB <small>↑ 1.1%</small></span> |
| Elapsed time | `batchnorm-after-conv` · inference | 90.14 ms | <span class="perf-result perf-slight-gain"><strong>87.56 ms</strong> <small>↓ 2.9%</small></span> |
| Peak RSS | `batchnorm-after-conv` · inference | 3.08 MiB | <span class="perf-result perf-gain"><strong>2.84 MiB</strong> <small>↓ 7.8%</small></span> |

**Testing commands** · [Build the benchmark](#build-the-layer-benchmark)

```sh
OPENBLAS_NUM_THREADS=1 build/profile/layers batchnorm-after-linear eval
OPENBLAS_NUM_THREADS=1 build/profile/layers fold-linear eval
OPENBLAS_NUM_THREADS=1 build/profile/layers batchnorm-after-conv eval
OPENBLAS_NUM_THREADS=1 build/profile/layers fold-conv eval
```

### Build the layer benchmark

Build the benchmark once from the repository root. Use the same source, compiler flags, and workload for the adjacent include snapshots. Folding uses the final build for both measurements. Earlier snapshots build the other modes after the folding header and folding-only entries are removed.

**Testing commands**

```sh
mkdir -p build/profile
layer_cxx=${CXX:-c++}
"$layer_cxx" -std=c++20 -O3 -DNDEBUG -I. benchmarks/layerProfile.cpp \
  $(pkg-config --cflags-only-I --libs openblas) -o build/profile/layers
```

## Shared image and training operations

The image classifier replaces local resize, reshape, loss, flip, and Softmax code with shared RASH operations. Saved model and prediction files matched byte for byte.

| Metric | Details | Before | After |
| --- | --- | ---: | ---: |
| Cached training and validation epoch | Local helpers → shared RASH helpers | **0.2646 s** | <span class="perf-result perf-slight-loss">0.2650 s <small>↑ 0.2%</small></span> |
| Replay 150 predictions including PNG decoding | Local helpers → shared RASH helpers | **0.6198 s** | <span class="perf-result perf-slight-loss">0.6317 s <small>↑ 1.9%</small></span> |
| Replay peak RSS | Local helpers → shared RASH helpers | **7.156 MiB** | <span class="perf-result perf-slight-loss">7.188 MiB <small>↑ 0.4%</small></span> |
| Source lines | Local helpers → shared RASH helpers | 414 | <span class="perf-result perf-gain"><strong>341</strong> <small>↓ 17.6%</small></span> |

<details>
<summary>Benchmark setup and context</summary>
<p>An image-classifier benchmark switched to RASH&#x27;s area averaging, differentiable reshape, cross-entropy, flip, and Softmax helpers. Both builds used 32 × 32 RGB inputs and ran 27 training epochs including validation. Their checkpoints, summaries, and prediction files matched byte for byte.</p>
</details>

The builds used Apple Clang 21, C++20, `-O3 -DNDEBUG`, and single-thread OpenBLAS 0.3.29 on macOS arm64. The training values are medians of epochs 2 through 27 of one matched retraining run per build. Replay values are medians of seven alternating runs per build. Replay timing ranges were 0.6175–0.7372 s and 0.6264–0.6408 s. The ranges overlap. The experiment shrank from 414 to 341 lines. The integer-block area path uses the same block averages as the previous experiment.

## Streaming classification metrics

The image classifier replaced its local metric counters with a shared classification accumulator.

| Metric | Details | Before | After |
| --- | --- | ---: | ---: |
| Elapsed time | Warm-cache training and validation epoch | 0.2669 s | <span class="perf-result perf-slight-gain"><strong>0.2668 s</strong> <small>↓ &lt;0.1%</small></span> |
| Elapsed time | Replay 150 predictions including PNG decoding | 0.6369 s | <span class="perf-result perf-slight-gain"><strong>0.6321 s</strong> <small>↓ 0.8%</small></span> |
| Observed timing range | Replay 150 predictions | 0.6344–0.6497 s | 0.6301–0.6442 s |
| Peak RSS | Prediction replay | **7.172 MiB** | <span class="perf-result perf-slight-loss">7.203 MiB <small>↑ 0.4%</small></span> |

Both builds used seed 2027, the same 700/150/150 split, and 27 epochs, and selected epoch 19. Checkpoints, summaries, and prediction CSVs matched byte for byte. Epoch medians cover epochs 2–27 of one training run per build. Replay medians cover seven alternating runs. Apple Clang 21 on macOS arm64, C++20, `-O3 -DNDEBUG`, and single-thread OpenBLAS.

## Model checkpoint I/O

RASH binary checkpoints replaced local text serialization. Both formats restored identical parameters and produced the same predictions.

| Metric | Details | Before | After |
| --- | --- | ---: | ---: |
| Save | Text checkpoint → RASH binary | 8.301 ms | <span class="perf-result perf-gain"><strong>0.477 ms</strong> <small>↓ 94.3%</small></span> |
| Load | Text checkpoint → RASH binary | 6.130 ms | <span class="perf-result perf-gain"><strong>0.054 ms</strong> <small>↓ 99.1%</small></span> |
| Median process peak RSS | Text checkpoint → RASH binary | **2.938 MiB** | <span class="perf-result perf-slight-loss">3.047 MiB <small>↑ 3.7%</small></span> |

Measured on macOS arm64 with Apple Clang 21, C++20, `-O3 -DNDEBUG`, and single-thread OpenBLAS. Seven alternating processes per build each warmed the file once, then timed 20 saves and 20 loads. The table uses the median of the per-process means. The binary save includes creating a temporary sibling file and renaming it over the destination. The loads include parsing and applying the checkpoint to an existing classifier. PNG decoding and inference are outside these timings.

## Standalone metric functions

Free functions update classification counts directly in the confusion matrix. The accuracy query derives its correct count from that matrix, and mean loss can accumulate separately.

| Metric | Details | Before | After |
| --- | --- | ---: | ---: |
| Median cached training and validation epoch | Local metric class → standalone metric functions | 0.2669 s | <span class="perf-result perf-slight-gain"><strong>0.2649 s</strong> <small>↓ 0.7%</small></span> |
| Median replay of 150 predictions, including PNG decoding | Local metric class → standalone metric functions | **0.6040 s** | <span class="perf-result perf-slight-loss">0.6084 s <small>↑ 0.7%</small></span> |
| Median replay peak RSS | Local metric class → standalone metric functions | **7.17 MiB** | <span class="perf-result perf-slight-loss">7.23 MiB <small>↑ 0.8%</small></span> |
| Elapsed time | 1.5 million batches · update counts and mean loss | 48.14 ms | <span class="perf-result perf-gain"><strong>44.83 ms</strong> <small>↓ 6.9%</small></span> |
| Peak RSS | Single matched image-classifier training run | **11.55 MiB** | <span class="perf-result perf-slight-loss">13.47 MiB <small>↑ 16.6%</small></span> |

<details>
<summary>Benchmark setup and context</summary>
<p>The pre-refactor <code>ClassificationMetrics</code> class updated a separate correct-count field for each sample. The free functions derive the correct count from the confusion matrix when requested. Score batches update the cells directly, without allocating a vector of predicted classes. Mean loss can accumulate independently.</p>
<p>With 1.5 million batches of 16 samples and two scores per sample, the median time to update classification counts and mean loss was 48.14 ms before and **44.83 ms** after. Five alternating runs per build used Apple Clang 21, C++20, and <code>-O3 -DNDEBUG</code>. The fixed labels alternate between classes, each score row uses the row index modulo 3 and 4, and the first score varies by batch index modulo 3. Each batch reports a mean loss of 0.25. Both builds reported accuracy 0.6875 and mean loss 0.25.</p>
<p>An image-classifier benchmark used the same dataset and seed with a single OpenBLAS 0.3.29 thread on macOS arm64. Both builds selected epoch 19 and reproduced the saved model, summary, and 150 test predictions byte for byte.</p>
</details>

Warm epoch medians cover epochs 2 through 27. The seven alternating replay runs per build ranged from 0.6026–0.6441 s before and 0.6026–0.8143 s after. Peak RSS for the single matched training run was **11.55 MiB** before and 13.47 MiB after. Training RSS needs repeated measurements to establish the size of any change.

Build each version of the experiment with the same C++20 compiler, `-O3 -DNDEBUG`, and the PNG adapter enabled. Reproduce the comparison from the repository root using each executable in turn and a fresh run directory for each training invocation.

**Testing commands**

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$binary" train "$dataset" "$fresh_run" 40
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$binary" predict "$dataset" \
  "$dataset/splits/test.csv" "$saved/model.rash" "$replay_csv"
cmp "$replay_csv" "$saved/test_predictions.csv"
```

## Training loss functions

Fused MSE computes the mean and prediction derivative in one traversal. Multiclass cross-entropy moved under the criterion API with the same arithmetic.

| Metric | Details | Before | After |
| --- | --- | ---: | ---: |
| Elapsed time | Mean squared error | 44.14 ms | <span class="perf-result perf-slight-gain"><strong>33.75 ms</strong> <small>↓ 23.5%</small></span> |
| Peak RSS | Mean squared error | 2.56 MiB | <span class="perf-result perf-gain"><strong>2.39 MiB</strong> <small>↓ 6.6%</small></span> |
| Elapsed time | Multiclass cross-entropy | **131.02 ms** | <span class="perf-result perf-slight-loss">131.35 ms <small>↑ 0.3%</small></span> |
| Peak RSS | Multiclass cross-entropy | **2.38 MiB** | <span class="perf-result perf-slight-loss">2.39 MiB <small>↑ 0.4%</small></span> |

<details>
<summary>Benchmark setup and context</summary>
<p>The fused mean squared error computes the mean and its prediction derivative in one pass. The composed baseline builds subtraction, power, and normalization tensors, then sums the normalized squares for reporting. The fused version saves one derivative tensor for backward. Binary cross-entropy with logits and mean absolute error use the same pointwise traversal. The multiclass cross-entropy kernel moved to <code>rash::nn::criterion</code> with the same arithmetic.</p>
</details>

Nine alternating runs used 5,000 forward and backward steps after 20 warmup steps on `[128, 32]` tensors. Both builds used Apple Clang 21 on macOS arm64, C++20, `-O3 -DNDEBUG`, and single-thread OpenBLAS 0.3.29. Loss totals and the checked gradient matched. MSE timings ranged from 43.69–53.66 ms before and 33.58–47.62 ms after. Cross-entropy timings ranged from 129.68–139.84 ms before and 130.07–144.38 ms after.

The baseline is the working tree immediately before `rash::nn::criterion` was introduced. Set `baseline_root` to a copy of that tree and build from the current repository root.

**Testing commands**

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

The old callback allocated a scaled derivative. The shared callback accumulates directly into an existing gradient or transfers the saved derivative buffer for the first contribution.

![Before loss backward created a scaled derivative copy. After it reads the saved derivative and either transfers its buffer or adds directly to the existing prediction gradient.](diagrams/performance-loss-buffers.svg)

| Metric | Details | Before | After |
| --- | --- | ---: | ---: |
| Elapsed time | MSE backward | 23.72 ms | <span class="perf-result perf-gain"><strong>6.80 ms</strong> <small>↓ 71.3%</small></span> |
| Peak RSS | MSE backward | 2.41 MiB | <span class="perf-result perf-slight-gain"><strong>2.34 MiB</strong> <small>↓ 2.9%</small></span> |
| Elapsed time | Weighted MSE backward | 25.47 ms | <span class="perf-result perf-gain"><strong>8.78 ms</strong> <small>↓ 65.5%</small></span> |
| Peak RSS | Weighted MSE backward | 2.45 MiB | <span class="perf-result perf-slight-gain"><strong>2.39 MiB</strong> <small>↓ 2.4%</small></span> |
| Elapsed time | Weighted cross-entropy backward | 22.28 ms | <span class="perf-result perf-gain"><strong>7.78 ms</strong> <small>↓ 65.1%</small></span> |
| Peak RSS | Weighted cross-entropy backward | 2.45 MiB | <span class="perf-result perf-slight-gain"><strong>2.41 MiB</strong> <small>↓ 1.6%</small></span> |
| Elapsed time | MSE forward and backward | 68.39 ms | <span class="perf-result perf-gain"><strong>51.04 ms</strong> <small>↓ 25.4%</small></span> |
| Peak RSS | MSE forward and backward | 2.41 MiB | <span class="perf-result perf-slight-gain"><strong>2.36 MiB</strong> <small>↓ 2.1%</small></span> |
| Elapsed time | Cross-entropy forward and backward | 261.78 ms | <span class="perf-result perf-gain"><strong>246.31 ms</strong> <small>↓ 5.9%</small></span> |
| Peak RSS | Cross-entropy forward and backward | 2.41 MiB | <span class="perf-result perf-slight-gain"><strong>2.39 MiB</strong> <small>↓ 0.8%</small></span> |

<details>
<summary>Benchmark setup and context</summary>
<p>The earlier criterion callback created a scaled derivative tensor before accumulating it into the prediction. The shared callback now scales and adds directly into an existing gradient, or transfers the saved derivative buffer when the prediction has no gradient buffer yet. For the <code>[128, 32]</code> workload, this removes one 32 KiB temporary payload from each loss callback.</p>
</details>

The baseline was the working tree immediately before the shared backward callback. Both builds used the compiler and flags above. Seven alternating runs per build used 10,000 steps after 20 warmups, with an existing prediction gradient buffer reused after each reset. Weighted modes backpropagated through a scalar loss weight of 0.5. Backward-only times exclude building the objective and resetting gradients. Peak RSS is for the whole process. Loss totals and the checked gradient matched in every run.

Use the benchmark build commands above with `baseline_root` pointing to the pre-backward working tree and omit `-DCRITERION_BASELINE` so both executables use the criterion API. The optional third argument selects which phase to time.

**Testing commands**

```sh
OPENBLAS_NUM_THREADS=1 build/profile/criterion-before mse 10000 chained
OPENBLAS_NUM_THREADS=1 build/profile/criterion-after mse 10000 chained
```

Use `backward` for the unweighted loss backward only, or `step` for the full loop. Pass `cross` in place of `mse` to exercise multiclass cross-entropy.

## Image-classifier script simplification

The experiment reads the dataset split CSVs, keeps area resize and a resized-image cache, and chooses the checkpoint by validation accuracy. The training policies differed between the two revisions.

| Metric | Details | Before | After |
| --- | --- | ---: | ---: |
| Elapsed time | Replay 150 saved predictions | 0.621 s | <span class="perf-result perf-slight-gain"><strong>0.612 s</strong> <small>↓ 1.4%</small></span> |
| Peak RSS | Replay 150 saved predictions | 7.23 MiB | <span class="perf-result perf-slight-gain"><strong>7.22 MiB</strong> <small>↓ 0.1%</small></span> |
| Elapsed time | Train and evaluate for three epochs | 5.702 s | <span class="perf-result perf-slight-gain"><strong>5.398 s</strong> <small>↓ 5.3%</small></span> |
| Peak RSS | Train and evaluate for three epochs | 12.78 MiB | <span class="perf-result perf-slight-gain"><strong>12.50 MiB</strong> <small>↓ 2.2%</small></span> |

The timings use the two script revisions from that simplification pass. Both builds used Apple Clang 21, C++20, `-O3 -DNDEBUG`, and one OpenBLAS 0.3.29 thread on macOS arm64. Five alternating prediction runs per build used the same checkpoint and produced byte-identical CSVs. The ranges overlapped. Three alternating training runs per build included checkpoint writing, reload, and test evaluation. Trainer times also overlapped, and the training policies differed. The tutorial's fresh checkpoint reproduced the predictions from its own training run.

Build both versions with the Makefile command in the experiment README and pass `CXXFLAGS="-O3 -DNDEBUG"`. Set `binary` to the executable under measurement and `dataset` to the supplied root. Use an empty run directory for each training measurement.

**Testing commands**

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$binary" train "$dataset" "$fresh_run" 3
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$binary" predict "$dataset" \
  "$dataset/splits/test.csv" "$saved/model.rash" "$replay_csv"
```

## Building a PNG training example

The teaching source enables PNG support and the Makefile finds its local `vendor/stb/stb_image.h`. The positional build and the `compile` alias both select the tutorial. A bare `make` still builds the ANN example.

| Metric | Details | Before | After |
| --- | --- | ---: | ---: |
| Median build time | Explicit PNG flags → source-local setup | **5.35 s** | <span class="perf-result perf-slight-loss">5.62 s <small>↑ 5.0%</small></span> |
| Observed build-time range | Three alternating builds | 5.08–6.96 s | 5.59–6.31 s |
| Peak build RSS | Ranges overlapped | 472 MiB | <span class="perf-result perf-slight-gain"><strong>437 MiB</strong> <small>↓ 7.4%</small></span> |
| Executable size | Matched build | 276,600 bytes | 276,600 bytes |

GCC 14 C++20 on macOS arm64. C++17 and C++20 tutorial builds reproduced 150 saved predictions from the existing checkpoint.

**Testing commands**

```sh
make experiments/cats-dogs/train.cpp CPPFLAGS="-DRASH_ENABLE_STB_IMAGE -isystem experiments/cats-dogs/vendor/stb"
make experiments/cats-dogs/train.cpp
```

## Direct tensor input

A single-input callback now receives the batch tensor by reference. The list callback remains available for multi-input layers and existing subclasses.

| Metric | Details | Before | After |
| --- | --- | ---: | ---: |
| Median replay time | List callback → direct tensor callback | 0.616 s | <span class="perf-result perf-slight-gain"><strong>0.611 s</strong> <small>↓ 0.8%</small></span> |
| Observed replay range | 150 predictions, including PNG decoding | 0.607–0.763 s | 0.604–0.619 s |
| Median peak RSS | Prediction replay | **7.20 MiB** | <span class="perf-result perf-slight-loss">7.23 MiB <small>↑ 0.4%</small></span> |

Five alternating runs with the same checkpoint reproduced all 150 prediction rows byte for byte. Apple Clang 21, C++20, `-O3 -DNDEBUG`, and single-thread OpenBLAS 0.3.29 on macOS arm64. Use the same compiler settings and test manifest for each executable.

**Testing commands**

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$binary" predict "$dataset" \
  "$dataset/splits/test.csv" "$saved/model.rash" "$predictions"
```

## Tensor and TensorMeta samples

Metadata samples can move the first payload into the batch buffer. Tensor samples copy their values into the owning batch.

| Metric | Details | Before | After |
| --- | --- | ---: | ---: |
| Collation time | TensorMeta before the shared loader → TensorMeta with the shared loader | 31.20 ms | <span class="perf-result perf-slight-gain"><strong>31.15 ms</strong> <small>↓ 0.2%</small></span> |
| Collation time | TensorMeta before the shared loader → Tensor with the shared loader | **31.20 ms** | <span class="perf-result perf-slight-loss">32.05 ms <small>↑ 2.7%</small></span> |
| Peak RSS | TensorMeta before the shared loader → TensorMeta with the shared loader | 14.91 MiB | 14.91 MiB |
| Peak RSS | TensorMeta before the shared loader → Tensor with the shared loader | **14.91 MiB** | <span class="perf-result perf-slight-loss">14.92 MiB <small>↑ 0.1%</small></span> |

<details>
<summary>Benchmark setup and context</summary>
<p>The tensor batch loader wraps the stacked values once per batch. For <code>TensorMeta</code> samples it can move the first sample&#x27;s storage into the batch buffer. For <code>Tensor</code> samples it reads their values and copies them into the owning batch, leaving the source handles and graphs intact.</p>
</details>

Nine alternating runs used Apple Clang 21, C++20, and `-O3 -DNDEBUG` on macOS arm64. Each run generated 2,048 samples of shape `[128, 128, 3]` in batches of 32 and summed the first and last values of each batch, following the [tensor batch benchmark](#stacking-tensormeta-samples). For the Tensor case, the fetch callback wrapped the same generated values in a Tensor before returning them. The checksum was 131,008 throughout. Metadata timings overlapped. The Tensor timing includes creating those individual Tensor samples.

### Direct batch return and EOF

`TensorDataLoader::next()` returns a tensor directly. On exhaustion its shape is `{0}`, so the loop checks `batch.size(0)` for EOF.

| Metric | Details | Before | After |
| --- | --- | ---: | ---: |
| Median collation time | Optional return → direct tensor return | **30.61 ms** | <span class="perf-result perf-slight-loss">30.73 ms <small>↑ 0.4%</small></span> |
| Peak RSS | 2,048 metadata samples | 14.91 MiB | 14.91 MiB |

Nine alternating runs used the same flags and fixtures as the preceding benchmark. Timing ranges overlapped and the checksum was 131,008. To reproduce, stop the earlier loop on an empty optional and the updated one when `batch.size(0) == 0`.

## Persistent network modes

`train()` and `infer()` propagate the selected mode to registered descendants, so forward calls can read it from the model.

| Metric | Details | Before | After |
| --- | --- | ---: | ---: |
| Median replay time | Explicit mode → persistent mode | 0.629 s | 0.629 s |
| Observed replay range | 150 test images | 0.622–0.802 s | 0.620–0.631 s |
| Median peak RSS | Prediction replay | 7.25 MiB | <span class="perf-result perf-slight-gain"><strong>7.20 MiB</strong> <small>↓ 0.7%</small></span> |

Five alternating runs with a fixed checkpoint produced byte-identical predictions. Apple Clang 21, C++20, `-O3 -DNDEBUG`, and single-thread OpenBLAS 0.3.29 on macOS arm64.

**Testing commands**

```sh
"$binary" predict ROOT MANIFEST CHECKPOINT OUTPUT_CSV
```

Build both versions with the same flags and run each executable against the same files.

## Tensor layout and batch shape pass

Batched matmul reads the existing shape prefixes, storage-order permutations copy flat values, and reshape backward adds directly to a compatible gradient buffer.

| Metric | Details | Before | After |
| --- | --- | ---: | ---: |
| Elapsed time | 400,000 batched calls, eight 2 × 2 products per call | 264.12 ms | <span class="perf-result perf-gain"><strong>245.51 ms</strong> <small>↓ 7.0%</small></span> |
| C++ allocation calls | 400,000 batched calls, eight 2 × 2 products per call | 3,600,004 | <span class="perf-result perf-gain"><strong>2,800,004</strong> <small>↓ 22.2%</small></span> |
| Peak RSS | 400,000 batched calls, eight 2 × 2 products per call | 2.31 MiB | <span class="perf-result perf-slight-gain"><strong>2.30 MiB</strong> <small>↓ 0.4%</small></span> |
| Elapsed time | 2,000 batched calls, eight 32 × 32 products per call | **29.83 ms** | <span class="perf-result perf-slight-loss">29.87 ms <small>↑ 0.1%</small></span> |
| C++ allocation calls | 2,000 batched calls, eight 32 × 32 products per call | 18,004 | <span class="perf-result perf-gain"><strong>14,004</strong> <small>↓ 22.2%</small></span> |
| Peak RSS | 2,000 batched calls, eight 32 × 32 products per call | 2.44 MiB | <span class="perf-result perf-slight-gain"><strong>2.42 MiB</strong> <small>↓ 0.8%</small></span> |
| Elapsed time | 600 storage-order-preserving permutations | 164.20 ms | <span class="perf-result perf-gain"><strong>9.99 ms</strong> <small>↓ 93.9%</small></span> |
| C++ allocation calls | 600 storage-order-preserving permutations | 3,603 | <span class="perf-result perf-gain"><strong>2,403</strong> <small>↓ 33.3%</small></span> |
| Peak RSS | 600 storage-order-preserving permutations | 4.20 MiB | 4.20 MiB |
| Elapsed time | 600 spatial axis swaps | 182.07 ms | <span class="perf-result perf-slight-gain"><strong>182.01 ms</strong> <small>↓ &lt;0.1%</small></span> |
| C++ allocation calls | 600 spatial axis swaps | 3,603 | 3,603 |
| Peak RSS | 600 spatial axis swaps | 4.20 MiB | 4.20 MiB |
| Elapsed time | 1,500 reshape forward and backward steps | 67.83 ms | <span class="perf-result perf-gain"><strong>53.44 ms</strong> <small>↓ 21.2%</small></span> |
| C++ allocation calls | 1,500 reshape forward and backward steps | 12,011 | <span class="perf-result perf-gain"><strong>9,011</strong> <small>↓ 25.0%</small></span> |
| Peak RSS | 1,500 reshape forward and backward steps | 4.73 MiB | <span class="perf-result perf-gain"><strong>4.23 MiB</strong> <small>↓ 10.6%</small></span> |
| Elapsed time | 30,000 ANN training steps | **359.35 ms** | <span class="perf-result perf-slight-loss">361.34 ms <small>↑ 0.6%</small></span> |
| C++ allocation calls | 30,000 ANN training steps | 1,650,036 | 1,650,036 |
| Peak RSS | 30,000 ANN training steps | **2.56 MiB** | <span class="perf-result perf-slight-loss">2.58 MiB <small>↑ 0.8%</small></span> |

<details>
<summary>Benchmark setup and context</summary>
<p>Batched matmul now broadcasts the existing shape prefixes directly. Permutations that preserve row-major order copy the flat payload without walking coordinates. Reshape backward adds the flat derivative into an existing input gradient when the layouts allow it. The first contribution still creates an owning gradient with the input shape.</p>
</details>

Seven alternating runs per build used Apple Clang 21, C++20, `-O3 -DNDEBUG`, and one OpenBLAS 0.3.29 thread on macOS arm64. Checksums matched throughout. Allocation counts came from a separate instrumented build. Large batched matmul, spatial axis swaps, and ANN training timings overlapped between the builds. The 2 × 2 matmul ranges were 261.39–272.10 ms before and 243.57–257.94 ms after. The reshape workload reuses an allocated gradient after zeroing it each iteration. Its removed temporary held 512 KiB of doubles for the benchmark shape.

Build `benchmarks/profile.cpp` against the headers immediately before this pass and the updated headers using the same flags. Pass `-DRASH_BENCH_ALLOCATIONS` to a separate build to count allocations.

**Testing commands**

```sh
OPENBLAS_NUM_THREADS=1 build/profile/before batched-matmul-small
OPENBLAS_NUM_THREADS=1 build/profile/after batched-matmul-small
```

The other workload names are `batched-matmul-large`, `permute-singleton`, `permute-spatial`, `reshape-backward`, and `training`.

An image-classifier replay produced byte-identical predictions for all 150 images. With the same checkpoint and seven alternating runs, replay medians were **0.635 s** before and 0.637 s after, and peak RSS medians were **7.20** and 7.25 MiB. The replay includes PNG decoding and model inference.

## Two-convolution cat/dog classifier

The tutorial classifier uses two stride-2 convolutions with ReLU and a linear head. These are measurements of one configuration.

| Metric | Details | Before | After |
| --- | --- | ---: | ---: |
| Trainable parameters | Two-convolution classifier | — | 3,442 |
| Best validation accuracy | Two-convolution classifier | — | 125/150 (83.33%) |
| Median fit time | Two-convolution classifier | — | 11.56 s |
| Median total time including checkpoint reload and test inference | Two-convolution classifier | — | 12.45 s |
| Median peak process RSS | Two-convolution classifier | — | 11.41 MiB |
| Test accuracy after reload | Two-convolution classifier | — | 127/150 (84.67%) |
| Checkpoint size | Two-convolution classifier | — | 27,788 bytes |

Three runs used 40 epochs, batch size 32, seed 2027, and Adam at 0.0015 on the same 700/150/150 train/validation/test images in CSV order. The builds used Apple Clang 21, C++20, `-O3 -DNDEBUG`, and one OpenBLAS 0.3.29 thread on macOS arm64. Fit time includes image decoding, training, validation, and checkpoint writes. The saved run is in `experiments/cats-dogs/runs/tutorial-two-conv/`.

To reproduce the total time from the repository root, choose a fresh run directory and run:

**Testing commands**

```sh
experiment=experiments/cats-dogs
make "$experiment/train.cpp" SMALL=0 CXX=clang++ CXXFLAGS="-O3 -DNDEBUG"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /usr/bin/time -p ./build/bin/train train "$experiment" "$fresh_run" 40
```

## Optional CUDA backend CPU comparison

CUDA can keep dense model inputs, weights, activations, gradients, and updates on the device. This check measures the existing CPU build before and after adding the backend. Both builds disabled CUDA. The runs used Apple Clang 21, C++20, `-O3 -DNDEBUG`, and OpenBLAS 0.3.29 with one thread on macOS arm64. Values are medians from seven alternating runs against baseline `b79d957`. Output checksums matched across the pairs.

| Metric | Details | Before | After |
| --- | --- | ---: | ---: |
| Elapsed time | `linear-small` inference | **13.22 ms** | <span class="perf-result perf-slight-loss">13.27 ms</span> |
| Peak RSS | `linear-small` inference | 2.22 MiB | 2.22 MiB |
| Elapsed time | `linear-batch` forward and backward | **242.65 ms** | <span class="perf-result perf-slight-loss">247.53 ms</span> |
| Peak RSS | `linear-batch` forward and backward | **3.39 MiB** | <span class="perf-result perf-slight-loss">3.41 MiB</span> |
| Elapsed time | `conv-tile` forward and backward | 126.43 ms | <span class="perf-result perf-slight-gain"><strong>126.41 ms</strong></span> |
| Peak RSS | `conv-tile` forward and backward | **3.64 MiB** | <span class="perf-result perf-slight-loss">3.66 MiB</span> |

The table above describes the existing CPU layer probes, whose training timings exclude optimizer updates. The [Kaggle CUDA dense benchmarks](#kaggle-cuda-dense-benchmarks) include complete training steps.

**Testing commands** · [Build the layer benchmark](#build-the-layer-benchmark)

```sh
OPENBLAS_NUM_THREADS=1 build/profile/layers linear-small eval
OPENBLAS_NUM_THREADS=1 build/profile/layers linear-batch train
OPENBLAS_NUM_THREADS=1 build/profile/layers conv-tile train
```

### Explicit GPU and CPU transfer methods

The benchmark now calls `to_gpu(index)` only for CUDA work. Seven alternating CPU runs per case with batch 8, width 32, and 12,000 timed steps found matching checksums and median changes below 1.5%. The CUDA kernels were outside this comparison.

| Metric | Details | Before | After |
| --- | --- | ---: | ---: |
| Elapsed time | Inference, resident | **18.23 ms** | <span class="perf-result perf-slight-loss">18.49 ms</span> |
| Elapsed time | Inference, transfer | 20.99 ms | <span class="perf-result perf-slight-gain"><strong>20.80 ms</strong></span> |
| Elapsed time | Training, resident | 73.16 ms | <span class="perf-result perf-slight-gain"><strong>72.51 ms</strong></span> |
| Elapsed time | Training, transfer | 77.25 ms | <span class="perf-result perf-slight-gain"><strong>76.90 ms</strong></span> |

**Testing commands**

```sh
cmake -S . -B build/bench-cpu -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=20 -DRASH_BUILD_BACKEND_BENCHMARK=ON
cmake --build build/bench-cpu --target rashBackendBench
for mode in infer train; do
  for placement in resident transfer; do
    OPENBLAS_NUM_THREADS=1 build/bench-cpu/rashBackendBench cpu "$mode" 8 32 12000 "$placement"
  done
done
```

## Kaggle CUDA dense benchmarks

Kaggle built commit `6dcb504` with GCC 13.3, C++20, CUDA Toolkit 13.0.88, and OpenBLAS 0.3.26. The benchmarks used one Tesla T4 and one OpenBLAS CPU thread. The CUDA correctness binary passed in the two-T4 environment. The timing workloads use seeded synthetic FP64 inputs and targets. The CUDA backend benchmark validated CPU and GPU checksums. The local run record is `experiments/cuda-test-1/rash-cuda-test-1.ipynb`.

### Dense training and inference throughput

![At hidden width 256, the measured T4 training speedup grows with batch size. Resident batches show a larger gain than per-batch transfers at the largest sizes.](diagrams/cuda-batch-speedup.svg)

The benchmark uses two Linear layers with ReLU between them. Training includes gradient reset, forward, mean squared error, backward, and SGD. Resident runs place data before timing and read one result afterward. Transfer runs prepare each batch, upload inputs and targets on CUDA, and fetch a host result each step. Model setup and five warmup steps are excluded. Values are medians in milliseconds per step. Batch 128 × width 256 appears in both the five-run check and the three-run sweep.

| Metric | Batch × width · timing | CPU | CUDA |
| --- | --- | ---: | ---: |
| Inference, resident | 128 × 256 · 40 steps, 5 runs | 0.831 ms | <span class="perf-result perf-gain"><strong>0.414 ms</strong> <small>2.01×</small></span> |
| Inference, transfer | 128 × 256 · 40 steps, 5 runs | 0.900 ms | <span class="perf-result perf-gain"><strong>0.673 ms</strong> <small>1.34×</small></span> |
| Training, resident | 128 × 256 · 40 steps, 5 runs | 3.514 ms | <span class="perf-result perf-gain"><strong>1.412 ms</strong> <small>2.49×</small></span> |
| Training, transfer | 128 × 256 · 40 steps, 5 runs | 3.096 ms | <span class="perf-result perf-gain"><strong>1.375 ms</strong> <small>2.25×</small></span> |
| Inference, resident | 512 × 512 · 40 steps, 3 runs | 11.755 ms | <span class="perf-result perf-gain"><strong>4.200 ms</strong> <small>2.80×</small></span> |
| Inference, transfer | 512 × 512 · 40 steps, 3 runs | 11.358 ms | <span class="perf-result perf-gain"><strong>4.113 ms</strong> <small>2.76×</small></span> |
| Training, resident | 512 × 512 · 40 steps, 3 runs | 37.692 ms | <span class="perf-result perf-gain"><strong>8.326 ms</strong> <small>4.53×</small></span> |
| Training, transfer | 512 × 512 · 40 steps, 3 runs | 35.668 ms | <span class="perf-result perf-gain"><strong>9.863 ms</strong> <small>3.62×</small></span> |
| Inference, resident | 128 × 256 · 40 steps, 3 runs | 0.855 ms | <span class="perf-result perf-gain"><strong>0.392 ms</strong> <small>2.18×</small></span> |
| Inference, transfer | 128 × 256 · 40 steps, 3 runs | 0.851 ms | <span class="perf-result perf-gain"><strong>0.650 ms</strong> <small>1.31×</small></span> |
| Training, resident | 128 × 256 · 40 steps, 3 runs | 3.445 ms | <span class="perf-result perf-gain"><strong>1.289 ms</strong> <small>2.67×</small></span> |
| Training, transfer | 128 × 256 · 40 steps, 3 runs | 3.011 ms | <span class="perf-result perf-gain"><strong>1.373 ms</strong> <small>2.19×</small></span> |
| Inference, resident | 512 × 256 · 30 steps, 3 runs | 3.079 ms | <span class="perf-result perf-gain"><strong>1.667 ms</strong> <small>1.85×</small></span> |
| Inference, transfer | 512 × 256 · 30 steps, 3 runs | 3.356 ms | <span class="perf-result perf-gain"><strong>2.602 ms</strong> <small>1.29×</small></span> |
| Training, resident | 512 × 256 · 30 steps, 3 runs | 11.173 ms | <span class="perf-result perf-gain"><strong>4.387 ms</strong> <small>2.55×</small></span> |
| Training, transfer | 512 × 256 · 30 steps, 3 runs | 10.769 ms | <span class="perf-result perf-gain"><strong>3.657 ms</strong> <small>2.94×</small></span> |
| Inference, resident | 2,048 × 256 · 20 steps, 3 runs | 12.551 ms | <span class="perf-result perf-gain"><strong>5.159 ms</strong> <small>2.43×</small></span> |
| Inference, transfer | 2,048 × 256 · 20 steps, 3 runs | 13.407 ms | <span class="perf-result perf-gain"><strong>5.883 ms</strong> <small>2.28×</small></span> |
| Training, resident | 2,048 × 256 · 20 steps, 3 runs | 42.282 ms | <span class="perf-result perf-gain"><strong>10.593 ms</strong> <small>3.99×</small></span> |
| Training, transfer | 2,048 × 256 · 20 steps, 3 runs | 43.377 ms | <span class="perf-result perf-gain"><strong>12.212 ms</strong> <small>3.55×</small></span> |
| Inference, resident | 8,192 × 256 · 12 steps, 3 runs | 60.472 ms | <span class="perf-result perf-gain"><strong>13.620 ms</strong> <small>4.44×</small></span> |
| Inference, transfer | 8,192 × 256 · 12 steps, 3 runs | 64.402 ms | <span class="perf-result perf-gain"><strong>23.273 ms</strong> <small>2.77×</small></span> |
| Training, resident | 8,192 × 256 · 12 steps, 3 runs | 196.607 ms | <span class="perf-result perf-gain"><strong>27.167 ms</strong> <small>7.24×</small></span> |
| Training, transfer | 8,192 × 256 · 12 steps, 3 runs | 185.463 ms | <span class="perf-result perf-gain"><strong>40.255 ms</strong> <small>4.61×</small></span> |
| Inference, resident | 32,768 × 256 · 6 steps, 3 runs | 369.763 ms | <span class="perf-result perf-gain"><strong>36.824 ms</strong> <small>10.04×</small></span> |
| Inference, transfer | 32,768 × 256 · 6 steps, 3 runs | 483.277 ms | <span class="perf-result perf-gain"><strong>135.587 ms</strong> <small>3.56×</small></span> |
| Training, resident | 32,768 × 256 · 6 steps, 3 runs | 951.691 ms | <span class="perf-result perf-gain"><strong>105.801 ms</strong> <small>9.00×</small></span> |
| Training, transfer | 32,768 × 256 · 6 steps, 3 runs | 1,056.194 ms | <span class="perf-result perf-gain"><strong>257.951 ms</strong> <small>4.09×</small></span> |
| Inference, resident | 512 × 1,024 · 12 steps, 3 runs | 40.777 ms | <span class="perf-result perf-gain"><strong>10.720 ms</strong> <small>3.80×</small></span> |
| Inference, transfer | 512 × 1,024 · 12 steps, 3 runs | 40.029 ms | <span class="perf-result perf-gain"><strong>13.368 ms</strong> <small>2.99×</small></span> |
| Training, resident | 512 × 1,024 · 12 steps, 3 runs | 116.865 ms | <span class="perf-result perf-gain"><strong>26.067 ms</strong> <small>4.48×</small></span> |
| Training, transfer | 512 × 1,024 · 12 steps, 3 runs | 117.944 ms | <span class="perf-result perf-gain"><strong>28.841 ms</strong> <small>4.09×</small></span> |
| Inference, resident | 1,024 × 2,048 · 6 steps, 3 runs | 300.876 ms | <span class="perf-result perf-gain"><strong>74.482 ms</strong> <small>4.04×</small></span> |
| Inference, transfer | 1,024 × 2,048 · 6 steps, 3 runs | 302.626 ms | <span class="perf-result perf-gain"><strong>84.902 ms</strong> <small>3.56×</small></span> |
| Training, resident | 1,024 × 2,048 · 6 steps, 3 runs | 859.798 ms | <span class="perf-result perf-gain"><strong>182.274 ms</strong> <small>4.72×</small></span> |
| Training, transfer | 1,024 × 2,048 · 6 steps, 3 runs | 851.076 ms | <span class="perf-result perf-gain"><strong>196.333 ms</strong> <small>4.33×</small></span> |

At batch 32,768 and width 256, GPU training went from 105.801 ms resident to 257.951 ms per step with transfers. The 152.150 ms difference includes host preparation and result readback as well as input and target uploads. The GPU retained a 4.09× advantage over the tested CPU baseline in transfer mode.

**Testing commands** · [Build on NVIDIA hardware](tutorials/12-cuda.md#test-and-benchmark-in-colab)

```sh
bench=build/kaggle-cuda/rashBackendBench
python3 benchmarks/compare_backends.py "$bench" \
  --batch 128 --width 256 --steps 40 --repeats 5 --cpu-threads 1 --device 0

while read -r batch width steps; do
  python3 benchmarks/compare_backends.py "$bench" \
    --batch "$batch" --width "$width" --steps "$steps" --repeats 3 --cpu-threads 1 --device 0
done <<'CASES'
512   512   40
128   256   40
512   256   30
2048  256   20
8192  256   12
32768 256    6
512   1024  12
1024  2048   6
CASES
```

### Dense training phase sweep

The notebook's standalone phase sweep holds input and output widths at 512 and 128 and varies batch size, hidden width, and hidden depth. Each configuration uses 16 seeded, in-memory batches. The table gives mean milliseconds per full step over 20 steps after five warmups, with upload and loss readback enabled. Full-step timing leaves phase synchronization disabled. Every configuration matched final loss across CPU and CUDA within the harness tolerance of `1e-8`.

| Metric | Batch × hidden width × hidden layers | CPU | CUDA |
| --- | --- | ---: | ---: |
| Full step | 64 × 512 × 2 · 590,976 parameters | 8.454 ms | <span class="perf-result perf-gain"><strong>3.586 ms</strong> <small>2.36×</small></span> |
| Full step | 256 × 512 × 2 · 590,976 parameters | 25.753 ms | <span class="perf-result perf-gain"><strong>8.724 ms</strong> <small>2.95×</small></span> |
| Full step | 1,024 × 512 × 2 · 590,976 parameters | 121.590 ms | <span class="perf-result perf-gain"><strong>20.746 ms</strong> <small>5.86×</small></span> |
| Full step | 256 × 1,024 × 2 · 1,706,112 parameters | 68.871 ms | <span class="perf-result perf-gain"><strong>16.536 ms</strong> <small>4.16×</small></span> |
| Full step | 256 × 1,536 × 2 · 3,345,536 parameters | 123.852 ms | <span class="perf-result perf-gain"><strong>25.080 ms</strong> <small>4.94×</small></span> |
| Full step | 256 × 1,024 × 4 · 3,805,312 parameters | 148.675 ms | <span class="perf-result perf-gain"><strong>30.202 ms</strong> <small>4.92×</small></span> |

The 3.8-million-parameter configuration spent 28.718 of its 29.751 phase-timed GPU milliseconds in forward and backward, about 97%. At fixed width 512, raising the batch from 64 to 1,024 increased GPU upload from 0.133 to 1.248 ms per step. Changing the hidden width at a fixed batch size leaves the input and target shapes unchanged.

| Phase, batch 256 × width 1,024 × depth 4 | CPU | CUDA |
| --- | ---: | ---: |
| Batch prep | 0.194 ms | <span class="perf-result perf-slight-gain"><strong>0.156 ms</strong></span> |
| Input and target upload | — | 0.412 ms |
| Forward | 51.837 ms | <span class="perf-result perf-gain"><strong>10.013 ms</strong></span> |
| Loss | 0.193 ms | <span class="perf-result perf-gain"><strong>0.029 ms</strong></span> |
| Backward | 91.620 ms | <span class="perf-result perf-gain"><strong>18.705 ms</strong></span> |
| SGD reset and update | 5.327 ms | <span class="perf-result perf-gain"><strong>0.411 ms</strong></span> |
| Scalar loss readback | **0.001 ms** | <span class="perf-result perf-slight-loss">0.017 ms</span> |
| Full step with phase timing | 149.178 ms | <span class="perf-result perf-gain"><strong>29.751 ms</strong></span> |

The detailed phase run waits for CUDA at phase boundaries. Use the full-step column for backend speed comparisons. The notebook contains a second sweep with the same configurations. Batch 1,024 and hidden width 512 varied from 92.491 to 121.590 ms on CPU across the two sweeps, so the ratios describe the recorded runs and can vary between sessions.

**Testing command** · Build the standalone C++ phase harness from the notebook's final code cell against `build/kaggle-cuda/librash_cuda.a`, then run it with the same arguments.

```sh
OPENBLAS_NUM_THREADS=1 /kaggle/working/rash-phases/phase_sweep 20 /kaggle/working/rash-phases/phase-sweep.csv
```

### Dense training profiler results

Nsight Systems and Callgrind profiled the two-layer model at batch 512 and width 512. In the CUDA trace, FP64 GEMM accounted for about 95% of recorded GPU kernel time. In the CPU transfer profile, `cblas_dgemm` accounted for about 86% of Callgrind instruction counts. The CUDA memory trace recorded 8.397 MB of uploads in resident mode and 192.946 MB in transfer mode, including setup and warmups.

One `cudaMallocAsync` call took 218.852 ms out of 219.743 ms across all 636 resident-trace allocation calls. The median was 0.980 µs. The trace includes startup. A warmed-up capture would isolate recurring allocation cost. The allocation and synchronization figures are CUDA API durations, and Callgrind percentages are instruction counts.

**Testing commands**

```sh
export OPENBLAS_NUM_THREADS=1
mkdir -p build/profile
for placement in resident transfer; do
  trace="build/profile/cuda-train-$placement"
  nsys profile --trace=cuda,osrt --sample=none --cpuctxsw=none --force-overwrite=true \
    -o "$trace" build/kaggle-cuda/rashBackendBench cuda train 512 512 40 "$placement" 0
  nsys stats --force-export=true \
    --report cuda_api_sum,cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_gpu_mem_size_sum "$trace.nsys-rep"
done

cmake -S . -B build/kaggle-cpu-profile -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_CXX_STANDARD=20 \
  -DRASH_ENABLE_CUDA=OFF -DRASH_SMALL_BINARIES=OFF -DRASH_BUILD_BACKEND_BENCHMARK=ON -DBUILD_TESTING=OFF
cmake --build build/kaggle-cpu-profile --target rashBackendBench --parallel 2
valgrind --tool=callgrind --callgrind-out-file=build/profile/cpu-train-transfer.callgrind \
  build/kaggle-cpu-profile/rashBackendBench cpu train 512 512 10 transfer
callgrind_annotate --inclusive=yes build/profile/cpu-train-transfer.callgrind
```

The run covers the dense FP64 training path and in-memory batch preparation. Long-run CUDA memory stability, CUDA C++17, a multithreaded CPU comparison, and real-data training remain open.

## In-place gradient clipping

Both clipping APIs work on the stored gradients. The CPU probe compares copying gradients with `fetchGrad()`, clipping the copies, and writing them back with `updateGrad()` against clipping in place. The norm versions use the same scaled L2 reduction. Each run clips four tensors with 131,072 doubles each, using a limit of 2. Gradient setup is outside the timer.

| Metric | Details | Snapshot round trip | In place |
| --- | --- | ---: | ---: |
| Elapsed time | Global L2 norm | 59.00 ms | <span class="perf-result perf-gain"><strong>55.98 ms</strong> <small>↓ 5.1%</small></span> |
| Peak RSS | Global L2 norm | 18.14 MiB | <span class="perf-result perf-gain"><strong>12.14 MiB</strong> <small>↓ 33.1%</small></span> |
| Elapsed time | Per-element value | 8.78 ms | <span class="perf-result perf-gain"><strong>4.49 ms</strong> <small>↓ 48.8%</small></span> |
| Peak RSS | Per-element value | 18.14 MiB | <span class="perf-result perf-gain"><strong>12.14 MiB</strong> <small>↓ 33.1%</small></span> |

Results are medians of seven alternating runs for each method. The probe timed 50 calls after three warmups, with identical squared-gradient checksums. It used Apple Clang 21, C++20, `-O3 -DNDEBUG`, and one OpenBLAS thread on macOS arm64.

The CUDA norm path reuses up to 16 KiB for partial reductions within a call and synchronizes once to read two doubles. CUDA value clipping queues one kernel per active gradient and uses the existing gradient buffers. NVIDIA execution and profiling of these new clipping paths remain pending.

**Testing commands**

```sh
mkdir -p build/profile
"${CXX:-c++}" -std=c++20 -O3 -DNDEBUG -I. \
  benchmarks/gradientClipProfile.cpp $(pkg-config --cflags-only-I --libs openblas) \
  -o build/profile/gradient-clip
for method in norm value; do
  OPENBLAS_NUM_THREADS=1 build/profile/gradient-clip "$method" snapshot
  OPENBLAS_NUM_THREADS=1 build/profile/gradient-clip "$method" in-place
done
```

The command prints elapsed milliseconds, peak RSS bytes on macOS, and a checksum for the clipped gradients.

## CUDA layer expansion

The new layer dispatches preserve the CPU kernels. On CUDA, attention reuses the score allocation for Softmax, direct convolution avoids an unfolded input buffer, and Dropout regenerates its mask from a saved seed. Recurrent layers batch the input projections across steps and keep the hidden and cell gradient carries on the device. Recurrent workspace grows with batch, sequence length, and gate width. Dense attention stores a score per query and key for every head.

The table reports CPU-only medians from seven alternating runs per workload, with the same benchmark source compiled against the working tree before this change and against the final implementation. Both builds used Apple Clang 21, C++20, `-O3 -DNDEBUG`, and one OpenBLAS 0.3.29 thread on macOS arm64. The sampled checksums matched.

| Metric | Details | Before | After |
| --- | --- | ---: | ---: |
| Elapsed time | Conv2d, training | 127.85 ms | <span class="perf-result perf-slight-loss">128.28 ms</span> |
| Peak RSS | Conv2d, training | 3.66 MiB | 3.66 MiB |
| Elapsed time | Causal attention, training | 223.38 ms | <span class="perf-result perf-slight-gain"><strong>223.27 ms</strong></span> |
| Peak RSS | Causal attention, training | 7.27 MiB | <span class="perf-result perf-slight-loss">7.28 MiB</span> |
| Elapsed time | Lstm, training | 119.30 ms | <span class="perf-result perf-slight-gain"><strong>118.84 ms</strong></span> |
| Peak RSS | Lstm, training | 3.36 MiB | 3.36 MiB |
| Elapsed time | BatchNorm, training | 51.78 ms | <span class="perf-result perf-slight-gain"><strong>51.61 ms</strong></span> |
| Peak RSS | BatchNorm, training | 3.52 MiB | <span class="perf-result perf-slight-loss">3.55 MiB</span> |
| Elapsed time | Reshape, inference | 0.98 ms | <span class="perf-result perf-slight-gain"><strong>0.97 ms</strong></span> |
| Peak RSS | Reshape, inference | 2.56 MiB | 2.56 MiB |

The largest absolute timing difference was 0.46 ms over a complete run. Peak host RSS differed by at most 0.03 MiB across these cases.

**Testing commands**

```sh
mkdir -p build/profile
"${CXX:-c++}" -std=c++20 -O3 -DNDEBUG -I. \
  benchmarks/layerProfile.cpp $(pkg-config --cflags-only-I --libs openblas) \
  -o build/profile/layers
export OPENBLAS_NUM_THREADS=1
for layer in conv-tile attention-causal-long lstm batchnorm; do
  build/profile/layers "$layer" train
done
build/profile/layers reshape eval
```

Use the [resident layer commands](tutorials/12-cuda.md#profile-individual-layers) to collect CUDA and CPU timings from the same NVIDIA build. GPU timings and device-memory measurements are pending.

## CUDA classification with stateful optimizers

Cross-entropy reduces each row on-device and saves its logits derivative only when backward is tracked. The loss callback scales and reuses that buffer, or adds its scaled values directly to an accumulated gradient. Prepared class indices upload once per batch. Adam updates its moments and weights in one kernel per parameter using alternating device slots for the beta powers. Momentum SGD updates velocity and weights together. Both use a cleared gradient as zero without writing a zero-filled gradient array.

The CPU comparison uses the same benchmark source with the pre-change and updated library headers. These are medians from seven alternating runs per optimizer on macOS arm64, with Apple Clang 21, C++20, `-O3 -DNDEBUG`, and one OpenBLAS 0.3.29 thread. Each run times 1,200 classification steps after 10 warmups with batch 128, input width 32, and 128 classes. Final losses matched.

| Metric | Details | Before | After |
| --- | --- | ---: | ---: |
| Elapsed time | Adam | 659.07 ms | <span class="perf-result perf-slight-loss">675.44 ms</span> |
| Peak host RSS | Adam | 3.25 MiB | <span class="perf-result perf-slight-gain"><strong>3.22 MiB</strong></span> |
| Elapsed time | Momentum SGD | 571.77 ms | <span class="perf-result perf-slight-gain"><strong>552.00 ms</strong></span> |
| Peak host RSS | Momentum SGD | 3.20 MiB | <span class="perf-result perf-slight-gain"><strong>3.16 MiB</strong></span> |

**Testing commands**

```sh
cmake -S . -B build/classification-profile -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_STANDARD=20 -DRASH_BUILD_BACKEND_BENCHMARK=ON
cmake --build build/classification-profile --target rashTrainingBench
for optimizer in adam momentum; do
  OPENBLAS_NUM_THREADS=1 build/classification-profile/rashTrainingBench cpu "$optimizer" 1200
done
```

The [Kaggle benchmark](tutorials/12-cuda.md#benchmark-classification-training) measures the same stages on NVIDIA hardware. GPU timings and device-memory measurements are pending.

## Projected Parquet streaming

The Parquet reader selects columns before decoding and reads one Arrow record batch at a time. The comparison sums two columns of a file with 300,000 rows and 24 double columns. The eager baseline uses Arrow to load all 24 columns and then sums the selected two. The streaming reader decodes the two requested columns and sums numeric `TensorMeta` rows, including their row conversion cost.

| Metric | Details | Eager Arrow table | RASH projected stream |
| --- | --- | ---: | ---: |
| Elapsed time | Decode and sum two columns | 30.47 ms | <span class="perf-result perf-gain"><strong>26.64 ms</strong> <small>↓ 12.6%</small></span> |
| Peak host RSS | Same process workload | 156.33 MiB | <span class="perf-result perf-gain"><strong>19.22 MiB</strong> <small>↓ 87.7%</small></span> |

These are medians from seven alternating runs on macOS arm64 with Apple Clang 21, C++17, Release flags, and Arrow 22. The checksum was `22499925000` for both paths. The input file was uncompressed and used 8,192-row groups. RASH requested batches of up to 1,024 rows. Arrow can hold additional page and codec buffers, and the result depends on file layout and projection width.

**Testing commands**

```sh
cmake -S . -B build/parquet-profile -DCMAKE_BUILD_TYPE=Release -DRASH_ENABLE_PARQUET=ON
cmake --build build/parquet-profile --target rashParquetBench
build/parquet-profile/rashParquetBench make build/parquet-profile/samples.parquet
build/parquet-profile/rashParquetBench eager build/parquet-profile/samples.parquet
build/parquet-profile/rashParquetBench stream build/parquet-profile/samples.parquet
```

## Project Make launcher on macOS

The launcher reaches the standalone GNU Make directly. The previous Makefile needed an explicit developer directory, GCC executable, and compatibility flag on this machine. Both measured commands built the same matrix multiplication example with Homebrew GCC 14, C++20, OpenBLAS 0.3.29, and compact linking. Values are medians from five alternating builds on macOS arm64. The failed system launcher is outside the comparison.

| Metric | Details | Previous Makefile with explicit setup | Project launcher |
| --- | --- | ---: | ---: |
| Elapsed build time | Compile and link one source | 804.8 ms | <span class="perf-result perf-slight-loss">824.8 ms</span> |
| Peak RSS | Build process resource usage | 162.81 MiB | <span class="perf-result perf-slight-loss">163.59 MiB</span> |
| Executable size | Compact GCC build | 36,416 bytes | 36,416 bytes |

**Testing commands**

```sh
# Run in the checkout with the previous Makefile.
DEVELOPER_DIR=/Library/Developer/CommandLineTools \
  /Library/Developer/CommandLineTools/usr/bin/make compile \
  tests/fairlyEasyMatmulOperationWithTensorMeta.cpp CXX=g++-14 CXXFLAGS=-D_Alignof=alignof

# Run in the updated checkout.
./make compile tests/fairlyEasyMatmulOperationWithTensorMeta.cpp
```

## Shape formatting

The string formatter uses decimal integer conversion and leaves the existing direct-print helper on its original stream path. The duplicate declaration prevented the prior experiment from compiling, so there is no comparable runtime or memory baseline. The embedding experiment printed the expected shape in C++17 and C++20, and a standalone check covered empty vectors, negative values, and multi-digit values.

## Native BPE training and encoding

The tokenizer counts unique byte pieces and weights their pairs by each
piece's frequency. The optimized version releases the frequency map before
counting pairs, drops pieces with no remaining pair, and rewrites each
sequence only from its first matching pair.

| Metric | Details | Before | After |
| --- | --- | ---: | ---: |
| Vocabulary training | 1,569 documents, target 1,024 IDs | 2,196.65 ms | <span class="perf-result perf-slight-gain"><strong>2,099.46 ms</strong> <small>↓ 4.4%</small></span> |
| Encoding time | One pass over the same training documents | 126.92 ms | <span class="perf-result perf-slight-gain"><strong>124.33 ms</strong> <small>↓ 2.0%</small></span> |
| Peak host RSS | Whole probe, including Parquet loading | 38.11 MiB | <span class="perf-result perf-slight-loss">38.89 MiB</span> |

Five alternating process runs used macOS arm64, Apple Clang, C++20 Release,
and Arrow 23. Timed vocabulary training starts after loading the text. Each
process then encodes the corpus five times. Both versions produced the same
token count and ID checksum, and decoded the original bytes exactly. The
small RSS increase describes the full probe process.

**Testing commands**

```sh
cmake -S experiments/next-token-prediction -B build/next-token \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=20
cmake --build build/next-token --target trainNextTokenPrediction
OPENBLAS_NUM_THREADS=1 \
  build/next-token/trainNextTokenPrediction --steps 1 --out build/next-token-profile-native
```

To measure the tokenizer alone, load the training text using `readSplit` from
the experiment. Time `TextTokenizer::train(documents, 1024)` and the loop
below separately. The initial implementation kept the frequency map and
single-ID pieces through training and rewrote each piece from its start.

```cpp
std::uint64_t checksum = 0;
for (const auto& document : documents) {
    for (auto id : tokenizer.encode(document)) checksum = checksum * 31 + id;
}
std::cout << checksum << '\n';
```

## Next-token Make target

The Make target uses the same CMake configure and incremental build steps as the
direct commands. It checks for OpenBLAS before configuring and selects the
experiment's Parquet option.

| Metric | Details | Direct CMake | Make target |
| --- | --- | ---: | ---: |
| Warm build time | Configure and check both existing binaries | 194.8 ms | <span class="perf-result perf-loss">214.9 ms</span> |

Medians from eight alternating warm runs on macOS arm64, with Apple Clang 21,
C++20 Release, Arrow 23, and OpenBLAS 0.3.29. The OpenBLAS pkg-config path was
already set for both commands. Both reused the same build directory and
neither recompiled a source file. The measurement covers the build command.

**Testing commands**

```sh
cmake -S experiments/next-token-prediction -B build/next-token \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=20 -DRASH_ENABLE_PARQUET=ON
cmake --build build/next-token --target trainNextTokenPrediction evalNextTokenPrediction

make next-token
```
