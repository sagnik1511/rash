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

## Recorded comparison

These measurements characterize one workload on one machine. Use them to understand the mechanisms and repeat the experiment with your own shapes when making performance claims.

The RSS probe built the same program against the original `5297697` headers and the revised headers. Each iteration zeroed a 256-element parameter's gradient, built a shared intermediate and an unused exponential branch, then backpropagated through a separate multiplication loss. The release build used Clang, OpenBLAS with one thread, and macOS `task_info` for RSS.

| Iteration | Original RSS | Revised RSS |
| ---: | ---: | ---: |
| 1,000 | 8.8 MiB | 2.17 MiB |
| 10,000 | 67.4 MiB | 2.20 MiB |
| 20,000 | 132.5 MiB | 2.20 MiB |

A separate release-build allocation probe on `512 × 512` double tensors counted 51 → 2 allocations for 2D matmul, 262,155 → 7 for transpose, and 40 → 3 for inference ReLU. Each revised operation made one payload-sized allocation. These counts describe allocation events during the operation. Measure peak RSS and elapsed time separately when comparing those metrics.
