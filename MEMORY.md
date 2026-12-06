# Project memory

[Project context](CONTEXT.md) · [Performance and memory](docs/performance.md) · [Development](docs/development.md)

This file records project decisions and evidence that are useful across development sessions.

## Autograd and memory

| Decision or finding | Evidence and follow-up |
| --- | --- |
| Record only gradient-tracked operations and give graph nodes one-way ownership of their operands. | A callback that captured its own result kept discarded inference outputs and abandoned training branches alive. The `tests/tensorRegression.cpp` checks both cases. |
| Schedule backward by pending downstream contributions. | The old first-visit traversal returned 2 where a two-branch expression has derivative 4. The [architecture walkthrough](docs/architecture.md#reverse-mode-autograd) explains the repeated-edge case. |
| Separate graph retention from test output retention. | The optimization examples now stream loss samples and bound the plotted sample count. The original complex demo also discarded a graph branch each iteration. |
| Report allocation events, resident memory, and elapsed time as distinct measures. | The [recorded probes](docs/performance.md#recorded-comparison) measured allocation counts and RSS on defined workloads. They did not measure speedups or establish a peak-memory bound for every model. |

## Verification record

- All five standalone test programs compiled and ran after the graph and example updates. The ANN ran 20,000 steps, and both optimization demos generated plots.
- The focused tensor regression passed with AddressSanitizer and UndefinedBehaviorSanitizer when the graph and tensor changes were verified.
- The [C++20 release record](docs/releases/0.0.0.11.md) lists the CMake consumer check, the C++17 and C++20 test matrix, sanitizer results, and CI checks awaiting a push. The [macOS command](docs/quickstart.md#macos) records the local toolchain workaround.

Update this record when a lasting decision changes or new evidence supersedes an old result. Keep current public behavior in the guides and code, and link there from this file.
