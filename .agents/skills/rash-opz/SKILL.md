---
name: rash-opz
description: Optimize RASH runtime and memory by profiling hot paths, removing duplicate work and unused input processing, improving tensor and function data flow, and documenting measured before-and-after results.
---

# Optimize RASH

Read [project context](../../../CONTEXT.md), [performance and memory](../../../docs/performance.md), and the relevant [development checks](../../../docs/development.md). Identify the affected entry point and the code revision or working-tree state used as the baseline. Run one pass after each completed development change. For changes confined to build or development tooling, profile the affected command or workflow when it has a measurable workload.

## Find and fix the cost

Profile a representative workload before editing. Separate setup, reading and parsing, forward and backward, or reporting when those phases contribute different costs. Use a focused reproduction to explain a hotspot, then check the calling path before making an end-to-end claim.

- **Duplicate work and code.** Detect repeated computation, validation, traversal, and copies. Consolidate equivalent implementations when the shared path preserves behavior and the benchmark shows no meaningful regression on the affected workload. Preserve specialized BLAS and contiguous fast paths when sharing code would add dispatch, allocation, or lost locality.
- **Unused data.** Follow each parsed field or materialized value to its consumers. Skip work for data nobody uses after checking validation, error behavior, and observable side effects. Pay particular attention to tensor snapshots, loss sampling, and example or developer-tool I/O.
- **Hot functions and data flow.** Trace cost across callers and callees. Prefer eliminating a pass, copy, conversion, or intermediate over tuning arithmetic in a cold helper. Preserve tensor aliasing and snapshot semantics, broadcast shapes, numerical behavior, and operand lifetimes through backward.
- **Memory growth.** Measure temporary allocation separately from retained memory. For long loops, sample resident memory at several iteration counts and check which handles, graph edges, or histories stay live. Give any new cache or retained history an owner, a size bound, and a clear invalidation or release point.

Prefer the implementation that is easier to read, test, and extend when measurements are within run-to-run variation. Keep added performance complexity only when the affected workload shows a repeatable benefit that justifies it. When an approach trades time for memory, changes precision, or changes training or logging behavior, record the tradeoff and keep it within the requested scope. Run applicable correctness and regression checks, including shapes, values, gradients, and lifetimes for changes that reach autograd.

## Profile again and update the docs

End every optimization session by rerunning the baseline workload under matched conditions and re-profiling the changed path. Match the inputs and iteration count, compiler and C++ mode, build flags, BLAS version and thread count, and logging settings. Use repeated timing runs for noisy results. Include both time and memory measurements when the change can affect both.

Record the baseline, final result, reproduction command, and scope in [Performance and memory](../../../docs/performance.md#record-optimization-results). Include regressions or results within measurement noise. If a required measurement is blocked, record the missing metric and the reason, and leave the performance conclusion pending. Update affected guides through [rash-doc-sync](../rash-doc-sync/SKILL.md) when the change alters a documented contract or flow.
