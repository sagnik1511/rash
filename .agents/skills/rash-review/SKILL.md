---
name: rash-review
description: Review RASH changes for tensor and gradient correctness, C++ ownership, API compatibility, allocation regressions, and unverified performance claims.
---

# Review RASH

Identify the exact commit, diff, or working-tree state under review. Read the changed code, its callers, and the relevant contracts in [project context](../../../CONTEXT.md) and [architecture](../../../docs/architecture.md).

Look for issues along the affected path:

| Area | Evidence to check |
| --- | --- |
| Tensor and shape behavior | Shape and numerical results on equal, broadcast, vector, or batched inputs as relevant. Check owning snapshots separately from shared handles. |
| Backward and lifetimes | Expected gradients for every branch, correctly reduced gradient shapes, repeated operands, and disposal of unconsumed outputs. |
| Performance | Count payload-sized allocations separately from total events. For long-run memory, look at trends under a matched workload. Keep timing and RSS claims tied to the actual measurements. |
| Examples and docs | Run applicable commands from [development](../../../docs/development.md), check exit status, and trace diagram edges against source. Treat completion of randomized training as a smoke result. |

Report actionable findings with severity, source location, trigger, and user impact. If the evidence is incomplete, state what remains unverified. Leave implementation edits for a task that includes fixes.
