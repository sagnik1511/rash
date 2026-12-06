---
name: rash-dev
description: Implement or debug changes in the RASH C++ tensor and autograd repository, including tensor kernels, graph behavior, activations, and training examples.
---

# Develop RASH

Read [project context](../../../CONTEXT.md) first. Use [project memory](../../../MEMORY.md) for ownership, performance, and compiler history. Trace the change from the public `Tensor` or `TensorMeta` entry point to the kernel or graph callback.

- For shape or kernel changes, check contiguous, broadcast, and scalar cases that reach the changed path. For matmul, check matrix axes separately from batch axes and include rank-one inputs if the shared dispatch changes.
- For autograd changes, check repeated operands, shared branches, temporary lifetimes, and gradient shape. Preserve one-shot graph consumption, the all-ones root seed, and explicit gradient reset between training steps unless the task changes those contracts.
- When removing copies, distinguish `Tensor` aliases from owning `TensorMeta` snapshots. Check whether a derivative depends on values that must survive until backward.
- For example-loop changes, inspect retained values and output as well as graph lifetimes. Run plotting demos in separate directories using the [development guide](../../../docs/development.md).

Use focused numerical or lifetime checks with expected outcomes. Add a regression when existing checks miss the failure. Before handing off a development change, run one [rash-opz](../rash-opz/SKILL.md) pass on the affected paths and record the evidence. Use [rash-doc-sync](../rash-doc-sync/SKILL.md) when the change affects documented behavior, examples, or diagrams.
