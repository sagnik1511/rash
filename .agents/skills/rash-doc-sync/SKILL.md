---
name: rash-doc-sync
description: Synchronize RASH documentation with a C++ code, test, or build change. Use for code-to-doc reviews and updates to the API guide, tutorials, diagrams, compatibility notes, and pending release records.
---

# Sync RASH documentation with code

Read the [project context](../../../CONTEXT.md) and [development guide](../../../docs/development.md). Identify the commit, range, or working-tree changes being documented. For a focused sync, follow the affected code and its linked guides. Broaden the review to the rest of the site when a repository-wide audit is requested.

1. Read the changed source and its tests. Trace public calls through `Tensor`, `TensorMeta`, and the activation header as relevant. Check defaults against CMake, CI, Docker, and example entry points when build or run behavior changes.
2. Update the canonical guide, then check the examples that rely on it. Use the [API reference](../../../docs/api.md) for callable behavior and the [tutorials](../../../docs/tutorials/index.md) for complete beginner programs. Check shapes, gradient seeding and accumulation, graph lifetime, exact CLI arguments, and the C++17 baseline versus C++20 support where applicable.
3. Compare diagram labels and arrows with the actual execution or ownership flow. If a diagram changes, update its SVG. Use a local Graphviz source to regenerate it when available. Keep `.dot` files out of Git. Check the navigation in `zensical.toml` when a page is added, moved, or renamed.
4. Update the [release record](../../../docs/releases/index.md) if the scope of a pending release or its verification changed. Keep version identifiers in four-part form, historical commit facts intact, and local validation distinct from CI, tags, and deployment.

Build the site with `build/docs-venv/bin/zensical build --clean --strict` and check affected links, section anchors, and diagram assets. Compile and run changed complete tutorial snippets using the documented compiler modes and check their outputs. Running a snippet that documents a behavior is useful evidence. A documentation-only edit generally needs no full training run.

For a documentation-only scope, report code defects or ambiguous contracts with the relevant source location and observed result. Summarize the mismatches corrected, which checks ran, and what still needs verification.
