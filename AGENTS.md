# Working on RASH

Read [CONTEXT.md](CONTEXT.md) for the source map and invariants. Read [MEMORY.md](MEMORY.md) when working on autograd ownership, long-running tests, or performance.

- Use [rash-dev](.agents/skills/rash-dev/SKILL.md) when implementing or debugging changes to the library or examples.
- Use [rash-doc-sync](.agents/skills/rash-doc-sync/SKILL.md) to reconcile code changes with the API docs, tutorials, diagrams, or release notes.
- Run one [rash-opz](.agents/skills/rash-opz/SKILL.md) pass after each completed development change, before handoff. Scope the pass to the affected paths and record the results in [Performance and memory](docs/performance.md#record-optimization-results).
- Use [rash-review](.agents/skills/rash-review/SKILL.md) when reviewing a diff or auditing correctness, performance, or memory behavior.
- Run the checks relevant to the affected path from [docs/development.md](docs/development.md). Compile each example separately and run plotting demos in separate working directories.

Update the corresponding guide when public behavior, an example command, or an architecture diagram changes.
