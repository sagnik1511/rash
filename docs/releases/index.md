# Releases

[Documentation](../index.md) · [Release verification](../development.md#release-verification)

RASH uses four-part release identifiers. The historical records start at `0.0.0.0` and cover the source snapshots on `main` in order. A merge record includes the branch commits it brought into `main`. Generated GitHub Pages commits are linked under their corresponding source records.

Historical versions were assigned from Git history. Their status refers to the source commit. Runtime verification is recorded where there is evidence. Git tags and publishing status are tracked separately.

| Version | Status | Date | Source snapshot | Scope |
| --- | --- | --- | --- | --- |
| [0.0.0.0](0.0.0.0.md) | Committed | 2025-01-27 | [`c0844af`](https://github.com/sagnik1511/rash/commit/c0844af13b14c0b38942c80b161086239bb83a9b) | Standalone scalar tensor prototype |
| [0.0.0.1](0.0.0.1.md) | Committed | 2025-02-01 | [`f692922`](https://github.com/sagnik1511/rash/commit/f6929222c09904610447bbe50230cf981df9ca6e) | Header-based scalar arithmetic |
| [0.0.0.2](0.0.0.2.md) | Committed | 2025-02-01 | [`f3c50ba`](https://github.com/sagnik1511/rash/commit/f3c50baabce7fea2e64cc2149b7b70f5875b9c5c) | Switch to the header implementation |
| [0.0.0.3](0.0.0.3.md) | Committed | 2025-02-01 | [`b3960aa`](https://github.com/sagnik1511/rash/commit/b3960aafad1c6e343081b2738806c39a47b9c6ba) | Scalar optimization example |
| [0.0.0.4](0.0.0.4.md) | Committed | 2025-03-02 | [`1065a61`](https://github.com/sagnik1511/rash/commit/1065a61449e0d000843454ef7b64a75d4037d64e) | N-dimensional tensors and matrix multiplication |
| [0.0.0.5](0.0.0.5.md) | Committed | 2025-03-14 | [`ad89ea1`](https://github.com/sagnik1511/rash/commit/ad89ea1c3c0cedb657464a8787c672d5f91f841b) | Shared tensor handles and reductions |
| [0.0.0.6](0.0.0.6.md) | Committed | 2025-04-17 | [`f7936f8`](https://github.com/sagnik1511/rash/commit/f7936f8267bdfe4e175d1bbcb9358e9335aa37b0) | ReLU and the first ANN example |
| [0.0.0.7](0.0.0.7.md) | Committed | 2025-04-17 | [`e82c1ee`](https://github.com/sagnik1511/rash/commit/e82c1eeea504ee3afcb96452b5a96030c3fabcab) | Doxygen and the GitHub Pages workflow |
| [0.0.0.8](0.0.0.8.md) | Committed | 2025-04-17 | [`c51cfe0`](https://github.com/sagnik1511/rash/commit/c51cfe07269c99cdea7d669d17d54be870dce14a) | Allow generated documentation output |
| [0.0.0.9](0.0.0.9.md) | Committed | 2025-04-17 | [`6e431ab`](https://github.com/sagnik1511/rash/commit/6e431ab185c75c28daaf336183e8676e5a6cb922) | Publish the repository root |
| [0.0.0.10](0.0.0.10.md) | Committed | 2025-04-17 | [`5297697`](https://github.com/sagnik1511/rash/commit/52976971789cfeef8689a348cf17000366c08ce0) | Restore the documentation publish directory |
| [0.0.0.11](0.0.0.11.md) | Committed | 2026-12-06 | [`6c8ec5e`](https://github.com/sagnik1511/rash/commit/6c8ec5ea6b073397603f1c74c465e8df48470436) | C++17 baseline, C++20 support, autograd and activation updates, and Zensical docs |
| [0.0.0.12](0.0.0.12.md) | Committed | 2026-12-06 | [`b3fdb17`](https://github.com/sagnik1511/rash/commit/b3fdb17901df70f27470b429a55374d342608f7d) | Tensor hot paths, backward scheduling, and in-place gradient updates |
| [0.0.0.13](0.0.0.13.md) | Committed | 2026-12-06 | [`15d2c0a`](https://github.com/sagnik1511/rash/commit/15d2c0af765e2702a4a857244e4768a2d1650471) | SGD, momentum, and Adam |
| [0.0.0.14](0.0.0.14.md) | Committed | 2026-12-06 | [`c9da119`](https://github.com/sagnik1511/rash/commit/c9da119647dfa06a86dd2a91586f5f3d2894bb14) | Fractional powers and differentiable logarithmic and trigonometric math |
| [0.0.0.15](0.0.0.15.md) | Committed | 2026-12-06 | [`1de2a8d`](https://github.com/sagnik1511/rash/commit/1de2a8d018115f93e6da0890d9889ea4c6cf3a75) | Fewer temporary buffers in elementwise backward |
| [0.0.0.16](0.0.0.16.md) | Committed | 2026-12-06 | [`f75620b`](https://github.com/sagnik1511/rash/commit/f75620bad87928534b91a71bacd8eb0ee388fb42) | Shape-first tensor initialization and seedable random modes |
| [0.0.0.17](0.0.0.17.md) | Committed | 2026-12-06 | [`4a7dae1`](https://github.com/sagnik1511/rash/commit/4a7dae1da76219e41843ea8f0468144faf2f1926) | Network and Linear modules with training and inference forward modes |
| [0.0.0.18](0.0.0.18.md) | Pending | — | Working tree | Indexed data loading, file readers, neural-network layers, model checkpoints, losses, metrics, and optional CUDA for dense models |

## Maintain the history

Give each new release a unique `x.x.x.x` identifier and a matching Markdown filename. Add it to this table and the Zensical navigation, and connect the previous and next release links. Keep the entry pending until its implementation commit and date can be verified. Record the actual checks and note any deployment or tag separately.
