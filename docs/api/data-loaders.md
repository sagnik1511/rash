# Data loaders

[API reference](../api.md) · [Quickstart](../quickstart.md)

## DataLoader

Include `rash/dataLoader.hpp` for the loader or `rash/rash.hpp` to use it with tensors. Derive from `rash::DataLoader<Sample>`, pass the batch size to its constructor, and override `std::optional<Sample> fetch_item(int index)`. The index starts at zero. Return `std::nullopt` at EOF. The loader reads only as far as it needs to produce the current batch.

The callable form is also available. `rash::DataLoader(batchSize, fetch)` accepts a callable that returns `std::optional<Sample>` and takes a `std::size_t` index. For a source with a known length, `rash::DataLoader(sampleCount, batchSize, fetch)` accepts a callable that returns a sample directly.

| Method | Behavior |
| --- | --- |
| `next()` | Returns an `std::optional<std::vector<Sample>>`. It fetches indices in order, includes the final partial batch, and returns `std::nullopt` when exhausted. |
| `reset()` | Rewinds the loader's index to zero and clears its end-of-data state. Rewind a custom sequential stream separately. Indexed file readers handle the return to index zero. |
| `setBatchSize(size)` | Sets a positive size for future batches at the current index. |

`next()` owns only the batch it is building and transfers that batch to the caller. A zero or negative batch size throws `std::invalid_argument`. If fetching throws, the loader keeps the same batch position. The reader should signal actual exhaustion with `std::nullopt` and raise errors separately. A retry fetches that batch again, so callbacks with side effects should account for repeated reads.

See the [batching tutorial](../tutorials/06-batching.md) for converting samples to inputs and targets.

### Fetch from an indexed source

```cpp
rash::DataLoader loader(3, 2, [](std::size_t index) {
    return static_cast<int>(10 + index);
});
const auto first = loader.next();   // {10, 11}
const auto last = loader.next();    // {12}
const auto end = loader.next();     // std::nullopt
```

In this overload, `sampleCount` is the number of valid indices, `batchSize` is the maximum number of samples per call, and `fetch(index)` produces one sample. For an unknown count, return `std::optional<Sample>` from the callable and use the two-argument constructor.

## TensorDataLoader

Include `rash/tensorDataLoader.hpp` or `rash/rash.hpp`. Pass the batch size to the base constructor and choose the base that matches what `fetch_item` returns.

| Dataset produces | Base class | `fetch_item(int index)` return type |
| --- | --- | --- |
| `TensorMeta` samples, such as decoded pixels or audio | `rash::TensorDataLoader` | `std::optional<rash::TensorMeta>` |
| Existing `Tensor` samples | `rash::TensorDataLoaderFor<rash::Tensor>` | `std::optional<rash::Tensor>` |

Return `std::nullopt` from `fetch_item()` when the dataset ends. `next()` returns one owning `Tensor` with gradient tracking disabled. At EOF it returns a tensor of shape `{0}`. Check `batch.size(0) == 0` before passing the batch to `model(batch)`.

The first axis is the number of samples actually read. A nonempty batch can still have an empty sample axis, such as `{2, 0, 2}`. For example, audio samples with shape `{frames, channels}` yield `{batch, frames, channels}`, and images with shape `{channels, height, width}` yield `{batch, channels, height, width}`. Sample shapes must match within a batch. Shape or read errors leave the batch position unchanged. Use `setBatchSize()` and `reset()` as with `DataLoader`.

### Stack metadata samples

```cpp
#include <optional>
#include "rash/tensorDataLoader.hpp"

class Rows : public rash::TensorDataLoader {
public:
    Rows() : rash::TensorDataLoader(2) {}

    std::optional<rash::TensorMeta> fetch_item(int index) override {
        if (index == 3) return std::nullopt;
        return rash::TensorMeta({double(index), 1.0}, {2});
    }
};

int main() {
    Rows rows;
    const auto first = rows.next();  // shape {2, 2}, values {0, 1, 1, 1}
    const auto last = rows.next();   // shape {1, 2}, values {2, 1}
    const auto end = rows.next();    // shape {0}
    return first.size(0) == 2 && last.size(0) == 1 && end.size(0) == 0 ? 0 : 1;
}
```

See the [audio batch example](../tutorials/07-dataset-files.md#batch-audio-as-tensors) for metadata samples and [batch existing tensors](../tutorials/06-batching.md#batch-existing-tensors) for tensor samples.
