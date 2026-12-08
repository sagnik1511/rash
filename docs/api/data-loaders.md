# Data loaders

[API reference](../api.md) · [Quickstart](../quickstart.md)

## DataLoader

Include `rash/dataLoader.hpp` for the loader or `rash/rash.hpp` to use it with tensors. Derive from `rash::DataLoader<Sample>`, pass the batch size to its constructor, and override `std::optional<Sample> fetch_item(int index)`. The index starts at zero. Return `std::nullopt` at EOF. The loader reads only as far as it needs to produce the current batch.

The callable form is also available. `rash::DataLoader(batchSize, fetch)` accepts a callable that returns `std::optional<Sample>` and takes a `std::size_t` index. For a source with a known length, `rash::DataLoader(sampleCount, batchSize, fetch)` accepts a callable that returns a sample directly.

### `DataLoader(sampleCount, batchSize, fetch), DataLoader(batchSize, fetch)`

**Parameters** `batchSize` must be positive. With a known count, `fetch(std::size_t)` returns one sample. With an unknown count, it returns `std::optional<Sample>`. A subclass can instead pass the batch size and override `fetch_item(int index)`.

**Returns** A loader positioned at index zero.

```cpp
rash::DataLoader known(3, 2, [](std::size_t i) { return static_cast<int>(i); });
rash::DataLoader unknown(2, [](std::size_t i) -> std::optional<int> {
    if (i >= 3) return std::nullopt;
    return static_cast<int>(i);
});
```

### `next()`

**Parameters** Takes no arguments.

**Returns** An `std::optional<std::vector<Sample>>` containing the next batch, including the final partial batch. Returns `std::nullopt` at EOF.

```cpp
rash::DataLoader loader(3, 2, [](std::size_t i) { return static_cast<int>(i); });
auto first = loader.next();  // {0, 1}
auto last = loader.next();   // {2}
auto end = loader.next();    // std::nullopt
```

### `reset(), setBatchSize(size)`

**Parameters** `reset()` takes no arguments. `size` must be positive.

**Returns** Both return `void`. Reset rewinds the loader and clears exhaustion. Changing batch size applies at the current position. Rewind a sequential source separately.

```cpp
rash::DataLoader loader(3, 2, [](std::size_t i) { return static_cast<int>(i); });
loader.setBatchSize(1);
auto first = loader.next();  // {0}
loader.reset();
```

### `fetch_item(index)`

**Parameters** `index` is the zero-based integer supplied to an indexed subclass.

**Returns** Return an owning sample in `std::optional<Sample>` or `std::nullopt` at EOF.

```cpp
class Integers final : public rash::DataLoader<int> {
public:
    Integers() : rash::DataLoader<int>(2) {}

    std::optional<int> fetch_item(int index) override {
        if (index >= 3) return std::nullopt;
        return index * 10;
    }
};
```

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

### `TensorDataLoader / TensorDataLoaderFor<Tensor>`

**Parameters** Pass a positive batch size to the base constructor. Override `fetch_item(int index)` and return `std::optional<TensorMeta>` for the first base or `std::optional<Tensor>` for the second.

**Returns** The loader stacks same-shaped samples into a leading batch axis. See the metadata subclass below for the first form.

```cpp
class TensorRows final : public rash::TensorDataLoaderFor<rash::Tensor> {
public:
    TensorRows() : rash::TensorDataLoaderFor<rash::Tensor>(2) {}

    std::optional<rash::Tensor> fetch_item(int index) override {
        if (index >= 3) return std::nullopt;
        return rash::Tensor({2});
    }
};
```

### `next(), reset(), setBatchSize(size)`

**Parameters** `next()` and `reset()` take no arguments. `size` is positive. Use the `Rows` subclass below.

**Returns** `next()` returns a gradient-free tensor with shape `{batch, ...}`, or `{0}` at EOF. The other calls return `void` and rewind or set the future maximum batch size.

```cpp
Rows loader;
loader.setBatchSize(1);
auto batch = loader.next();  // shape {1, 2}
loader.reset();
```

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
