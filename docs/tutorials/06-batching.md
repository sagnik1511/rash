# Train in batches

[Tutorials](index.md) · [Previous lesson](05-tensor-math.md)

A `DataLoader` reads one batch at a time by calling the subclass's `fetch_item(int index)`. This example reads one row per call from a text stream. The loader discovers the dataset length when the reader reaches the end of the stream. Use [TensorDataLoader](../api/data-loaders.md#tensordataloader) when `next()` should return a single stacked tensor. The [file readers lesson](07-dataset-files.md) shows how to use the same loader with CSV, image, audio, and text files.

## Fit a line with partial batches

The dataset has five samples. With a batch size of two, each epoch processes batches of sizes `2, 2, 1`. Pack each returned batch into tensors for `Linear`, then discard the batch at the end of the loop iteration.

```cpp
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "rash/rash.hpp"

struct Sample {
    double x;
    double y;
};

class TextLoader final : public rash::DataLoader<Sample> {
public:
    TextLoader(std::istream& dataset, std::ptrdiff_t batchSize)
        : DataLoader(batchSize), dataset_(dataset) {}

private:
    std::istream& dataset_;

    std::optional<Sample> fetch_item(int index) override {
        std::string line;
        if (!std::getline(dataset_, line)) {
            if (dataset_.eof() && !dataset_.bad()) return std::nullopt;
            throw std::runtime_error("Could not read the dataset");
        }
        std::istringstream row(line);
        Sample sample{};
        if (!(row >> sample.x >> sample.y)) {
            throw std::runtime_error("Expected a feature and a target at row " + std::to_string(index));
        }
        return sample;
    }
};

int main() {
    const std::ptrdiff_t batch_size = 2;
    std::istringstream dataset("-2 -3\n-1 -1\n0 1\n1 3\n2 5\n");
    TextLoader loader(dataset, batch_size);

    rash::Linear model(1, 1);
    model.weight().updateData(rash::TensorMeta({0}, {1, 1}));
    rash::SGD optimizer(model.parameters(), 0.03);
    model.train();
    for (int epoch = 0; epoch < 200; ++epoch) {
        dataset.clear();
        dataset.seekg(0);
        loader.reset();
        if (epoch == 0) std::cout << "first epoch batches";
        while (auto batch = loader.next()) {
            if (epoch == 0) std::cout << ' ' << batch->size();
            std::vector<double> x, y;
            x.reserve(batch->size());
            y.reserve(batch->size());
            for (const auto& sample : *batch) {
                x.push_back(sample.x);
                y.push_back(sample.y);
            }

            const int count = static_cast<int>(batch->size());
            rash::Tensor inputs(std::move(x), {count, 1}, false, "inputs");
            rash::Tensor targets(std::move(y), {count, 1}, false, "targets");
            optimizer.zeroGrad();
            auto errors = (model(inputs) - targets).pow(2);
            errors.backward();
            optimizer.step();
        }
        if (epoch == 0) std::cout << '\n';
    }

    rash::Tensor input({5}, {1, 1}, false, "test input");
    model.infer();
    const auto prediction = model(input).fetchData();
    std::cout << std::fixed << std::setprecision(4)
              << "prediction at x=5 " << prediction.rawData.front() << '\n';
}
```

### Expected output

```text
first epoch batches 2 2 1
prediction at x=5 11.0000
```

The reader signals end of data with `std::nullopt`. The loader returns any samples already in the current batch, then `next()` returns `std::nullopt` and the loop exits. For the next epoch, the example rewinds both the stream and the loader. Use `setBatchSize()` to change the size of future batches at the current position.

[Build this example](index.md#build-and-run-a-lesson) · [DataLoader API](../api/data-loaders.md#dataloader)

## Batch existing tensors

If your dataset already supplies a `Tensor` per index, use `rash::TensorDataLoaderFor<rash::Tensor>`. If it builds `TensorMeta` instead, use `rash::TensorDataLoader`. Both return a tensor directly, including the final partial batch. When the dataset ends, the tensor has zero rows.

```cpp
#include <iostream>
#include <optional>

#include "rash/nn.hpp"
#include "rash/tensorDataLoader.hpp"

using TensorLoader = rash::TensorDataLoaderFor<rash::Tensor>;

class Features final : public TensorLoader {
public:
    Features() : TensorLoader(2) {}

private:
    std::optional<Sample> fetch_item(int index) override {
        if (index >= 3) return std::nullopt;
        return rash::Tensor({static_cast<double>(index), 1.0}, {2}, false, "features");
    }
};

int main() {
    Features dataset;
    rash::nn::Linear model(2, 1);
    model.infer();
    while (true) {
        const auto batch = dataset.next();
        const int count = batch.size(0);
        if (count == 0) break;
        const auto scores = model(batch);
        std::cout << count << " inputs, " << scores.size(0) << " scores\n";
    }
}
```

```text
2 inputs, 2 scores
1 inputs, 1 scores
```

Each returned tensor owns its batched values and starts with gradient tracking disabled. Trainable model parameters can still receive gradients in a training forward pass.
