// make tests/dataLoaderTests.cpp
#include <cstddef>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

#include "../rash/dataLoader.hpp"
#include "../rash/tensorDataLoader.hpp"
#include "testSupport.hpp"

namespace {

using rash_test::expectError;
using rash_test::require;

class CustomLoader final : public rash::DataLoader<int> {
   public:
    explicit CustomLoader(std::ptrdiff_t batchSize) : DataLoader(batchSize) {}

    std::vector<int> reads;

   private:
    std::optional<int> fetch_item(int index) override {
        reads.push_back(index);
        if (index >= 5) return std::nullopt;
        return index + 10;
    }
};

void developerDefinedReader() {
    auto loader = std::make_unique<CustomLoader>(2);
    rash::DataLoader<int>& reader = *loader;
    require(loader->reads.empty(), "Construction called the overridden reader");
    require(reader.next() == std::vector<int>{10, 11}, "Subclass returned the wrong first batch");
    reader.setBatchSize(4);
    require(reader.next() == std::vector<int>{12, 13, 14}, "Subclass lost its partial final batch");
    require(!reader.next() && !reader.next(), "Subclass accepted reads after EOF");
    require(loader->reads == std::vector<int>{0, 1, 2, 3, 4, 5}, "Subclass received incorrect indices");

    reader.reset();
    require(reader.next() == std::vector<int>{10, 11, 12, 13}, "Subclass reset did not rewind the index");
}

void orderedBatchesAndEpochReset() {
    std::vector<std::size_t> reads;
    rash::DataLoader loader(5, 2, [&](std::size_t index) {
        reads.push_back(index);
        return index;
    });

    require(reads.empty(), "Construction fetched data");
    require(loader.next() == std::vector<std::size_t>{0, 1}, "Incorrect first batch");
    require(reads == std::vector<std::size_t>{0, 1}, "First batch fetched extra samples");
    require(loader.next() == std::vector<std::size_t>{2, 3}, "Incorrect second batch");
    require(loader.next() == std::vector<std::size_t>{4}, "Final batch lost its partial sample");
    require(!loader.next() && !loader.next(), "Expected end of dataset");
    require(reads == std::vector<std::size_t>{0, 1, 2, 3, 4}, "Read beyond the end");

    loader.reset();
    require(loader.next() == std::vector<std::size_t>{0, 1}, "Reset did not restart the epoch");
    loader.setBatchSize(4);
    require(loader.next() == std::vector<std::size_t>{2, 3, 4}, "Resizing skipped or duplicated a sample");
    require(!loader.next(), "Expected end of dataset after resizing");
}

void readerSignalsEnd() {
    std::vector<std::size_t> reads;
    rash::DataLoader loader(2, [&](std::size_t index) -> std::optional<std::size_t> {
        reads.push_back(index);
        if (index == 5) return std::nullopt;
        return index;
    });

    require(reads.empty(), "Construction fetched from the reader");
    require(loader.next() == std::vector<std::size_t>{0, 1}, "Incorrect first reader batch");
    require(reads == std::vector<std::size_t>{0, 1}, "Reader was probed ahead of the batch");
    loader.setBatchSize(4);
    require(loader.next() == std::vector<std::size_t>{2, 3, 4}, "EOF discarded the last partial batch");
    require(!loader.next() && !loader.next(), "Reader returned samples after EOF");
    require(reads == std::vector<std::size_t>{0, 1, 2, 3, 4, 5}, "Reader was called again after EOF");

    loader.reset();
    require(loader.next() == std::vector<std::size_t>{0, 1, 2, 3}, "Reset did not rewind the reader index");
}

void readerEmptyAndExactBatch() {
    unsigned probes = 0;
    rash::DataLoader empty(2, [&](std::size_t) -> std::optional<int> {
        ++probes;
        return std::nullopt;
    });
    require(!empty.next() && !empty.next() && probes == 1, "Empty reader was not exhausted after one probe");

    rash::DataLoader exact(2, [](std::size_t index) -> std::optional<int> {
        if (index >= 2) return std::nullopt;
        return static_cast<int>(index);
    });
    require(exact.next() == std::vector<int>{0, 1}, "Exact reader batch was incomplete");
    require(!exact.next(), "Expected EOF after the exact reader batch");
}

void readerFailureDoesNotAdvance() {
    bool fail = true;
    rash::DataLoader loader(2, [&](std::size_t index) -> std::optional<std::unique_ptr<int>> {
        if (index == 2) return std::nullopt;
        if (fail && index == 1) throw std::runtime_error("read failed");
        return std::make_unique<int>(static_cast<int>(index));
    });
    expectError<std::runtime_error>([&] { loader.next(); }, "Reader error was treated as EOF");
    fail = false;
    auto batch = loader.next();
    require(batch && batch->size() == 2 && *batch->front() == 0 && *batch->back() == 1,
            "Reader retry advanced its index or lost a move-only sample");
    require(!loader.next(), "Expected EOF after the retried batch");
}

void boundsAndInvalidSizes() {
    const auto fetch = [](std::size_t index) { return index; };
    rash::DataLoader empty(0, 2, fetch);
    require(!empty.next(), "Empty dataset produced a batch");
    rash::DataLoader oversizedBatch(2, 20, fetch);
    require(oversizedBatch.next() == std::vector<std::size_t>{0, 1}, "Oversized batch read past the end");
    require(!oversizedBatch.next(), "Oversized batch left unread samples");

    expectError<std::invalid_argument>([&] { rash::DataLoader invalid(5, 0, fetch); }, "Accepted size zero");
    expectError<std::invalid_argument>([&] { rash::DataLoader invalid(5, -1, fetch); }, "Accepted a negative size");

    rash::DataLoader huge(std::numeric_limits<std::size_t>::max(), 2, fetch);
    expectError<std::invalid_argument>([&] { huge.setBatchSize(-1); }, "Accepted an invalid batch size change");
    require(huge.next() == std::vector<std::size_t>{0, 1}, "Huge dataset did not preserve its batch size");
}

void failedFetchKeepsBatchPosition() {
    bool fail = true;
    rash::DataLoader loader(4, 2, [&](std::size_t index) {
        if (fail && index == 1) throw std::runtime_error("sample unavailable");
        return index;
    });
    expectError<std::runtime_error>([&] { loader.next(); }, "Fetch error did not reach the caller");
    fail = false;
    require(loader.next() == std::vector<std::size_t>{0, 1}, "Failed batch advanced the cursor");
    require(loader.next() == std::vector<std::size_t>{2, 3}, "Read the wrong batch after retry");
}

void moveOnlySamplesAndFetch() {
    rash::DataLoader loader(2, 2, [offset = std::make_unique<int>(3)](std::size_t index) {
        return std::make_unique<int>(*offset + static_cast<int>(index));
    });
    auto batch = loader.next();
    require(batch && *(*batch)[0] == 3 && *(*batch)[1] == 4, "Incorrect move-only samples");
    require(!loader.next(), "Expected end after reading move-only samples");
}

class TensorSamples final : public rash::TensorDataLoader {
   public:
    explicit TensorSamples(std::ptrdiff_t batchSize) : TensorDataLoader(batchSize) {}

    bool mismatched = false;
    std::vector<int> reads;

   private:
    std::optional<Sample> fetch_item(int index) override {
        reads.push_back(index);
        if (index >= 3) return std::nullopt;
        const double base = index * 10;
        std::vector<double> pixels{base, base + 1, base + 2, base + 3, base + 4, base + 5};
        return Sample(std::move(pixels), mismatched && index == 1 ? std::vector<int>{3, 2, 1}
                                                                  : std::vector<int>{3, 1, 2});
    }
};

void tensorBatches() {
    TensorSamples loader(2);
    rash::Tensor first = loader.next();
    require(first.shape() == std::vector<int>{2, 3, 1, 2}, "Wrong NCHW batch shape");
    require(!first.impl->requiresGrad, "Data batch should not require gradients");
    require(first.fetchData().rawData == std::vector<double>{0, 1, 2, 3, 4, 5, 10, 11, 12, 13, 14, 15},
            "Tensor batch did not preserve row-major sample order");
    require(loader.reads == std::vector<int>{0, 1}, "Tensor loader read ahead");
    auto tail = loader.next();
    require(tail.shape() == std::vector<int>{1, 3, 1, 2}, "Partial tensor batch lost its leading axis");
    require(tail.fetchData().rawData == std::vector<double>{20, 21, 22, 23, 24, 25}, "Wrong tail sample");
    const auto eof = loader.next();
    rash_test::expect(eof.fetchData(), {0}, {});
    require(eof.size(0) == 0 && !eof.impl->requiresGrad && loader.next().size(0) == 0 &&
                loader.reads == std::vector<int>{0, 1, 2, 3},
            "Expected a zero-row tensor at cached EOF");
    loader.reset();
    loader.setBatchSize(3);
    const auto epoch = loader.next();
    require(epoch.shape() == std::vector<int>{3, 3, 1, 2}, "Tensor loader did not rewind and resize");
}

void tensorBatchShapeRetry() {
    TensorSamples loader(4);
    loader.mismatched = true;
    expectError<std::invalid_argument>([&] { loader.next(); }, "Accepted a different shape with equal sample size");
    loader.mismatched = false;
    auto batch = loader.next();
    require(batch.shape() == std::vector<int>{3, 3, 1, 2}, "Tensor retry used the wrong shape");
    require(loader.reads == std::vector<int>{0, 1, 0, 1, 2, 3}, "Shape mismatch advanced the loader");
}

void batchTensorSamples() {
    class ExistingTensors final : public rash::TensorDataLoaderFor<rash::Tensor> {
       public:
        explicit ExistingTensors(const Sample& tracked) : TensorDataLoaderFor(2), tracked_(tracked) {}

        bool mismatched = false;

       private:
        const Sample& tracked_;

        std::optional<Sample> fetch_item(int index) override {
            if (index >= 3) return std::nullopt;
            if (index != 1) return tracked_;
            return Sample({5, 6}, mismatched ? std::vector<int>{1, 2} : std::vector<int>{2}, false, "sample");
        }
    };

    rash::Tensor leaf({1, 2}, {2}, true, "leaf");
    auto tracked = leaf + leaf;
    ExistingTensors loader(tracked);

    loader.mismatched = true;
    expectError<std::invalid_argument>([&] { loader.next(); }, "Accepted mismatched Tensor sample shapes");
    loader.mismatched = false;

    auto batch = loader.next();
    require(!batch.impl->requiresGrad && batch.impl->prev.empty(), "Tensor samples kept a graph in the batch");
    rash_test::expect(batch.fetchData(), {2, 2}, {2, 4, 5, 6});
    batch.updateData(rash::TensorMeta({0, 0, 0, 0}, {2, 2}));
    rash_test::expect(tracked.fetchData(), {2}, {2, 4});

    const auto tail = loader.next();
    rash_test::expect(tail.fetchData(), {1, 2}, {2, 4});
    require(loader.next().size(0) == 0, "Tensor loader returned samples after EOF");
    tracked.backward();
    rash_test::expect(leaf.fetchGrad(), {2}, {2, 2});
}

void tensorBatchEmptyAxis() {
    class EmptySamples final : public rash::TensorDataLoader {
       public:
        EmptySamples() : TensorDataLoader(3) {}
       private:
        std::optional<Sample> fetch_item(int index) override {
            if (index >= 2) return std::nullopt;
            return Sample(std::vector<int>{0, 2});
        }
    };
    EmptySamples loader;
    auto batch = loader.next();
    require(batch.shape() == std::vector<int>{2, 0, 2}, "Empty sample axes should stack");
    require(batch.fetchData().rawData.empty() && batch.size(0) == 2, "Empty samples lost their batch size");
    require(loader.next().size(0) == 0, "Empty sample batch should reach EOF");
}

}  // namespace

int main() {
    return rash_test::runCases({
        {"developer-defined reader", developerDefinedReader},
        {"ordered batches and epoch reset", orderedBatchesAndEpochReset},
        {"reader signals end without a sample count", readerSignalsEnd},
        {"empty reader and exact batch", readerEmptyAndExactBatch},
        {"reader errors and move-only samples", readerFailureDoesNotAdvance},
        {"bounds and invalid sizes", boundsAndInvalidSizes},
        {"failed fetch keeps batch position", failedFetchKeepsBatchPosition},
        {"move-only samples and fetch", moveOnlySamplesAndFetch},
        {"tensor batches preserve CHW sample order", tensorBatches},
        {"tensor batch shape mismatch keeps position", tensorBatchShapeRetry},
        {"Tensor samples produce detached owning batches", batchTensorSamples},
        {"tensor batches preserve empty axes", tensorBatchEmptyAxis},
    });
}
