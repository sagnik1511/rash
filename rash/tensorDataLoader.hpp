#pragma once

#include <type_traits>

#include "dataLoader.hpp"
#include "tensor.hpp"

namespace rash {

/// Read same-shaped samples into one row-major tensor per batch.
template <typename Item>
class TensorDataLoaderFor : private DataLoader<Item> {
    static_assert(std::is_same_v<Item, TensorMeta> || std::is_same_v<Item, Tensor>,
                  "TensorDataLoaderFor requires TensorMeta or Tensor samples");
    using Reader = DataLoader<Item>;

   public:
    using Reader::Reader;
    using Reader::reset;
    using typename Reader::Sample;
    using Reader::setBatchSize;

    /// Stack samples on a new leading axis. At EOF the shape is {0}.
    Tensor next() {
        TensorMeta storage;
        std::size_t sampleSize = 0;
        int count = 0;
        constexpr auto limit = static_cast<std::size_t>((std::numeric_limits<int>::max)());
        constexpr auto reserveLimit = 16 * 1024 * 1024 / sizeof(double);
        auto batch = this->collectItems(
            [&](Sample&& sample, std::size_t requested) {
                const auto& data = sampleData(sample);
                if (static_cast<std::size_t>(count) == limit || data.rawData.size() > limit - storage.rawData.size()) {
                    throw std::length_error("TensorDataLoader batch exceeds the range of int indexing");
                }
                if (count == 0) {
                    sampleSize = data.rawData.size();
                    if constexpr (std::is_same_v<Sample, TensorMeta>) {
                        storage = std::move(sample);
                    } else {
                        storage = data;
                    }
                } else {
                    if (!storage.hasSameShape(data) || data.rawData.size() != sampleSize) {
                        throw std::invalid_argument("TensorDataLoader samples must have the same shape in a batch");
                    }
                    // Reserve only after a second sample arrives. Limit speculative space for
                    // partial batches while avoiding repeated growth for ordinary batch sizes.
                    if (count == 1 && sampleSize != 0) {
                        const auto anticipated = std::min(requested, reserveLimit / sampleSize) * sampleSize;
                        if (anticipated > sampleSize * 2) storage.rawData.reserve(anticipated);
                    }
                    storage.rawData.insert(storage.rawData.end(), data.rawData.begin(), data.rawData.end());
                }
                ++count;
            },
            [&] {
                auto shape = storage.shape();
                shape.insert(shape.begin(), count);
                return Tensor(std::move(storage.rawData), std::move(shape), false, "");
            });
        if (batch) return *batch;
        return Tensor(std::vector<int>{0});
    }

   protected:
    using Reader::fetch_item;

   private:
    static const TensorMeta& sampleData(const TensorMeta& data) { return data; }

    static const TensorMeta& sampleData(const Tensor& tensor) {
        if (!tensor.impl) throw std::invalid_argument("TensorDataLoader requires an initialized tensor sample");
        return tensor.impl->hostData();
    }
};

/// A tensor batch loader whose fetch_item returns TensorMeta samples.
class TensorDataLoader : public TensorDataLoaderFor<TensorMeta> {
   public:
    using TensorDataLoaderFor<TensorMeta>::TensorDataLoaderFor;
};

}  // namespace rash
