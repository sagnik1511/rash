#pragma once

#include "dataLoader.hpp"
#include "tensor.hpp"

namespace rash {

/// Read same-shaped TensorMeta samples into one row-major tensor per batch.
class TensorDataLoader : private DataLoader<TensorMeta> {
    using Reader = DataLoader<TensorMeta>;

   public:
    using Reader::Reader;
    using Reader::reset;
    using Reader::Sample;
    using Reader::setBatchSize;

    /// Stack samples on a new leading axis. The result does not track gradients.
    std::optional<Tensor> next() {
        TensorMeta storage;
        std::size_t sampleSize = 0;
        int count = 0;
        constexpr auto limit = static_cast<std::size_t>((std::numeric_limits<int>::max)());
        constexpr auto reserveLimit = 16 * 1024 * 1024 / sizeof(double);
        return collectItems(
            [&](TensorMeta&& sample, std::size_t requested) {
                if (static_cast<std::size_t>(count) == limit || sample.rawData.size() > limit - storage.rawData.size()) {
                    throw std::length_error("TensorDataLoader batch exceeds the range of int indexing");
                }
                if (count == 0) {
                    sampleSize = sample.rawData.size();
                    storage = std::move(sample);
                } else {
                    if (!storage.hasSameShape(sample) || sample.rawData.size() != sampleSize) {
                        throw std::invalid_argument("TensorDataLoader samples must have the same shape in a batch");
                    }
                    // Reserve only after a second sample arrives. Limit speculative space for
                    // partial batches while avoiding repeated growth for ordinary batch sizes.
                    if (count == 1 && sampleSize != 0) {
                        const auto anticipated = std::min(requested, reserveLimit / sampleSize) * sampleSize;
                        if (anticipated > sampleSize * 2) storage.rawData.reserve(anticipated);
                    }
                    storage.rawData.insert(storage.rawData.end(), sample.rawData.begin(), sample.rawData.end());
                }
                ++count;
            },
            [&] {
                auto shape = storage.shape();
                shape.insert(shape.begin(), count);
                return Tensor(std::move(storage.rawData), std::move(shape), false, "");
            });
    }

   protected:
    using Reader::fetch_item;
};

}  // namespace rash
