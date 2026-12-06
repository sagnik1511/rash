#pragma once

#include <algorithm>
#include <cstddef>
#include <functional>
#include <limits>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace rash {
namespace detail {

template <typename Result, bool ReadUntilEnd>
struct DataLoaderSample {
    using Type = Result;
};

template <typename Sample>
struct DataLoaderSample<std::optional<Sample>, true> {
    using Type = Sample;
};

template <typename Item>
class DataLoaderCursor {
   public:
    using Sample = Item;
    using Batch = std::vector<Sample>;

    /// Change the batch size for subsequent calls.
    void setBatchSize(std::ptrdiff_t batchSize) { batchSize_ = checkedBatchSize(batchSize); }

   protected:
    static constexpr std::size_t unknownEnd = (std::numeric_limits<std::size_t>::max)();

    DataLoaderCursor(std::size_t endIndex, std::ptrdiff_t batchSize)
        : endIndex_(endIndex), batchSize_(checkedBatchSize(batchSize)) {}

    template <bool ReadUntilEnd, typename Reader, typename Append, typename Finish>
    auto collectBatch(Reader&& fetch, Append&& append, Finish&& finish)
        -> std::optional<std::invoke_result_t<Finish&>> {
        if (nextIndex_ == endIndex_) return std::nullopt;

        const auto count = std::min(batchSize_, endIndex_ - nextIndex_);
        const auto end = nextIndex_ + count;
        auto index = nextIndex_;
        for (; index < end; ++index) {
            if constexpr (ReadUntilEnd) {
                auto&& sample = std::invoke(fetch, std::size_t{index});
                if (!sample) break;
                append(*std::forward<decltype(sample)>(sample), count);
            } else {
                append(std::invoke(fetch, std::size_t{index}), count);
            }
        }
        std::optional<std::invoke_result_t<Finish&>> batch;
        if (index != nextIndex_) batch.emplace(finish());
        if (index != end) endIndex_ = index;
        nextIndex_ = index;
        return batch;
    }

    template <bool ReadUntilEnd, typename Reader>
    std::optional<Batch> readBatch(Reader&& fetch) {
        Batch batch;
        return collectBatch<ReadUntilEnd>(
            std::forward<Reader>(fetch),
            [&](auto&& sample, std::size_t count) {
                if (batch.empty()) batch.reserve(count);
                batch.emplace_back(std::forward<decltype(sample)>(sample));
            },
            [&] { return std::move(batch); });
    }

    template <bool ReadUntilEnd>
    void rewind() {
        nextIndex_ = 0;
        if constexpr (ReadUntilEnd) endIndex_ = unknownEnd;
    }

   private:
    static std::size_t checkedBatchSize(std::ptrdiff_t batchSize) {
        if (batchSize <= 0) throw std::invalid_argument("DataLoader batch size must be positive");
        return static_cast<std::size_t>(batchSize);
    }

    std::size_t endIndex_;
    std::size_t batchSize_;
    std::size_t nextIndex_ = 0;
};

}  // namespace detail

template <typename Source, bool ReadUntilEnd = false, bool Callable = std::is_invocable_v<Source&, std::size_t>>
class DataLoader;

/// A dataset reader defined by a subclass's fetch_item().
template <typename Item, bool ReadUntilEnd>
class DataLoader<Item, ReadUntilEnd, false> : private detail::DataLoaderCursor<Item> {
    using Cursor = detail::DataLoaderCursor<Item>;

   public:
    using typename Cursor::Batch;
    using typename Cursor::Sample;
    using Cursor::setBatchSize;

    explicit DataLoader(std::ptrdiff_t batchSize) : Cursor(Cursor::unknownEnd, batchSize) {}
    virtual ~DataLoader() = default;

    std::optional<Batch> next() {
        return this->template readBatch<true>([this](std::size_t index) { return fetchAt(index); });
    }

    void reset() { this->template rewind<true>(); }

   protected:
    template <typename Append, typename Finish>
    auto collectItems(Append&& append, Finish&& finish) {
        return this->template collectBatch<true>(
            [this](std::size_t index) { return fetchAt(index); },
            std::forward<Append>(append), std::forward<Finish>(finish));
    }

    /// Read one item by zero-based index, or return std::nullopt at EOF.
    virtual std::optional<Sample> fetch_item(int index) = 0;

   private:
    std::optional<Sample> fetchAt(std::size_t index) {
        if (index > static_cast<std::size_t>((std::numeric_limits<int>::max)())) {
            throw std::length_error("DataLoader index exceeds the range of fetch_item(int)");
        }
        return fetch_item(static_cast<int>(index));
    }
};

/// A loader backed by a callable, with either a known count or an EOF signal.
template <typename Fetch, bool ReadUntilEnd>
class DataLoader<Fetch, ReadUntilEnd, true>
    : private detail::DataLoaderCursor<
          typename detail::DataLoaderSample<std::decay_t<std::invoke_result_t<Fetch&, std::size_t>>, ReadUntilEnd>::Type> {
    using FetchResult = std::decay_t<std::invoke_result_t<Fetch&, std::size_t>>;
    using Cursor = detail::DataLoaderCursor<typename detail::DataLoaderSample<FetchResult, ReadUntilEnd>::Type>;

   public:
    using typename Cursor::Batch;
    using typename Cursor::Sample;
    using Cursor::setBatchSize;

    DataLoader(std::size_t sampleCount, std::ptrdiff_t batchSize, Fetch fetch)
        : Cursor(sampleCount, batchSize), fetch_(std::move(fetch)) {
        static_assert(!ReadUntilEnd, "Use the two-argument constructor for an unknown sample count");
    }

    DataLoader(std::ptrdiff_t batchSize, Fetch fetch)
        : Cursor(Cursor::unknownEnd, batchSize), fetch_(std::move(fetch)) {
        static_assert(ReadUntilEnd && std::is_same_v<FetchResult, std::optional<Sample>>,
                      "A reader with an unknown sample count must return std::optional<Sample>");
    }

    std::optional<Batch> next() { return this->template readBatch<ReadUntilEnd>(fetch_); }

    void reset() { this->template rewind<ReadUntilEnd>(); }

   private:
    Fetch fetch_;
};

template <typename Fetch>
DataLoader(std::size_t, std::ptrdiff_t, Fetch) -> DataLoader<Fetch>;

template <typename Fetch>
DataLoader(std::ptrdiff_t, Fetch) -> DataLoader<Fetch, true>;

}  // namespace rash
