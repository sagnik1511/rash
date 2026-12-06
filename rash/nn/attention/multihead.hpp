#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "../activations/activation.hpp"
#include "../linear.hpp"

namespace rash::nn {

/// Multi-head scaled dot-product attention over batch-first sequences.
class MultiheadAttention final : public Network {
   public:
    MultiheadAttention(int features, int heads, bool causal = false)
        : features_(features), heads_(heads), headSize_(checkedHeadSize(features, heads)), causal_(causal),
          query_(addModule<Linear>("query", features, features)),
          key_(addModule<Linear>("key", features, features)),
          value_(addModule<Linear>("value", features, features)),
          output_(addModule<Linear>("output", features, features)) {}

   private:
    struct HeadLayout {
        int batch;
        int length;
        int heads;
        int width;

        std::vector<int> shape(bool split) const {
            if (split) return {batch, heads, length, width};
            return {batch, length, heads * width};
        }

        TensorMeta reorder(const TensorMeta& source, bool split) const {
            TensorMeta result(shape(split));
            for (int item = 0; item < batch; ++item) {
                for (int head = 0; head < heads; ++head) {
                    for (int position = 0; position < length; ++position) {
                        const auto tokens = ((static_cast<std::size_t>(item) * length + position) * heads + head) * width;
                        const auto blocks = ((static_cast<std::size_t>(item) * heads + head) * length + position) * width;
                        std::copy_n(source.rawData.data() + (split ? tokens : blocks), width,
                                    result.rawData.data() + (split ? blocks : tokens));
                    }
                }
            }
            return result;
        }
    };

    int features_;
    int heads_;
    int headSize_;
    bool causal_;
    Linear& query_;
    Linear& key_;
    Linear& value_;
    Linear& output_;

    static int checkedHeadSize(int features, int heads) {
        if (features <= 0 || heads <= 0 || features % heads != 0) {
            throw std::invalid_argument("Attention features must be positive and divisible by the number of heads");
        }
        return features / heads;
    }

    static Tensor reorderHeads(const Tensor& input, HeadLayout layout, bool split) {
        Tensor result(layout.reorder(input.impl->data_, split),
                      detail::recordOperation(input.impl->requiresGrad), "attention heads");
        if (result.impl->requiresGrad) {
            result.impl->prev = {input.impl};
            result.impl->_backward = [layout, split](const TensorImpl& node, const TensorMeta& incoming) {
                const auto& parent = node.prev[0];
                if (parent->requiresGrad) parent->accumulateGrad(layout.reorder(incoming, !split));
            };
        }
        return result;
    }

    void validate(const Tensor& input) const {
        const auto& data = input.impl->data_;
        if (data.ndim() != 3 || data.size(2) != features_ || data.size(1) <= 0) {
            throw std::invalid_argument("Attention expects [batch, tokens, features] with at least one token");
        }
    }

    Tensor forwardImpl(Inputs inputs, bool train) override {
        if (inputs.size() != 1 && inputs.size() != 3) {
            throw std::invalid_argument("Attention expects one input or a query, key and value");
        }
        const auto& query = *inputs.begin();
        const auto& key = inputs.size() == 1 ? query : inputs.begin()[1];
        const auto& value = inputs.size() == 1 ? query : inputs.begin()[2];
        validate(query);
        validate(key);
        validate(value);

        const int batch = query.impl->data_.size(0);
        const int queries = query.impl->data_.size(1);
        const int keys = key.impl->data_.size(1);
        if (key.impl->data_.size(0) != batch || value.impl->data_.size(0) != batch ||
            value.impl->data_.size(1) != keys || (causal_ && queries != keys)) {
            throw std::invalid_argument("Attention batch or sequence dimensions do not match");
        }

        const HeadLayout queryLayout{batch, queries, heads_, headSize_};
        const HeadLayout keyLayout{batch, keys, heads_, headSize_};
        auto q = query_(query, train);
        auto k = key_(key, train);
        auto v = value_(value, train);
        if (heads_ == 1) {
            k = k.permute({0, 2, 1});
        } else {
            q = reorderHeads(q, queryLayout, true);
            k = reorderHeads(k, keyLayout, true).permute({0, 1, 3, 2});
            v = reorderHeads(v, keyLayout, true);
        }
        auto scores = Tensor::matmul(q, k) * Tensor(1.0 / std::sqrt(headSize_), false, "attention scale");
        if (causal_) {
            TensorMeta mask({queries, keys});
            for (int row = 0; row < queries; ++row) {
                auto* start = mask.rawData.data() + static_cast<std::size_t>(row) * keys;
                std::fill(start + row + 1, start + keys, -std::numeric_limits<double>::infinity());
            }
            scores = scores + Tensor(std::move(mask), false, "causal mask");
        }
        auto context = Tensor::matmul(Softmax{}(scores), v);
        return output_(heads_ == 1 ? context : reorderHeads(context, queryLayout, false), train);
    }
};

}  // namespace rash::nn
