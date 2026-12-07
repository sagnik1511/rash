#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>
#include <stdexcept>
#include <vector>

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
#ifdef RASH_ENABLE_CUDA
        if (input.device_idx() >= 0) {
            return device_detail::unary(input, layout.shape(split), "attention heads", [&](auto& output, bool) {
                device_detail::cuda::reorderHeads(input.impl->deviceData(), output, layout.length,
                                                  layout.heads, layout.width, split);
            }, [layout, split](const TensorImpl&, const auto& incoming, auto& dx) {
                device_detail::cuda::reorderHeads(incoming, dx, layout.length, layout.heads, layout.width, !split);
            });
        }
#endif
        Tensor result(layout.reorder(input.impl->hostData(), split),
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

    Tensor probabilities(const Tensor& query, const Tensor& key, int queries, int keys) const {
        auto shape = query.shape();
        shape.back() = keys;
        TensorMeta values(std::move(shape));
        const int width = headSize_;
        const double scale = 1.0 / std::sqrt(width);
        const bool causal = causal_;
        const auto scoreSize = static_cast<std::size_t>(queries) * keys;
        const auto planes = values.rawData.size() / scoreSize;
        const auto querySize = static_cast<std::size_t>(queries) * width;
        const auto keySize = static_cast<std::size_t>(keys) * width;
        const auto* q = query.impl->hostData().rawData.data();
        const auto* k = key.impl->hostData().rawData.data();

        for (std::size_t plane = 0; plane < planes; ++plane) {
            auto* scores = values.rawData.data() + plane * scoreSize;
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, queries, keys, width,
                        scale, q + plane * querySize, width, k + plane * keySize, width, 0.0, scores, keys);
            for (int row = 0; row < queries; ++row) {
                auto* start = scores + static_cast<std::size_t>(row) * keys;
                const int count = causal ? row + 1 : keys;
                const double maximum = *std::max_element(start, start + count);
                double sum = 0.0;
                for (int col = 0; col < count; ++col) {
                    start[col] = std::exp(start[col] - maximum);
                    sum += start[col];
                }
                for (int col = 0; col < count; ++col) start[col] /= sum;
                std::fill(start + count, start + keys, 0.0);
            }
        }

        Tensor output(std::move(values), detail::recordOperation(query.impl->requiresGrad || key.impl->requiresGrad),
                      "attention probabilities");
        if (output.impl->requiresGrad) {
            output.impl->prev = {query.impl, key.impl};
            output.impl->_backward = [queries, keys, width, scale, causal, planes, scoreSize, querySize, keySize](
                                         const TensorImpl& node, const TensorMeta& incoming) {
                const auto& q = node.prev[0];
                const auto& k = node.prev[1];
                TensorMeta dq, dk;
                if (q->requiresGrad) dq = TensorMeta(q->hostData().shape());
                if (k->requiresGrad) dk = TensorMeta(k->hostData().shape());
                std::vector<double> ds(planes == 0 ? 0 : scoreSize);
                for (std::size_t plane = 0; plane < planes; ++plane) {
                    for (int row = 0; row < queries; ++row) {
                        const auto start = static_cast<std::size_t>(row) * keys;
                        const auto* probability = node.hostData().rawData.data() + plane * scoreSize + start;
                        const auto* gradient = incoming.rawData.data() + plane * scoreSize + start;
                        const int count = causal ? row + 1 : keys;
                        double weighted = 0.0;
                        for (int col = 0; col < count; ++col) weighted += gradient[col] * probability[col];
                        for (int col = 0; col < count; ++col) {
                            ds[start + col] = probability[col] * (gradient[col] - weighted);
                        }
                    }
                    if (q->requiresGrad) {
                        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, queries, width, keys,
                                    scale, ds.data(), keys, k->hostData().rawData.data() + plane * keySize, width,
                                    0.0, dq.rawData.data() + plane * querySize, width);
                    }
                    if (k->requiresGrad) {
                        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, keys, width, queries,
                                    scale, ds.data(), keys, q->hostData().rawData.data() + plane * querySize, width,
                                    0.0, dk.rawData.data() + plane * keySize, width);
                    }
                }
                if (q->requiresGrad) q->accumulateGrad(std::move(dq));
                if (k->requiresGrad) k->accumulateGrad(std::move(dk));
            };
        }
        return output;
    }

#ifdef RASH_ENABLE_CUDA
    Tensor deviceContext(const Tensor& q, const Tensor& k, const Tensor& v, int queries, int keys) const {
        namespace cuda = device_detail::cuda;
        const int width = headSize_;
        const int planes = q.size(0) * heads_;
        auto scoreShape = q.shape();
        scoreShape.back() = keys;
        const auto count = TensorImpl::checkedElements(scoreShape);
        const bool causal = causal_;
        const double scale = 1.0 / std::sqrt(width);
        auto scores = std::make_shared<cuda::Buffer>(q.device_idx(), count);
        return device_detail::layer(q.shape(), q.device_idx(), "attention context",
                                    {q.impl, k.impl, v.impl}, [&](auto& context, bool) {
            cuda::batchedMatmul(q.impl->deviceData(), k.impl->deviceData(), *scores,
                                planes, queries, width, keys, false, true, scale);
            cuda::softmax(*scores, *scores, keys, 1, causal);
            cuda::batchedMatmul(*scores, v.impl->deviceData(), context, planes, queries, keys, width);
        }, [scores, planes, queries, keys, width, scale, causal](const TensorImpl& node, const auto& incoming) {
            const auto& p = node.prev;
            device_detail::Gradients gradients(p);
            if (auto* dv = gradients[2]) {
                cuda::batchedMatmul(*scores, incoming, *dv, planes, keys, queries, width, true);
            }
            if (gradients[0] || gradients[1]) {
                cuda::Buffer ds(incoming.device(), scores->size());
                cuda::batchedMatmul(incoming, p[2]->deviceData(), ds, planes, queries, width, keys, false, true);
                cuda::softmaxBackward(*scores, ds, ds, keys, 1, causal);
                if (auto* dq = gradients[0]) {
                    cuda::batchedMatmul(ds, p[1]->deviceData(), *dq, planes, queries, keys, width, false, false, scale);
                }
                if (auto* dk = gradients[1]) {
                    cuda::batchedMatmul(ds, p[0]->deviceData(), *dk, planes, keys, queries, width, true, false, scale);
                }
            }
            gradients.accumulate();
        });
    }
#endif

    void validate(const Tensor& input) const {
        const auto& data = *input.impl;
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

#ifdef RASH_ENABLE_CUDA
        device_detail::requireDevice(query.device_idx(), {&key, &value});
#endif
        const int batch = query.size(0);
        const int queries = query.size(1);
        const int keys = key.size(1);
        if (key.size(0) != batch || value.size(0) != batch ||
            value.size(1) != keys || (causal_ && queries != keys)) {
            throw std::invalid_argument("Attention batch or sequence dimensions do not match");
        }

        const HeadLayout queryLayout{batch, queries, heads_, headSize_};
        const HeadLayout keyLayout{batch, keys, heads_, headSize_};
        auto q = query_(query, train);
        auto k = key_(key, train);
        auto v = value_(value, train);
        if (heads_ != 1) {
            q = reorderHeads(q, queryLayout, true);
            k = reorderHeads(k, keyLayout, true);
            v = reorderHeads(v, keyLayout, true);
        }
        auto context =
#ifdef RASH_ENABLE_CUDA
            q.device_idx() >= 0 ? deviceContext(q, k, v, queries, keys) :
#endif
            Tensor::matmul(probabilities(q, k, queries, keys), v);
        return output_(heads_ == 1 ? context : reorderHeads(context, queryLayout, false), train);
    }
};

}  // namespace rash::nn
