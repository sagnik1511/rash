#pragma once

#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "../network.hpp"

namespace rash::nn {

class Embedding final : public Network {
   public:
    Embedding(int vocabularySize, int dimensions, std::optional<int> paddingIndex = std::nullopt)
        : vocabularySize_(vocabularySize), dimensions_(dimensions),
          paddingIndex_(checkedPadding(vocabularySize, dimensions, paddingIndex)),
          weight_({vocabularySize_, dimensions_}, true) {
        weight_.init("normal");
        if (paddingIndex_ >= 0) {
            auto& values = weight_.impl->hostData().rawData;
            std::fill_n(values.begin() + offset(paddingIndex_), dimensions_, 0.0);
        }
        registerParameter("weight", weight_);
    }

    Tensor weight() const { return weight_; }

   private:
    int vocabularySize_;
    int dimensions_;
    int paddingIndex_;
    Tensor weight_;

    static int checkedPadding(int vocabularySize, int dimensions, std::optional<int> paddingIndex) {
        if (vocabularySize <= 0 || dimensions <= 0) {
            throw std::invalid_argument("Embedding vocabulary size and dimensions must be positive");
        }
        if (!paddingIndex) return -1;
        const int index = *paddingIndex < 0 ? *paddingIndex + vocabularySize : *paddingIndex;
        if (index < 0 || index >= vocabularySize) throw std::out_of_range("Embedding padding index is out of range");
        return index;
    }

    std::size_t offset(int index) const { return static_cast<std::size_t>(index) * dimensions_; }

    Tensor forwardImpl(const Tensor& input, bool) override {
        const auto& dimensions = *input.impl;
        if (dimensions.ndim() == 0 && dimensions.elements() == 0) {
            throw std::invalid_argument("Embedding requires an initialized token tensor");
        }
        auto shape = dimensions.shape();
        shape.push_back(dimensions_);
#ifdef RASH_ENABLE_CUDA
        device_detail::requireDevice(input.device_idx(), {&weight_});
        if (input.device_idx() >= 0) {
            auto tokens = std::make_shared<device_detail::cuda::Buffer>();
            return device_detail::layer(std::move(shape), input.device_idx(), "embedding", {weight_.impl},
                                        [&](auto& output, bool track) {
                device_detail::cuda::embedding(input.impl->deviceData(), weight_.impl->deviceData(),
                                               output, vocabularySize_, dimensions_);
                if (track) {
                    *tokens = device_detail::cuda::Buffer(input.device_idx(), dimensions.elements());
                    device_detail::cuda::copy(input.impl->deviceData(), *tokens);
                }
            }, [tokens, width = dimensions_, padding = paddingIndex_](const TensorImpl& node, const auto& incoming) {
                device_detail::Gradients gradients(node.prev);
                if (auto* dw = gradients[0]) device_detail::cuda::embeddingBackward(*tokens, incoming, *dw, width, padding);
                gradients.accumulate();
            });
        }
#endif
        const auto& indices = input.impl->hostData();
        TensorMeta values(std::move(shape));
        const bool track = detail::recordOperation(weight_.impl->requiresGrad);
        std::vector<int> rows(track ? indices.rawData.size() : 0);
        const auto& weights = weight_.impl->hostData().rawData;
        for (std::size_t i = 0; i < indices.rawData.size(); ++i) {
            const double value = indices.rawData[i];
            if (!(value >= 0.0 && value < vocabularySize_) || std::trunc(value) != value) {
                throw std::invalid_argument("Embedding requires integer token indices within its vocabulary");
            }
            const auto index = static_cast<int>(value);
            if (track) rows[i] = index;
            std::copy_n(weights.begin() + offset(index), dimensions_, values.rawData.begin() + i * dimensions_);
        }

        Tensor result(std::move(values), track, "embedding");
        if (track) {
            result.impl->prev = {weight_.impl};
            result.impl->_backward = [rows = std::move(rows), width = dimensions_, padding = paddingIndex_](
                                         const TensorImpl& node, const TensorMeta& incoming) {
                const auto& weight = node.prev[0];
                if (!weight->requiresGrad) return;
                TensorMeta gradient(weight->hostData().shape());
                for (std::size_t i = 0; i < rows.size(); ++i) {
                    if (rows[i] == padding) continue;
                    const auto start = static_cast<std::size_t>(rows[i]) * width;
                    for (int j = 0; j < width; ++j) {
                        gradient.rawData[start + j] += incoming.rawData[i * width + j];
                    }
                }
                weight->accumulateGrad(std::move(gradient));
            };
        }
        return result;
    }
};

}  // namespace rash::nn
