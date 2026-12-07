#pragma once

#include <cmath>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "../network.hpp"

namespace rash::nn::normalization_detail {

class Normalization : public Network {
   public:
    Tensor weight() const { return weight_.value(); }
    Tensor bias() const { return bias_.value(); }

   protected:
    struct Layout {
        std::size_t width;
        std::size_t span;
        std::size_t parameters;

        std::size_t parameter(std::size_t i) const { return (i / span) % parameters; }
    };

    Normalization(double epsilon, bool affine, const std::vector<int>& parameterShape)
        : epsilon_(epsilon) {
        if (!(epsilon > 0.0) || !std::isfinite(epsilon)) {
            throw std::invalid_argument("Normalization epsilon must be positive and finite");
        }
        if (affine) {
            weight_.emplace(parameterShape, true);
            bias_.emplace(parameterShape, true);
            weight_->impl->hostData().updateAll(1.0);
            registerParameter("weight", *weight_);
            registerParameter("bias", *bias_);
        }
    }

    Tensor normalize(const Tensor& input, Layout layout, const char* tag) const {
        const bool affine = weight_.has_value();
#ifdef RASH_ENABLE_CUDA
        device_detail::requireDevice(input.device_idx(), {affine ? &*weight_ : nullptr, affine ? &*bias_ : nullptr});
        if (input.device_idx() >= 0) {
            const device_detail::cuda::Normalization geometry{input.impl->elements() / layout.width, layout.width,
                                                              layout.span, layout.parameters, false};
            auto statistics = std::make_shared<device_detail::cuda::Buffer>();
            device_detail::Parents parents{input.impl};
            if (affine) {
                parents.push_back(weight_->impl);
                parents.push_back(bias_->impl);
            }
            return device_detail::layer(input.shape(), input.device_idx(), tag, std::move(parents),
                                        [&](auto& output, bool track) {
                if (track) *statistics = device_detail::cuda::Buffer(output.device(), 2 * geometry.groups);
                device_detail::cuda::normalize(input.impl->deviceData(), device_detail::values(affine ? &*weight_ : nullptr),
                                               device_detail::values(affine ? &*bias_ : nullptr), output, *statistics,
                                               nullptr, nullptr, geometry, epsilon_, 0.0, true);
            }, [geometry, affine, statistics](const TensorImpl& node, const auto& incoming) {
                device_detail::Gradients gradients(node.prev);
                device_detail::cuda::normalizeBackward(node.prev[0]->deviceData(),
                    affine ? &node.prev[1]->deviceData() : nullptr, incoming, *statistics,
                    gradients[0], gradients[1], gradients[2], geometry, true);
                gradients.accumulate();
            });
        }
#endif
        const auto& data = input.impl->hostData();
        const bool track = detail::recordOperation(input.impl->requiresGrad ||
                          (affine && (weight_->impl->requiresGrad || bias_->impl->requiresGrad)));
        TensorMeta values(data.shape());
        const auto blocks = data.rawData.size() / layout.width;
        std::vector<double> means(track ? blocks : 0);
        std::vector<double> inverseStd(track ? blocks : 0);
        for (std::size_t block = 0; block < blocks; ++block) {
            const auto start = block * layout.width;
            const auto end = start + layout.width;
            double mean = 0.0;
            for (auto i = start; i < end; ++i) mean += data.rawData[i];
            mean /= layout.width;
            double variance = 0.0;
            for (auto i = start; i < end; ++i) {
                const double centered = data.rawData[i] - mean;
                variance += centered * centered;
            }
            const double invStd = 1.0 / std::sqrt(variance / layout.width + epsilon_);
            if (track) {
                means[block] = mean;
                inverseStd[block] = invStd;
            }
            if (affine && layout.span > 1) {
                auto parameter = layout.parameter(start);
                for (auto first = start; first < end; first += layout.span, ++parameter) {
                    const double scale = weight_->impl->hostData().rawData[parameter];
                    const double offset = bias_->impl->hostData().rawData[parameter];
                    for (auto i = first; i < first + layout.span; ++i) {
                        values.rawData[i] = (data.rawData[i] - mean) * invStd * scale + offset;
                    }
                }
            } else {
                for (auto i = start; i < end; ++i) {
                    const double normalized = (data.rawData[i] - mean) * invStd;
                    values.rawData[i] = affine ? normalized * weight_->impl->hostData().rawData[layout.parameter(i)] +
                                                               bias_->impl->hostData().rawData[layout.parameter(i)]
                                               : normalized;
                }
            }
        }

        Tensor output(std::move(values), track, tag);
        if (track) {
            output.impl->prev = {input.impl};
            if (affine) {
                output.impl->prev.push_back(weight_->impl);
                output.impl->prev.push_back(bias_->impl);
            }
            output.impl->_backward = [layout, affine, means = std::move(means), inverseStd = std::move(inverseStd)](
                                         const TensorImpl& node, const TensorMeta& incoming) {
                const auto& input = node.prev[0];
                const auto* weight = affine ? node.prev[1].get() : nullptr;
                const auto* bias = affine ? node.prev[2].get() : nullptr;
                const bool inputGrad = input->requiresGrad;
                const bool weightGrad = affine && weight->requiresGrad;
                const bool biasGrad = affine && bias->requiresGrad;
                TensorMeta dx, dw, db;
                if (inputGrad) dx = TensorMeta(input->hostData().shape());
                if (weightGrad) dw = TensorMeta(weight->hostData().shape());
                if (biasGrad) db = TensorMeta(bias->hostData().shape());

                const auto& data = input->hostData().rawData;
                for (std::size_t block = 0; block < means.size(); ++block) {
                    const auto start = block * layout.width;
                    const auto end = start + layout.width;
                    const double mean = means[block];
                    const double invStd = inverseStd[block];
                    double sum = 0.0;
                    double projected = 0.0;
                    for (auto i = start; i < end; ++i) {
                        const auto parameter = layout.parameter(i);
                        const double gradient = incoming.rawData[i];
                        const double normalized = (data[i] - mean) * invStd;
                        if (weightGrad) dw.rawData[parameter] += gradient * normalized;
                        if (biasGrad) db.rawData[parameter] += gradient;
                        if (inputGrad) {
                            const double scaled = affine ? gradient * weight->hostData().rawData[parameter] : gradient;
                            sum += scaled;
                            projected += scaled * normalized;
                        }
                    }
                    if (inputGrad) {
                        sum /= layout.width;
                        projected /= layout.width;
                        for (auto i = start; i < end; ++i) {
                            const double gradient = incoming.rawData[i];
                            const auto parameter = layout.parameter(i);
                            const double scaled = affine ? gradient * weight->hostData().rawData[parameter] : gradient;
                            const double normalized = (data[i] - mean) * invStd;
                            dx.rawData[i] = invStd * (scaled - sum - normalized * projected);
                        }
                    }
                }

                if (inputGrad) input->accumulateGrad(std::move(dx));
                if (weightGrad) node.prev[1]->accumulateGrad(std::move(dw));
                if (biasGrad) node.prev[2]->accumulateGrad(std::move(db));
            };
        }
        return output;
    }

   private:
    double epsilon_;
    std::optional<Tensor> weight_;
    std::optional<Tensor> bias_;
};

}  // namespace rash::nn::normalization_detail
