#pragma once

#include <cstdint>
#include <optional>
#include <random>
#include <stdexcept>
#include <vector>

#include "../network.hpp"

namespace rash::nn {

/// Inverted element-wise dropout. Evaluation acts as an identity.
class Dropout final : public Network {
   public:
    explicit Dropout(double probability = 0.5) : probability_(probability) {
        if (!(probability >= 0.0 && probability <= 1.0)) {
            throw std::invalid_argument("Dropout probability must be in [0, 1]");
        }
    }

    Dropout(double probability, std::mt19937::result_type seed) : Dropout(probability) {
        engine_.emplace(seed);
    }

   private:
    double probability_;
    std::optional<std::mt19937> engine_;

    Tensor forwardImpl(const Tensor& input, bool train) override {
        if (!train || probability_ == 0.0) return input;

        const auto& parent = input.impl;
        if (parent->ndim() == 0) throw std::invalid_argument("Dropout requires an initialized tensor");
#ifdef RASH_ENABLE_CUDA
        if (input.device_idx() >= 0) {
            const double probability = probability_;
            const double scale = probability == 1.0 ? 0.0 : 1.0 / (1.0 - probability);
            unsigned long long seed = 0;
            if (scale != 0.0 && parent->elements() != 0) {
                auto& engine = engine_ ? *engine_ : detail::defaultRandomEngine();
                const auto upper = static_cast<unsigned long long>(engine()) << 32;
                seed = upper | engine();
            }
            return device_detail::unary(input, input.shape(), "dropout", [&](auto& output, bool) {
                device_detail::cuda::dropout(parent->deviceData(), output, seed, probability, scale);
            }, [seed, probability, scale](const TensorImpl&, const auto& incoming, auto& dx) {
                device_detail::cuda::dropout(incoming, dx, seed, probability, scale);
            });
        }
#endif
        const bool track = detail::recordOperation(parent->requiresGrad);
        TensorMeta values(parent->hostData().shape());
        const double scale = probability_ == 1.0 ? 0.0 : 1.0 / (1.0 - probability_);
        std::vector<std::uint8_t> mask;
        if (scale != 0.0) {
            if (track) mask.resize(values.rawData.size());
            auto& engine = engine_ ? *engine_ : detail::defaultRandomEngine();
            std::bernoulli_distribution keep(1.0 - probability_);
            for (std::size_t i = 0; i < values.rawData.size(); ++i) {
                const bool retained = keep(engine);
                if (retained) values.rawData[i] = parent->hostData().rawData[i] * scale;
                if (track) mask[i] = retained;
            }
        }

        Tensor result(std::move(values), track, "dropout");
        if (track) {
            result.impl->prev = {parent};
            result.impl->_backward = [mask = std::move(mask), scale](const TensorImpl& node,
                                                                 const TensorMeta& incoming) {
                TensorMeta gradient(incoming.shape());
                for (std::size_t i = 0; i < mask.size(); ++i) {
                    if (mask[i]) gradient.rawData[i] = incoming.rawData[i] * scale;
                }
                const auto& source = node.prev[0];
                if (source->requiresGrad) source->accumulateGrad(std::move(gradient));
            };
        }
        return result;
    }
};

}  // namespace rash::nn
