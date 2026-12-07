#pragma once

#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <unordered_set>
#include <vector>

#include "../../tensor.hpp"
#include "state.hpp"

namespace rash {
namespace detail {

inline std::vector<std::shared_ptr<TensorImpl>> optimizerParameters(const Tensor* tensors, std::size_t count) {
    std::vector<std::shared_ptr<TensorImpl>> parameters;
    parameters.reserve(count);
    std::unordered_set<const TensorImpl*> seen;
    for (std::size_t i = 0; i < count; ++i) {
        const auto& tensor = tensors[i];
        if (!tensor.impl || !tensor.impl->requiresGrad) {
            throw std::invalid_argument("Optimizer parameters must track gradients");
        }
        if (seen.insert(tensor.impl.get()).second) parameters.push_back(tensor.impl);
    }
    return parameters;
}

inline double optimizerLearningRate(double learningRate) {
    if (!std::isfinite(learningRate) || learningRate <= 0.0) {
        throw std::invalid_argument("Optimizer learning rate must be finite and positive");
    }
    return learningRate;
}

inline double optimizerDecay(double value, const char* message) {
    if (!std::isfinite(value) || value < 0.0 || value >= 1.0) {
        throw std::invalid_argument(message);
    }
    return value;
}

}  // namespace detail

/// Gradient descent with optional classical momentum.
class SGD {
   public:
    SGD(std::initializer_list<Tensor> parameters, double learningRate = 0.01, double momentum = 0.0)
        : SGD(parameters.begin(), parameters.size(), learningRate, momentum) {}

    SGD(const std::vector<Tensor>& parameters, double learningRate = 0.01, double momentum = 0.0)
        : SGD(parameters.data(), parameters.size(), learningRate, momentum) {}

    void zeroGrad() {
        for (const auto& parameter : parameters_) parameter->zeroGrad();
    }

    /// Apply the stored gradients in place after backward.
    void step() {
        if (momentum_ == 0.0) {
            for (const auto& parameter : parameters_) parameter->applyGradient(learningRate_);
            return;
        }

        for (std::size_t p = 0; p < parameters_.size(); ++p) {
            auto& parameter = *parameters_[p];
            if (!parameter.hasGradient()) continue;
            auto& state = velocity_[p];
            state.validateSize(parameter.elements());
#ifdef RASH_ENABLE_CUDA
            if (parameter.device_idx() >= 0) {
                const auto* gradient = parameter.hasActiveGradient() ? &parameter.deviceGradient() : nullptr;
                detail::cuda::momentumStep(parameter.deviceData(), gradient, state.onGpu(parameter.device_idx()),
                                           learningRate_, momentum_);
                continue;
            }
#endif
            auto& values = parameter.hostData().rawData;
            const auto& gradients = parameter.gradientForRead().rawData;
            auto* velocity = state.onCpu();
            for (std::size_t i = 0; i < values.size(); ++i) {
                velocity[i] = momentum_ * velocity[i] + gradients[i];
                values[i] -= learningRate_ * velocity[i];
            }
        }
    }

   private:
    SGD(const Tensor* parameters, std::size_t count, double learningRate, double momentum)
        : learningRate_(detail::optimizerLearningRate(learningRate)),
          momentum_(detail::optimizerDecay(momentum, "SGD momentum must be in [0, 1)")),
          parameters_(detail::optimizerParameters(parameters, count)) {
        if (momentum_ == 0.0) return;
        velocity_.reserve(parameters_.size());
        for (const auto& parameter : parameters_) {
            velocity_.emplace_back(parameter->elements());
        }
    }

    double learningRate_;
    double momentum_;
    std::vector<std::shared_ptr<TensorImpl>> parameters_;
    std::vector<detail::OptimizerState> velocity_;
};

/// Adam with bias-corrected first and second moments.
class Adam {
   public:
    Adam(std::initializer_list<Tensor> parameters, double learningRate = 0.001,
         double beta1 = 0.9, double beta2 = 0.999, double epsilon = 1e-8)
        : Adam(parameters.begin(), parameters.size(), learningRate, beta1, beta2, epsilon) {}

    Adam(const std::vector<Tensor>& parameters, double learningRate = 0.001,
         double beta1 = 0.9, double beta2 = 0.999, double epsilon = 1e-8)
        : Adam(parameters.data(), parameters.size(), learningRate, beta1, beta2, epsilon) {}

    void zeroGrad() {
        for (const auto& parameter : parameters_) parameter->zeroGrad();
    }

    /// Apply the stored gradients in place after backward.
    void step() {
        for (std::size_t p = 0; p < parameters_.size(); ++p) {
            auto& parameter = *parameters_[p];
            if (!parameter.hasGradient()) continue;
            auto& state = state_[p];
            const auto count = parameter.elements();
            state.history.validateSize(2 * count);
#ifdef RASH_ENABLE_CUDA
            if (parameter.device_idx() >= 0) {
                const auto* gradient = parameter.hasActiveGradient() ? &parameter.deviceGradient() : nullptr;
                detail::cuda::adamStep(parameter.deviceData(), gradient, state.history.onGpu(parameter.device_idx()),
                                       state.slot, learningRate_, beta1_, beta2_, epsilon_);
                state.slot = !state.slot;
                continue;
            }
#endif
            auto* moments = state.history.onCpu();
            auto* powers = moments + 2 * count;
            const double beta1Power = powers[2 * state.slot] * beta1_;
            const double beta2Power = powers[2 * state.slot + 1] * beta2_;
            state.slot = !state.slot;
            powers[2 * state.slot] = beta1Power;
            powers[2 * state.slot + 1] = beta2Power;
            const double firstCorrection = 1.0 - beta1Power;
            const double secondCorrection = 1.0 - beta2Power;

            auto& values = parameter.hostData().rawData;
            const auto& gradients = parameter.gradientForRead().rawData;
            for (std::size_t i = 0; i < values.size(); ++i) {
                const double gradient = gradients[i];
                auto& first = moments[2 * i];
                auto& second = moments[2 * i + 1];
                first = beta1_ * first + (1.0 - beta1_) * gradient;
                second = beta2_ * second + (1.0 - beta2_) * gradient * gradient;
                const double correctedFirst = first / firstCorrection;
                const double correctedSecond = second / secondCorrection;
                values[i] -= learningRate_ * correctedFirst / (std::sqrt(correctedSecond) + epsilon_);
            }
        }
    }

   private:
    Adam(const Tensor* parameters, std::size_t count, double learningRate,
         double beta1, double beta2, double epsilon)
        : learningRate_(detail::optimizerLearningRate(learningRate)),
          beta1_(detail::optimizerDecay(beta1, "Adam beta1 must be in [0, 1)")),
          beta2_(detail::optimizerDecay(beta2, "Adam beta2 must be in [0, 1)")),
          epsilon_(epsilon),
          parameters_(detail::optimizerParameters(parameters, count)) {
        if (!std::isfinite(epsilon_) || epsilon_ <= 0.0) {
            throw std::invalid_argument("Adam epsilon must be finite and positive");
        }

        state_.reserve(parameters_.size());
        for (const auto& parameter : parameters_) {
            state_.emplace_back(parameter->elements());
        }
    }

    struct ParameterState {
        explicit ParameterState(std::size_t count) : history(2 * count, 4) {}

        detail::OptimizerState history;
        bool slot = false;
    };

    double learningRate_;
    double beta1_;
    double beta2_;
    double epsilon_;
    std::vector<std::shared_ptr<TensorImpl>> parameters_;
    std::vector<ParameterState> state_;
};

}  // namespace rash

namespace rash::nn {

using ::rash::SGD;
using ::rash::Adam;

}  // namespace rash::nn
