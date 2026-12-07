#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "../../detail/gradient_norm.hpp"
#include "optimizer.hpp"

namespace rash::nn {
namespace clipping_detail {

inline auto activeParameters(const std::vector<Tensor>& parameters, double limit) {
    if (!std::isfinite(limit) || limit < 0.0) {
        throw std::invalid_argument("Gradient clipping limit must be finite and nonnegative");
    }
    auto unique = detail::optimizerParameters(parameters.data(), parameters.size());
    if (!unique.empty()) {
        const int device = unique.front()->device_idx();
        for (const auto& parameter : unique) {
            if (parameter->device_idx() != device) {
                throw std::invalid_argument("Gradient clipping requires parameters on one device");
            }
        }
        unique.erase(std::remove_if(unique.begin(), unique.end(), [](const auto& parameter) {
            return !parameter->hasActiveGradient();
        }), unique.end());
    }
    return unique;
}

#ifdef RASH_ENABLE_CUDA
inline detail::GradientNorm deviceNorm(const std::vector<std::shared_ptr<TensorImpl>>& parameters) {
    const int device = parameters.front()->device_idx();
    std::size_t largest = 0;
    for (const auto& parameter : parameters) largest = std::max(largest, parameter->deviceGradient().size());

    detail::cuda::Buffer partials(device, detail::cuda::gradientNormWorkspaceSize(largest));
    detail::cuda::Buffer total(device, 2);
    detail::cuda::fill(total, 0.0);
    for (const auto& parameter : parameters) {
        detail::cuda::accumulateGradientNorm(parameter->deviceGradient(), partials, total);
    }
    std::array<double, 2> summary;
    total.download(summary.data());
    return {summary[0], summary[1]};
}
#endif

}  // namespace clipping_detail

/// Clip the global L2 norm in place and return the norm before clipping.
inline double clipGradNorm(const std::vector<Tensor>& parameters, double maxNorm) {
    const auto active = clipping_detail::activeParameters(parameters, maxNorm);
    if (active.empty()) return 0.0;

    detail::GradientNorm state{0.0, 0.0};
#ifdef RASH_ENABLE_CUDA
    const bool gpu = active.front()->device_idx() >= 0;
    if (gpu) {
        state = clipping_detail::deviceNorm(active);
    } else
#endif
    {
        for (const auto& parameter : active) {
            for (const double value : parameter->gradientForRead().rawData) state.add(value);
        }
    }

    if (state.scale < 0.0) throw std::domain_error("Cannot clip a nonfinite gradient norm");
    const double root = std::sqrt(state.squares);
    const double norm = state.scale * root;
    if (norm <= maxNorm) return norm;

    const double targetScale = maxNorm / root;
    const double factor = targetScale / state.scale;
    // Preserve extreme clips even if their multiplier is too small to be represented accurately.
    const bool useFactor = targetScale == 0.0 || factor >= std::numeric_limits<double>::min();
    const double divisor = useFactor ? 1.0 : state.scale;
    const double multiplier = useFactor ? factor : targetScale;
    for (const auto& parameter : active) {
#ifdef RASH_ENABLE_CUDA
        if (gpu) {
            detail::cuda::rescaleGradient(parameter->deviceGradient(), divisor, multiplier);
            continue;
        }
#endif
        auto& values = parameter->grad.rawData;
        if (useFactor) {
            for (double& value : values) value *= multiplier;
        } else {
            for (double& value : values) value = (value / divisor) * multiplier;
        }
    }
    return norm;
}

/// Limit each stored gradient to [-maxAbs, maxAbs] in place.
inline void clipGradValue(const std::vector<Tensor>& parameters, double maxAbs) {
    const auto active = clipping_detail::activeParameters(parameters, maxAbs);
    for (const auto& parameter : active) {
#ifdef RASH_ENABLE_CUDA
        if (parameter->device_idx() >= 0) {
            detail::cuda::clipGradientValue(parameter->deviceGradient(), maxAbs);
            continue;
        }
#endif
        for (double& value : parameter->grad.rawData) {
            value = value < -maxAbs ? -maxAbs : value > maxAbs ? maxAbs : value;
        }
    }
}

}  // namespace rash::nn
