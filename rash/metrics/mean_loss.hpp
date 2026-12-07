#pragma once

#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <stdexcept>

namespace rash::metrics {

struct MeanLossState {
    double weightedSum = 0;
    std::size_t samples = 0;
};

/// Add a mean reported for one batch, weighted by the number of samples.
inline void addBatchLoss(MeanLossState& state, double batchMean, std::size_t count) {
    if (count > std::numeric_limits<std::size_t>::max() - state.samples) {
        throw std::length_error("Mean loss sample count overflow");
    }
    const double sum = state.weightedSum + batchMean * count;
    if (!std::isfinite(sum)) throw std::invalid_argument("Mean loss sum must be finite");
    state.weightedSum = sum;
    state.samples += count;
}

inline std::optional<double> meanLoss(const MeanLossState& state) noexcept {
    if (state.samples == 0) return std::nullopt;
    return state.weightedSum / state.samples;
}

}  // namespace rash::metrics
