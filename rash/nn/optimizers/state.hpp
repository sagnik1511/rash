#pragma once

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

#ifdef RASH_ENABLE_CUDA
#include "../../backend/cuda.hpp"
#endif

namespace rash::detail {

/// Per-parameter optimizer storage follows the parameter on its next update.
class OptimizerState {
public:
    explicit OptimizerState(std::size_t values, std::size_t trailingOnes = 0)
        : values_(values), ones_(trailingOnes) {}

#ifdef RASH_ENABLE_CUDA
    OptimizerState(const OptimizerState& source)
        : values_(source.values_), ones_(source.ones_), host_(source.host_) {
        if (source.device_.device() >= 0) {
            device_ = cuda::Buffer(source.device_.device(), source.device_.size());
            cuda::copy(source.device_, device_);
        }
    }

    OptimizerState& operator=(const OptimizerState& source) {
        if (this != &source) *this = OptimizerState(source);
        return *this;
    }
    OptimizerState(OptimizerState&&) noexcept = default;
    OptimizerState& operator=(OptimizerState&&) noexcept = default;

    cuda::Buffer& onGpu(int device) {
        if (device_.device() == device) return device_;
        cuda::Buffer next(device, values_ + ones_);
        if (device_.device() >= 0) {
            std::vector<double> staging(next.size());
            device_.download(staging.data());
            next.upload(staging.data());
        } else if (!host_.empty()) {
            next.upload(host_.data());
            std::vector<double>{}.swap(host_);
        } else {
            cuda::initializeOptimizerState(next, values_);
        }
        device_ = std::move(next);
        return device_;
    }
#endif

    double* onCpu() {
#ifdef RASH_ENABLE_CUDA
        if (device_.device() >= 0) {
            std::vector<double> next(device_.size());
            device_.download(next.data());
            host_ = std::move(next);
            device_ = cuda::Buffer{};
        }
#endif
        if (host_.empty()) {
            host_.resize(values_ + ones_);
            std::fill(host_.begin() + values_, host_.end(), 1.0);
        }
        return host_.data();
    }

    void validateSize(std::size_t values) const {
        if (values != values_) throw std::invalid_argument("Optimizer parameter element count changed");
    }

private:
    std::size_t values_;
    std::size_t ones_;
    std::vector<double> host_;
#ifdef RASH_ENABLE_CUDA
    cuda::Buffer device_;
#endif
};

}  // namespace rash::detail
