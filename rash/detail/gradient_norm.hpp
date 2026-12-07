#pragma once

#include <cfloat>

#if defined(__CUDACC__) || defined(__CUDA__)
#define RASH_NORM_HOST_DEVICE __host__ __device__
#else
#define RASH_NORM_HOST_DEVICE
#endif

namespace rash::detail {

// Accumulate squares relative to the largest magnitude to avoid overflow and underflow.
struct GradientNorm {
    double scale;
    double squares;

    RASH_NORM_HOST_DEVICE void merge(GradientNorm other) {
        if (scale < 0.0 || other.scale < 0.0) {
            scale = -1.0;
            return;
        }
        if (other.scale == 0.0) return;
        if (scale < other.scale) {
            const double ratio = scale / other.scale;
            squares = other.squares + squares * ratio * ratio;
            scale = other.scale;
        } else {
            const double ratio = other.scale / scale;
            squares += other.squares * ratio * ratio;
        }
    }

    RASH_NORM_HOST_DEVICE void add(double value) {
        const double magnitude = value < 0.0 ? -value : value;
        // A negative scale marks either an infinity or a NaN.
        merge({magnitude <= DBL_MAX ? magnitude : -1.0, 1.0});
    }
};

}  // namespace rash::detail

#undef RASH_NORM_HOST_DEVICE
