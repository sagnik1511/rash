#include "cuda_layers.hpp"
#include "cuda_internal.cuh"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include "../detail/gradient_norm.hpp"

namespace rash::detail::cuda {
namespace {

void check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("cuBLAS failed with status " + std::to_string(static_cast<int>(status)));
    }
}

struct BlasHandles {
    std::unordered_map<int, cublasHandle_t> handles;

    cublasHandle_t get(int device) {
        auto& handle = handles[device];
        if (!handle) {
            cublasHandle_t created;
            check(cublasCreate(&created));
            const auto status = cublasSetStream(created, cudaStreamLegacy);
            if (status != CUBLAS_STATUS_SUCCESS) {
                cublasDestroy(created);
                check(status);
            }
            handle = created;
        }
        return handle;
    }

    ~BlasHandles() {
        int previous;
        if (cudaGetDevice(&previous) != cudaSuccess) return;
        for (const auto& [device, handle] : handles) {
            if (handle && cudaSetDevice(device) == cudaSuccess) cublasDestroy(handle);
        }
        cudaSetDevice(previous);
    }
};

__device__ GradientNorm reduceNorm(GradientNorm value, double* scales, double* squares) {
    scales[threadIdx.x] = value.scale;
    squares[threadIdx.x] = value.squares;
    __syncthreads();
    for (int width = threads / 2; width > 0; width /= 2) {
        if (threadIdx.x < width) {
            value.merge({scales[threadIdx.x + width], squares[threadIdx.x + width]});
            scales[threadIdx.x] = value.scale;
            squares[threadIdx.x] = value.squares;
        }
        __syncthreads();
    }
    return value;
}

__global__ void gradientNormPartials(const double* gradient, std::size_t count, double* partials) {
    __shared__ double scales[threads], squares[threads];
    GradientNorm value{0.0, 0.0};
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += blockDim.x * gridDim.x) {
        value.add(gradient[i]);
    }
    const auto blockNorm = reduceNorm(value, scales, squares);
    if (threadIdx.x == 0) {
        partials[2 * blockIdx.x] = blockNorm.scale;
        partials[2 * blockIdx.x + 1] = blockNorm.squares;
    }
}

__global__ void mergeGradientNorm(const double* partials, int count, double* total) {
    __shared__ double scales[threads], squares[threads];
    GradientNorm value{0.0, 0.0};
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        value.merge({partials[2 * i], partials[2 * i + 1]});
    }
    const auto tensorNorm = reduceNorm(value, scales, squares);
    if (threadIdx.x == 0) {
        GradientNorm global{total[0], total[1]};
        global.merge(tensorNorm);
        total[0] = global.scale;
        total[1] = global.squares;
    }
}

__global__ void squaredErrorKernel(const double* prediction, const double* target, std::size_t count,
                                   double* loss, double* derivative) {
    __shared__ double partial[threads];
    double total = 0.0;
    const double inverseCount = 1.0 / count;
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += blockDim.x * gridDim.x) {
        const double error = prediction[i] - target[i];
        total += error * error;
        if (derivative) derivative[i] = (2.0 * error) * inverseCount;
    }
    partial[threadIdx.x] = total;
    __syncthreads();
    for (int width = threads / 2; width > 0; width /= 2) {
        if (threadIdx.x < width) partial[threadIdx.x] += partial[threadIdx.x + width];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(loss, partial[0] * inverseCount);
}

}  // namespace

Buffer::Buffer(int device, std::size_t count) : device_(device), count_(count) {
    const Device current(device);
    if (count) check(cudaMallocAsync(reinterpret_cast<void**>(&values_), count * sizeof(double), cudaStreamLegacy));
}

Buffer::~Buffer() noexcept {
    if (!values_) return;
    int previous;
    if (cudaGetDevice(&previous) != cudaSuccess) return;
    if (previous != device_ && cudaSetDevice(device_) != cudaSuccess) return;
    cudaFreeAsync(values_, cudaStreamLegacy);
    if (previous != device_) cudaSetDevice(previous);
}

Buffer::Buffer(Buffer&& other) noexcept
    : device_(std::exchange(other.device_, -1)), count_(std::exchange(other.count_, 0)),
      values_(std::exchange(other.values_, nullptr)) {}

Buffer& Buffer::operator=(Buffer&& other) noexcept {
    Buffer previous(std::move(other));
    std::swap(device_, previous.device_);
    std::swap(count_, previous.count_);
    std::swap(values_, previous.values_);
    return *this;
}

void Buffer::upload(const double* source) {
    if (!count_) return;
    const Device current(device_);
    check(cudaMemcpyAsync(values_, source, count_ * sizeof(double), cudaMemcpyHostToDevice, cudaStreamLegacy));
    check(cudaStreamSynchronize(cudaStreamLegacy));
}

void Buffer::download(double* destination) const {
    if (!count_) return;
    const Device current(device_);
    check(cudaMemcpyAsync(destination, values_, count_ * sizeof(double), cudaMemcpyDeviceToHost, cudaStreamLegacy));
    check(cudaStreamSynchronize(cudaStreamLegacy));
}

void synchronize(int device) {
    const Device current(device);
    check(cudaStreamSynchronize(cudaStreamLegacy));
}

void fill(Buffer& values, double value) {
    auto* out = values.data();
    launch(values, [=] __device__ (std::size_t i) { out[i] = value; });
}

std::size_t gradientNormWorkspaceSize(std::size_t count) {
    return 2 * static_cast<std::size_t>(blocks(count));
}

void accumulateGradientNorm(const Buffer& gradient, Buffer& partials, Buffer& total) {
    if (!gradient.size()) return;
    const Device current(gradient.device());
    const int count = blocks(gradient.size());
    gradientNormPartials<<<count, threads, 0, cudaStreamLegacy>>>(
        gradient.data(), gradient.size(), partials.data());
    check(cudaGetLastError());
    mergeGradientNorm<<<1, threads, 0, cudaStreamLegacy>>>(partials.data(), count, total.data());
    check(cudaGetLastError());
}

void rescaleGradient(Buffer& gradient, double divisor, double multiplier) {
    auto* values = gradient.data();
    if (divisor == 1.0) {
        launch(gradient, [=] __device__ (std::size_t i) { values[i] *= multiplier; });
    } else {
        launch(gradient, [=] __device__ (std::size_t i) { values[i] = (values[i] / divisor) * multiplier; });
    }
}

void clipGradientValue(Buffer& gradient, double limit) {
    auto* values = gradient.data();
    launch(gradient, [=] __device__ (std::size_t i) {
        const double value = values[i];
        values[i] = value < -limit ? -limit : value > limit ? limit : value;
    });
}

void copy(const Buffer& input, Buffer& output) {
    if (!output.size()) return;
    const Device current(output.device());
    check(cudaMemcpyAsync(output.data(), input.data(), output.size() * sizeof(double),
                          cudaMemcpyDeviceToDevice, cudaStreamLegacy));
}

void addScaled(const Buffer& input, Buffer& output, double alpha) {
    const auto* source = input.data();
    auto* out = output.data();
    launch(output, [=] __device__ (std::size_t i) { out[i] += alpha * source[i]; });
}

void scale(const Buffer& input, Buffer& output, const Buffer& scalar) {
    const auto* source = input.data();
    const auto* factor = scalar.data();
    auto* out = output.data();
    launch(output, [=] __device__ (std::size_t i) { out[i] = source[i] * factor[0]; });
}

void accumulateScaled(const Buffer& input, Buffer& output, const Buffer& scalar) {
    const auto* source = input.data();
    const auto* factor = scalar.data();
    auto* out = output.data();
    launch(output, [=] __device__ (std::size_t i) { out[i] += source[i] * factor[0]; });
}

void initializeOptimizerState(Buffer& state, std::size_t zeroValues) {
    auto* values = state.data();
    launch(state, [=] __device__ (std::size_t i) { values[i] = i < zeroValues ? 0.0 : 1.0; });
}

void momentumStep(Buffer& values, const Buffer* gradient, Buffer& velocity, double rate, double momentum) {
    const auto* grad = gradient ? gradient->data() : nullptr;
    auto* weights = values.data();
    auto* history = velocity.data();
    launch(values, [=] __device__ (std::size_t i) {
        history[i] = momentum * history[i] + (grad ? grad[i] : 0.0);
        weights[i] -= rate * history[i];
    });
}

void adamStep(Buffer& values, const Buffer* gradient, Buffer& state, bool slot,
              double rate, double beta1, double beta2, double epsilon) {
    const auto count = values.size();
    const auto* grad = gradient ? gradient->data() : nullptr;
    auto* weights = values.data();
    auto* moments = state.data();
    // Every thread reads the old pair. One thread writes the next pair in a disjoint slot.
    auto* powers = moments + 2 * count;
    launch(values.device(), std::max<std::size_t>(count, 1), [=] __device__ (std::size_t i) {
        const double power1 = powers[2 * slot] * beta1;
        const double power2 = powers[2 * slot + 1] * beta2;
        if (i == 0) {
            powers[2 * !slot] = power1;
            powers[2 * !slot + 1] = power2;
        }
        if (i >= count) return;
        const double g = grad ? grad[i] : 0.0;
        auto& first = moments[2 * i];
        auto& second = moments[2 * i + 1];
        first = beta1 * first + (1.0 - beta1) * g;
        second = beta2 * second + (1.0 - beta2) * g * g;
        weights[i] -= rate * (first / (1.0 - power1)) / (sqrt(second / (1.0 - power2)) + epsilon);
    });
}

void gemm(int device, const double* a, const double* b, double* output, int rows, int shared,
          int columns, bool transposeA, bool transposeB, double scale, double accumulate, int planes) {
    if (!rows || !columns || !planes) return;
    if (!shared) {
        launch(device, static_cast<std::size_t>(planes) * rows * columns, [=] __device__ (std::size_t i) {
            output[i] = accumulate == 0.0 ? 0.0 : accumulate * output[i];
        });
        return;
    }
    const Device current(device);
    static thread_local BlasHandles blas;
    const auto opB = transposeB ? CUBLAS_OP_T : CUBLAS_OP_N;
    const auto opA = transposeA ? CUBLAS_OP_T : CUBLAS_OP_N;
    const int ldb = transposeB ? shared : columns, lda = transposeA ? rows : shared;
    // Column-major GEMM computes the transpose of the row-major result.
    if (planes == 1) {
        check(cublasDgemm(blas.get(device), opB, opA, columns, rows, shared, &scale, b, ldb, a, lda,
                          &accumulate, output, columns));
    } else {
        check(cublasDgemmStridedBatched(blas.get(device), opB, opA, columns, rows, shared, &scale,
                       b, ldb, static_cast<long long>(shared) * columns, a, lda,
                       static_cast<long long>(rows) * shared, &accumulate, output, columns,
                       static_cast<long long>(rows) * columns, planes));
    }
}

void matmul(const Buffer& a, const Buffer& b, Buffer& output, int rows, int shared,
            int columns, bool transposeA, bool transposeB) {
    gemm(output.device(), a.data(), b.data(), output.data(), rows, shared, columns, transposeA, transposeB);
}

void batchedMatmul(const Buffer& a, const Buffer& b, Buffer& output, int planes, int rows, int shared,
                   int columns, bool transposeA, bool transposeB, double scale) {
    gemm(output.device(), a.data(), b.data(), output.data(), rows, shared, columns,
         transposeA, transposeB, scale, 0.0, planes);
}

void addBias(const Buffer& bias, Buffer& output, int columns) {
    const auto* offsets = bias.data();
    auto* out = output.data();
    launch(output, [=] __device__ (std::size_t i) { out[i] += offsets[i % columns]; });
}

void sumRows(const Buffer& input, Buffer& output, int rows, int columns) {
    const auto* source = input.data();
    auto* out = output.data();
    launch(output, [=] __device__ (std::size_t i) {
        double total = 0.0;
        for (int row = 0; row < rows; ++row) total += source[static_cast<std::size_t>(row) * columns + i];
        out[i] = total;
    });
}

void relu(const Buffer& input, Buffer& output, Buffer* mask) {
    const auto* source = input.data();
    auto* out = output.data();
    auto* positive = mask ? reinterpret_cast<unsigned char*>(mask->data()) : nullptr;
    launch(output, [=] __device__ (std::size_t i) {
        const double value = source[i];
        out[i] = value < 0.0 ? 0.0 : value;
        if (positive) positive[i] = value > 0.0;
    });
}

void reluBackward(const Buffer& mask, const Buffer& incoming, Buffer& gradient) {
    const auto* positive = reinterpret_cast<const unsigned char*>(mask.data());
    const auto* upstream = incoming.data();
    auto* out = gradient.data();
    launch(gradient, [=] __device__ (std::size_t i) { out[i] = positive[i] ? upstream[i] : 0.0; });
}

void meanSquaredError(const Buffer& predictions, const Buffer& targets, Buffer& loss, Buffer* derivative) {
    const Device current(loss.device());
    check(cudaMemsetAsync(loss.data(), 0, sizeof(double), cudaStreamLegacy));
    squaredErrorKernel<<<blocks(predictions.size()), threads, 0, cudaStreamLegacy>>>(
        predictions.data(), targets.data(), predictions.size(), loss.data(), derivative ? derivative->data() : nullptr);
    check(cudaGetLastError());
}

}  // namespace rash::detail::cuda
