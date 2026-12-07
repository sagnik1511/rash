#include "cuda.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

#include <cublas_v2.h>
#include <cuda_runtime.h>

namespace rash::detail::cuda {
namespace {

constexpr int threads = 256;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(status));
}

void check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("cuBLAS failed with status " + std::to_string(static_cast<int>(status)));
    }
}

class Device {
public:
    explicit Device(int index) {
        check(cudaGetDevice(&previous_));
        if (previous_ != index) {
            check(cudaSetDevice(index));
            restore_ = true;
        }
    }
    ~Device() { if (restore_) cudaSetDevice(previous_); }

private:
    int previous_;
    bool restore_ = false;
};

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

int blocks(std::size_t count) {
    return static_cast<int>(std::min<std::size_t>(1024, (count + threads - 1) / threads));
}

template <class Operation>
__global__ void foreachElement(std::size_t count, Operation operation) {
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += blockDim.x * gridDim.x) {
        operation(i);
    }
}

template <class Operation>
void launch(const Buffer& output, Operation operation) {
    if (!output.size()) return;
    const Device device(output.device());
    foreachElement<<<blocks(output.size()), threads, 0, cudaStreamLegacy>>>(output.size(), operation);
    check(cudaGetLastError());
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

void matmul(const Buffer& a, const Buffer& b, Buffer& output, int rows, int shared,
            int columns, bool transposeA, bool transposeB) {
    if (!output.size()) return;
    if (shared == 0) {
        fill(output, 0.0);
        return;
    }
    const Device current(output.device());
    static thread_local BlasHandles blas;
    const double one = 1.0, zero = 0.0;
    // Column-major GEMM computes the transpose of the row-major result.
    check(cublasDgemm(blas.get(output.device()), transposeB ? CUBLAS_OP_T : CUBLAS_OP_N,
                      transposeA ? CUBLAS_OP_T : CUBLAS_OP_N, columns, rows, shared, &one,
                      b.data(), transposeB ? shared : columns, a.data(), transposeA ? rows : shared,
                      &zero, output.data(), columns));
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
