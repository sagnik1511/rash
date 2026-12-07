#pragma once

#include "cuda.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

#include <cuda_runtime.h>

namespace rash::detail::cuda {

constexpr int threads = 256;

inline void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(status));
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

inline int blocks(std::size_t count) {
    return static_cast<int>(std::min<std::size_t>(1024, (count + threads - 1) / threads));
}

template <class Operation>
__global__ void foreachElement(std::size_t count, Operation operation) {
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += blockDim.x * gridDim.x) {
        operation(i);
    }
}

template <class Operation>
void launch(int deviceIndex, std::size_t count, Operation operation) {
    if (!count) return;
    const Device device(deviceIndex);
    foreachElement<<<blocks(count), threads, 0, cudaStreamLegacy>>>(count, operation);
    check(cudaGetLastError());
}

template <class Operation>
void launch(const Buffer& output, Operation operation) {
    launch(output.device(), output.size(), operation);
}

void gemm(int device, const double* a, const double* b, double* output, int rows, int shared,
          int columns, bool transposeA = false, bool transposeB = false, double scale = 1.0,
          double accumulate = 0.0, int planes = 1);

}  // namespace rash::detail::cuda
