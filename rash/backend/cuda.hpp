#pragma once

#include <cstddef>

namespace rash::detail::cuda {

/// An owning FP64 allocation. Kernels and frees are ordered on the legacy stream of its device.
class Buffer {
public:
    Buffer() noexcept = default;
    Buffer(int device, std::size_t count);
    ~Buffer() noexcept;
    Buffer(Buffer&& other) noexcept;
    Buffer& operator=(Buffer&& other) noexcept;
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    int device() const noexcept { return device_; }
    std::size_t size() const noexcept { return count_; }
    double* data() noexcept { return values_; }
    const double* data() const noexcept { return values_; }
    void upload(const double* source);
    void download(double* destination) const;

private:
    int device_ = -1;
    std::size_t count_ = 0;
    double* values_ = nullptr;
};

void synchronize(int device);
void fill(Buffer& values, double value);
std::size_t gradientNormWorkspaceSize(std::size_t count);
void accumulateGradientNorm(const Buffer& gradient, Buffer& partials, Buffer& total);
void rescaleGradient(Buffer& gradient, double divisor, double multiplier);
void clipGradientValue(Buffer& gradient, double limit);
void copy(const Buffer& input, Buffer& output);
void addScaled(const Buffer& input, Buffer& output, double alpha);
void scale(const Buffer& input, Buffer& output, const Buffer& scalar);
void matmul(const Buffer& a, const Buffer& b, Buffer& output,
            int rows, int shared, int columns, bool transposeA = false, bool transposeB = false);
void addBias(const Buffer& bias, Buffer& output, int columns);
void sumRows(const Buffer& input, Buffer& output, int rows, int columns);
void relu(const Buffer& input, Buffer& output, Buffer* mask);
void reluBackward(const Buffer& mask, const Buffer& incoming, Buffer& gradient);
void accumulateScaled(const Buffer& input, Buffer& output, const Buffer& scalar);
void initializeOptimizerState(Buffer& state, std::size_t zeroValues);
void momentumStep(Buffer& values, const Buffer* gradient, Buffer& velocity, double rate, double momentum);
void adamStep(Buffer& values, const Buffer* gradient, Buffer& state, bool slot,
              double rate, double beta1, double beta2, double epsilon);

void meanSquaredError(const Buffer& predictions, const Buffer& targets, Buffer& loss, Buffer* derivative);

}  // namespace rash::detail::cuda
