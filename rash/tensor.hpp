#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <memory_resource>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "tensorMeta.hpp"
#ifdef RASH_ENABLE_CUDA
#include "backend/cuda.hpp"
#endif

inline const char* bool2String(bool val) { return val ? "true" : "false"; }

namespace rash {
namespace detail {

inline thread_local bool recordingGradients = true;

inline bool recordOperation(bool requiresGrad) { return requiresGrad && recordingGradients; }

class InferenceGuard {
   public:
    InferenceGuard() { recordingGradients = false; }
    ~InferenceGuard() { recordingGradients = previous_; }
    InferenceGuard(const InferenceGuard&) = delete;
    InferenceGuard& operator=(const InferenceGuard&) = delete;

   private:
    bool previous_ = recordingGradients;
};

}  // namespace detail

/**
 * @brief TensorImpl class represents the implementation details of a tensor.
 *
 * This class is responsible for managing the tensor's data, gradients, and
 * backward functions. It also handles the computation graph for automatic
 * differentiation.
 */
class TensorImpl {
   public:
    int id;
    std::function<void(const TensorImpl&, const TensorMeta&)> _backward;
    std::vector<std::shared_ptr<TensorImpl>> prev;
    bool requiresGrad;
    TensorMeta grad;
    std::string tag;

    const TensorMeta& hostData() const {
        requireHost();
        return data_;
    }

    TensorMeta& hostData() {
        requireHost();
        return data_;
    }

    std::vector<int> shape() const { return data_.shape(); }
    int ndim() const { return data_.ndim(); }
    static int checkedElements(const std::vector<int>& shape) { return TensorMeta::checkedNumel(shape); }
    std::size_t elements() const { return static_cast<std::size_t>(data_.numel); }
    int size(int axis) const { return data_.size(axis); }
    bool hasSameShape(const TensorMeta& other) const { return data_.hasSameShape(other); }

    int device_idx() const noexcept {
#ifdef RASH_ENABLE_CUDA
        return deviceData_.device();
#else
        return -1;
#endif
    }

    static void validateGpuIndex(int index) {
        if (index < 0) throw std::invalid_argument("CUDA device index must be nonnegative");
#ifndef RASH_ENABLE_CUDA
        throw std::runtime_error("CUDA requires a build with RASH_ENABLE_CUDA=ON");
#endif
    }

    void requireHost() const {
#ifdef RASH_ENABLE_CUDA
        if (device_idx() >= 0) throw std::invalid_argument("This operation requires a CPU tensor");
#endif
    }

    TensorMeta snapshot() const {
        TensorMeta snapshot = data_;
#ifdef RASH_ENABLE_CUDA
        if (device_idx() >= 0) {
            snapshot.rawData.resize(deviceData_.size());
            deviceData_.download(snapshot.rawData.data());
        }
#endif
        return snapshot;
    }

#ifdef RASH_ENABLE_CUDA
    struct Transfer {
        detail::cuda::Buffer values, gradient;
        std::vector<double> hostValues;
        TensorMeta hostGradient;
    };

    Transfer prepareTransfer(int index) const {
        if (_backward || cudaBackward_) {
            throw std::invalid_argument("Move tensors before forward or after consuming the backward graph");
        }
        Transfer transfer;
        if (index >= 0) {
            const auto count = static_cast<std::size_t>(data_.numel);
            transfer.values = detail::cuda::Buffer(index, count);
            if (device_idx() < 0) {
                if (data_.rawData.size() != count) throw std::invalid_argument("Tensor storage does not match its shape");
                transfer.values.upload(data_.rawData.data());
            } else {
                const auto host = snapshot();
                transfer.values.upload(host.rawData.data());
            }
            if (hasGrad) {
                transfer.gradient = detail::cuda::Buffer(index, count);
                if (gradientIsZero) detail::cuda::fill(transfer.gradient, 0.0);
                else if (device_idx() < 0) {
                    if (grad.rawData.size() != count) throw std::invalid_argument("Gradient storage does not match its shape");
                    transfer.gradient.upload(grad.rawData.data());
                } else {
                    const auto host = fetchGrad();
                    transfer.gradient.upload(host.rawData.data());
                }
            }
        } else {
            transfer.hostValues = snapshot().rawData;
            if (hasGrad) transfer.hostGradient = fetchGrad();
        }
        return transfer;
    }

    void commitTransfer(Transfer transfer) noexcept {
        deviceData_ = std::move(transfer.values);
        deviceGradient_ = std::move(transfer.gradient);
        data_.rawData = std::move(transfer.hostValues);
        if (device_idx() < 0 && hasGrad) {
            grad = std::move(transfer.hostGradient);
        } else {
            grad = TensorMeta{};
        }
        gradientIsZero = false;
    }

    const auto& deviceData() const noexcept { return deviceData_; }
    auto& deviceData() noexcept { return deviceData_; }
    auto& deviceGradient() noexcept { return deviceGradient_; }

    using CudaBackward = std::function<void(const TensorImpl&, const detail::cuda::Buffer&)>;
    void setCudaBackward(CudaBackward callback) { cudaBackward_ = std::move(callback); }

    void accumulateDeviceGradient(detail::cuda::Buffer contribution) {
        if (!hasGrad || gradientIsZero) {
            deviceGradient_ = std::move(contribution);
            hasGrad = true;
            gradientIsZero = false;
        } else {
            detail::cuda::addScaled(contribution, deviceGradient_, 1.0);
        }
    }

    void accumulateDeviceLossGradient(detail::cuda::Buffer& derivative, const detail::cuda::Buffer& scalar) {
        if (hasActiveGradient()) {
            detail::cuda::accumulateScaled(derivative, deviceGradient_, scalar);
        } else {
            detail::cuda::scale(derivative, derivative, scalar);
            accumulateDeviceGradient(std::move(derivative));
        }
    }

    void copyDeviceGradient(const detail::cuda::Buffer& incoming) {
        if (hasGrad && !gradientIsZero) {
            detail::cuda::addScaled(incoming, deviceGradient_, 1.0);
            return;
        }
        if (!hasGrad) deviceGradient_ = detail::cuda::Buffer(incoming.device(), incoming.size());
        detail::cuda::copy(incoming, deviceGradient_);
        hasGrad = true;
        gradientIsZero = false;
    }

    TensorImpl(std::vector<int> shape, detail::cuda::Buffer values, bool track, std::string tensorTag)
        : requiresGrad(track), tag(std::move(tensorTag)), deviceData_(std::move(values)) {
        data_.numel = TensorMeta::checkedNumel(shape);
        if (static_cast<std::size_t>(data_.numel) != deviceData_.size()) {
            throw std::invalid_argument("CUDA buffer size does not match the tensor shape");
        }
        data_.tensorSize = std::move(shape);
    }
#endif

    /**
     * @brief Constructs a TensorImpl with specified data and gradient requirements.
     *
     * @param data The tensor data.
     * @param requiresGrad Indicates if gradients are required.
     * @param tensorTag A tag for identifying the tensor.
     */
    TensorImpl(TensorMeta data, bool requiresGrad, std::string tensorTag)
        : requiresGrad(requiresGrad), tag(std::move(tensorTag)), data_(std::move(data)) {}

    /**
     * @brief Performs backpropagation through the computation graph.
     */
    void backward() {
        if (!requiresGrad) return;
#ifdef RASH_ENABLE_CUDA
        if (!_backward && !cudaBackward_) return;
#else
        if (!_backward) return;
#endif

        // Small graphs can schedule backward entirely in local scratch storage.
        alignas(std::max_align_t) std::byte storage[2048];
        std::pmr::monotonic_buffer_resource scratch(storage, sizeof(storage));
        std::pmr::unordered_map<TensorImpl*, std::size_t> pending(&scratch);
        pending.emplace(this, 0);
        std::pmr::vector<TensorImpl*> order({this}, &scratch);
        for (std::size_t i = 0; i < order.size(); ++i) {
            for (const auto& parent : order[i]->prev) {
#ifdef RASH_ENABLE_CUDA
                if (parent->device_idx() != order[i]->device_idx()) {
                    throw std::invalid_argument("A backward graph operand was moved to another device");
                }
#endif
                if (!parent->requiresGrad) continue;
                auto [entry, inserted] = pending.try_emplace(parent.get(), 0);
                ++entry->second;
                if (inserted) order.push_back(parent.get());
            }
        }

        order.resize(1);
        for (std::size_t i = 0; i < order.size(); ++i) {
            auto* node = order[i];
#ifdef RASH_ENABLE_CUDA
            if (node->cudaBackward_) node->cudaBackward_(*node, node->deviceGradient_);
#endif
            if (node->_backward) node->_backward(*node, node->gradientForRead());
            for (const auto& parent : node->prev) {
                if (parent->requiresGrad && --pending.at(parent.get()) == 0) {
                    order.push_back(parent.get());
                }
            }
        }

        // Children still own each node while its outgoing graph edges are cleared.
        for (auto it = order.rbegin(); it != order.rend(); ++it) {
            (*it)->_backward = nullptr;
#ifdef RASH_ENABLE_CUDA
            (*it)->cudaBackward_ = nullptr;
#endif
            (*it)->prev.clear();
        }
    }

    void ensureGrad() {
        if (!hasGrad) {
            grad = TensorMeta(data_.shape());
            hasGrad = true;
        } else if (gradientIsZero) {
            grad.updateAll(0.0);
            gradientIsZero = false;
        }
    }

    TensorMeta fetchGrad() const {
#ifdef RASH_ENABLE_CUDA
        if (device_idx() >= 0 && hasGrad && !gradientIsZero) {
            auto snapshot = data_;
            snapshot.rawData.resize(deviceGradient_.size());
            deviceGradient_.download(snapshot.rawData.data());
            return snapshot;
        }
#endif
        return hasGrad && !gradientIsZero ? grad : TensorMeta(data_.shape());
    }

    void seedGradient() {
#ifdef RASH_ENABLE_CUDA
        if (device_idx() >= 0) {
            if (deviceGradient_.device() < 0) {
                deviceGradient_ = detail::cuda::Buffer(device_idx(), deviceData_.size());
            }
            detail::cuda::fill(deviceGradient_, 1.0);
            hasGrad = true;
            gradientIsZero = false;
            return;
        }
#endif
        ensureGrad();
        grad.updateAll(1.0);
    }

    bool hasGradient() const { return hasGrad; }
    bool hasActiveGradient() const noexcept { return hasGrad && !gradientIsZero; }

    // Optimizers may need an explicit zero gradient to advance their moment estimates.
    const TensorMeta& gradientForRead() {
        requireHost();
        if (gradientIsZero) ensureGrad();
        return grad;
    }

    /**
     * @brief Resets gradients to zero.
     */
    void zeroGrad() {
        if (hasGrad) gradientIsZero = true;
    }

    /**
     * @brief Accumulates gradients, handling broadcasting where necessary.
     */
    void accumulateGrad(const TensorMeta& incGrad) {
        if (gradientIsZero && grad.hasSameShape(incGrad)) {
            accumulateGradientValues([&](std::size_t i) { return incGrad.rawData[i]; });
            return;
        }
        ensureGrad();
        grad.addBroadcastGradient(incGrad);
    }

    void accumulateGrad(TensorMeta&& incGrad) {
        if (!hasGrad && data_.hasSameShape(incGrad)) {
            updateGrad(std::move(incGrad));
        } else {
            accumulateGrad(incGrad);
        }
    }

    // The caller has checked that the contribution fits the existing gradient buffer.
    template <typename Value>
    void accumulateGradientValues(Value value) {
        auto* values = grad.rawData.data();
        const auto size = grad.rawData.size();
        if (gradientIsZero) {
            for (std::size_t i = 0; i < size; ++i) values[i] = value(i);
            gradientIsZero = false;
        } else {
            for (std::size_t i = 0; i < size; ++i) values[i] += value(i);
        }
    }

    // Write contributions directly when the gradient and both inputs already share a layout.
    template <typename Op>
    void accumulateBinaryGradient(const TensorMeta& incoming, const TensorMeta& values, Op op) {
        if (hasGrad && grad.hasSameShape(incoming) && grad.hasSameShape(values)) {
            accumulateGradientValues([&](std::size_t i) { return op(incoming.rawData[i], values.rawData[i]); });
        } else {
            accumulateGrad(TensorMeta::broadcast(incoming, values, op));
        }
    }

    /**
     * @brief Updates the gradient with a new value.
     *
     * @param updGrad The new gradient value.
     */
    void updateGrad(TensorMeta updGrad) {
#ifdef RASH_ENABLE_CUDA
        if (device_idx() >= 0) {
            if (updGrad.rawData.size() != deviceData_.size()) throw std::invalid_argument("Gradient storage does not match its shape");
            detail::cuda::Buffer gradient(device_idx(), deviceData_.size());
            gradient.upload(updGrad.rawData.data());
            deviceGradient_ = std::move(gradient);
        } else
#endif
        grad = std::move(updGrad);
        hasGrad = true;
        gradientIsZero = false;
    }

    /**
     * @brief Updates the data with a new value.
     *
     * @param updData The new data value.
     */
    void updateData(TensorMeta updData) {
#ifdef RASH_ENABLE_CUDA
        if (device_idx() >= 0) {
            if (updData.rawData.size() != deviceData_.size()) throw std::invalid_argument("Tensor storage does not match its shape");
            deviceData_.upload(updData.rawData.data());
            return;
        }
#endif
        data_ = std::move(updData);
    }

    void applyGradient(double learningRate) {
        if (!hasGrad) return;
#ifdef RASH_ENABLE_CUDA
        if (device_idx() >= 0) {
            if (!gradientIsZero) detail::cuda::addScaled(deviceGradient_, deviceData_, -learningRate);
            return;
        }
#endif
        const auto& gradient = gradientForRead().rawData;
        for (std::size_t i = 0; i < data_.rawData.size(); ++i) {
            const double scaledGradient = gradient[i] * learningRate;
            data_.rawData[i] -= scaledGradient;
        }
    }

   private:
    TensorMeta data_;
#ifdef RASH_ENABLE_CUDA
    detail::cuda::Buffer deviceData_, deviceGradient_;
    CudaBackward cudaBackward_;
#endif
    bool hasGrad = false;
    bool gradientIsZero = false;
};

inline std::atomic<int> TENSOR_ID{0};

/**
 * @brief General Tensor Class
 */
class Tensor {
   public:
    std::shared_ptr<TensorImpl> impl;

    /**
     * @brief Constructs a Tensor with specified data.
     */
    Tensor(TensorMeta data, bool requiresGrad, std::string tag)
        : impl(std::make_shared<TensorImpl>(std::move(data), requiresGrad, std::move(tag))) {
        registerTensor();
    }

    /// Allocate a zero-filled tensor with the requested shape.
    explicit Tensor(std::vector<int> shape, bool requiresGrad = false)
        : Tensor(TensorMeta(std::move(shape)), requiresGrad, "") {}

    /**
     * @brief Constructs a scalar Tensor.
     */
    Tensor(double data, bool requiresGrad, std::string tag)
        : impl(std::make_shared<TensorImpl>(TensorMeta(data), requiresGrad, std::move(tag))) {
        registerTensor();
    };

    /**
     * @brief Constructs a Tensor from a vector.
     */
    Tensor(std::vector<double> data, std::vector<int> shape, bool requiresGrad, std::string tag)
        : impl(std::make_shared<TensorImpl>(TensorMeta(std::move(data), std::move(shape)), requiresGrad,
                                            std::move(tag))) {
        registerTensor();
    }

    /**
     * @brief Destructor for the Tensor class.
     */
    ~Tensor() { deRegisterTensor(); }

    /**
     * @brief Registers a tensor in the global storage.
     */
    void registerTensor() {
        impl->id = TENSOR_ID.fetch_add(1, std::memory_order_relaxed) + 1;
    }

    /**
     * Removes a tensor from memory
     */
    void deRegisterTensor() {}

    /**
     * @brief Overloads the output stream operator for printing tensors.
     */
    friend std::ostream& operator<<(std::ostream& os, const Tensor& tensor) {
        os << "Tensor(";
#ifdef RASH_ENABLE_CUDA
        if (tensor.device_idx() >= 0) os << tensor.detach();
        else
#endif
        os << tensor.impl->hostData();
        os << ", requires_grad=" << bool2String(tensor.impl->requiresGrad) << ", ";
        if (tensor.impl->requiresGrad) {
            os << "Grad=";
            if (tensor.impl->grad.rawData.empty()) {
                os << tensor.fetchGrad();
            } else {
                os << tensor.impl->gradientForRead();
            }
            os << ", ";
        }
        os << "Tag=" << tensor.impl->tag;
        os << ")  ";
        return os;
    }

    /**
     * @brief Returns Shape of the Tensor
     */
    std::vector<int> shape() const { return impl->shape(); }

    /// Read the length of one axis without copying the shape.
    int size(int axis) const { return impl->size(axis); }

    /// Move shared tensor storage and any accumulated gradient to a CUDA GPU.
    Tensor& to_gpu(int deviceIndex = 0) {
        TensorImpl::validateGpuIndex(deviceIndex);
#ifdef RASH_ENABLE_CUDA
        transferTo(deviceIndex);
#endif
        return *this;
    }

    /// Move shared tensor storage and any accumulated gradient to CPU memory.
    Tensor& to_cpu() {
#ifdef RASH_ENABLE_CUDA
        transferTo(-1);
#endif
        return *this;
    }

    int device_idx() const noexcept { return impl->device_idx(); }

    /// Return an owning CPU snapshot, synchronizing the device when a copy is needed.
    TensorMeta detach() const { return impl->snapshot(); }

#ifdef RASH_ENABLE_CUDA
    static Tensor fromDevice(std::vector<int> shape, detail::cuda::Buffer data, bool track, std::string tag) {
        return Tensor(std::make_shared<TensorImpl>(std::move(shape), std::move(data), track, std::move(tag)));
    }
#endif

    /**
     * @brief Adds two tensors.
     */
    Tensor operator+(const Tensor& other) const {
        Tensor out(impl->hostData() + other.impl->hostData(),
                   detail::recordOperation(impl->requiresGrad || other.impl->requiresGrad), "add");
        if (out.impl->requiresGrad) {
            out.impl->prev = {impl, other.impl};
            out.impl->_backward = [](const TensorImpl& node, const TensorMeta& incGrad) {
                const auto& p0 = node.prev[0];
                const auto& p1 = node.prev[1];

                if (p0->requiresGrad)
                    p0->accumulateGrad(incGrad);
                if (p1->requiresGrad)
                    p1->accumulateGrad(incGrad);
            };
        }

        return out;
    }

    /**
     * @brief Negates a tensor.
     */
    Tensor operator-() const {
        Tensor out(-impl->hostData(), detail::recordOperation(impl->requiresGrad), "neg");
        if (out.impl->requiresGrad) {
            out.impl->prev = {impl};
            out.impl->_backward = [](const TensorImpl& node, const TensorMeta& incGrad) {
                const auto& p0 = node.prev[0];

                if (p0->requiresGrad)
                    p0->accumulateGrad(-incGrad);
            };
        }

        return out;
    }

    /**
     * @brief Substracts two tensors.
     */
    Tensor operator-(const Tensor& other) const {
        Tensor out(impl->hostData() - other.impl->hostData(),
                   detail::recordOperation(impl->requiresGrad || other.impl->requiresGrad), "sub");

        if (out.impl->requiresGrad) {
            out.impl->prev = {impl, other.impl};
            out.impl->_backward = [](const TensorImpl& node, const TensorMeta& incGrad) {
                const auto& p0 = node.prev[0];
                const auto& p1 = node.prev[1];

                if (p0->requiresGrad)
                    p0->accumulateGrad(incGrad);
                if (p1->requiresGrad)
                    p1->accumulateGrad(-incGrad);
            };
        }

        return out;
    }

    /**
     * @brief Multiplies two tensors.
     */
    Tensor operator*(const Tensor& other) const {
        Tensor out(impl->hostData() * other.impl->hostData(),
                   detail::recordOperation(impl->requiresGrad || other.impl->requiresGrad), "mul");

        if (out.impl->requiresGrad) {
            out.impl->prev = {impl, other.impl};
            out.impl->_backward = [](const TensorImpl& node, const TensorMeta& incGrad) {
                const auto& p0 = node.prev[0];
                const auto& p1 = node.prev[1];

                if (p0->requiresGrad)
                    p0->accumulateBinaryGradient(incGrad, p1->hostData(), std::multiplies<double>{});
                if (p1->requiresGrad)
                    p1->accumulateBinaryGradient(incGrad, p0->hostData(), std::multiplies<double>{});
            };
        }

        return out;
    }

    /**
     * @brief Divides two tensors.
     */
    Tensor operator/(const Tensor& other) const {
        Tensor out(impl->hostData() / other.impl->hostData(),
                   detail::recordOperation(impl->requiresGrad || other.impl->requiresGrad), "div");

        if (out.impl->requiresGrad) {
            out.impl->prev = {impl, other.impl};
            out.impl->_backward = [](const TensorImpl& node, const TensorMeta& incGrad) {
                const auto& p0 = node.prev[0];
                const auto& p1 = node.prev[1];

                if (p0->requiresGrad)
                    p0->accumulateBinaryGradient(incGrad, p1->hostData(), std::divides<double>{});
                if (p1->requiresGrad) {
                    auto contribution = TensorMeta::broadcast(p0->hostData(), p1->hostData(), [](double left, double right) {
                        return left / (right * right);
                    });
                    for (std::size_t i = 0; i < contribution.rawData.size(); ++i) {
                        contribution.rawData[i] = (0.0 - incGrad.rawData[i]) * contribution.rawData[i];
                    }
                    p1->accumulateGrad(std::move(contribution));
                }
            };
        }

        return out;
    }

    /**
     * @brief Greater than comparison of two tensors.
     */
    Tensor operator>(const Tensor& other) const {
        Tensor out(impl->hostData() > other.impl->hostData(), false, "gt");

        return out;
    }

    /**
     * @brief Greater than equals to comparison of two tensors.
     */
    Tensor operator>=(const Tensor& other) const {
        Tensor out(impl->hostData() >= other.impl->hostData(), false, "ge");

        return out;
    }

    /**
     * @brief Less than comparison of two tensors.
     */
    Tensor operator<(const Tensor& other) const {
        Tensor out(impl->hostData() < other.impl->hostData(), false, "lt");

        return out;
    }

    /**
     * @brief Less than equals to comparison of two tensors.
     */
    Tensor operator<=(const Tensor& other) const {
        Tensor out(impl->hostData() <= other.impl->hostData(), false, "le");

        return out;
    }

    /**
     * @brief Computes element-wise exponential of the tensor.
     */
    Tensor exp() const {
        Tensor out(TensorMeta::exp(impl->hostData()), detail::recordOperation(impl->requiresGrad), "exp");
        if (out.impl->requiresGrad) {
            out.impl->prev = {impl};
            out.impl->_backward = [expVal = out.impl->hostData()](const TensorImpl& node, const TensorMeta& incGrad) {
                node.prev[0]->accumulateGrad(incGrad * expVal);
            };
        }

        return out;
    }

    Tensor exp2() const {
        return unaryMath(TensorMeta::exp2, "exp2", [](double value, double result, double gradient) {
            // The derivative can remain finite just past the forward overflow boundary.
            const double slope = std::isinf(result) ? std::exp2(value - 1.0) * (2.0 * ln2)
                                                    : result * ln2;
            return gradient * slope;
        });
    }

    Tensor expm1() const {
        return unaryMath(TensorMeta::expm1, "expm1", [](double value, double, double gradient) {
            return gradient * std::exp(value);
        });
    }

    /// Slice axes in order. Omitted trailing ranges select their entire axes.
    Tensor slice(const std::vector<Slice>& ranges) const {
        auto plan = impl->hostData().planSlice(ranges);
        Tensor out(impl->hostData().gatherSlice(plan), detail::recordOperation(impl->requiresGrad), "slice");
        if (out.impl->requiresGrad) {
            out.impl->prev = {impl};
            out.impl->_backward = [plan = std::move(plan)](const TensorImpl& node, const TensorMeta& incoming) {
                const auto& parent = node.prev[0];
                if (parent->requiresGrad) {
                    parent->accumulateGrad(parent->hostData().scatterSlice(plan, incoming));
                }
            };
        }
        return out;
    }

    /// Slice one axis, keeping it in the output shape.
    Tensor slice(int axis, std::optional<int> start,
                 std::optional<int> stop, int step = 1) const {
        return slice(impl->hostData().axisSlice(axis, {start, stop, step}));
    }

    /// Change the shape without changing element order.
    Tensor reshape(std::vector<int> shape) const {
#ifdef RASH_ENABLE_CUDA
        if (device_idx() >= 0) {
            const auto count = TensorMeta::checkedNumel(shape);
            if (static_cast<std::size_t>(count) != impl->elements()) {
                throw std::invalid_argument("Reshape must preserve the element count");
            }
            const bool track = detail::recordOperation(impl->requiresGrad);
            detail::cuda::Buffer values(device_idx(), count);
            detail::cuda::copy(impl->deviceData(), values);
            auto result = fromDevice(std::move(shape), std::move(values), track, "reshape");
            if (track) {
                result.impl->prev = {impl};
                result.impl->setCudaBackward([](const TensorImpl& node, const detail::cuda::Buffer& incoming) {
                    const auto& parent = node.prev[0];
                    if (parent->requiresGrad) parent->copyDeviceGradient(incoming);
                });
            }
            return result;
        }
#endif
        Tensor out(impl->hostData().reshape(std::move(shape)), detail::recordOperation(impl->requiresGrad), "reshape");
        if (out.impl->requiresGrad) {
            out.impl->prev = {impl};
            out.impl->_backward = [](const TensorImpl& node, const TensorMeta& incoming) {
                const auto& parent = node.prev[0];
                if (!parent->requiresGrad) return;

                // Reshape preserves flat order, so an existing gradient can receive the values directly.
                auto& grad = parent->grad;
                if (parent->hasGradient() && grad.hasSameShape(parent->hostData()) &&
                    grad.rawData.size() == incoming.rawData.size()) {
                    parent->accumulateGradientValues([&](std::size_t i) { return incoming.rawData[i]; });
                } else {
                    parent->accumulateGrad(incoming.reshape(parent->hostData().shape()));
                }
            };
        }
        return out;
    }

    /// Reorder all axes. Backward applies the inverse permutation to the incoming gradient.
    Tensor permute(const std::vector<int>& order) const {
        Tensor out(impl->hostData().permute(order), detail::recordOperation(impl->requiresGrad), "permute");
        if (out.impl->requiresGrad) {
            const int rank = impl->hostData().ndim();
            std::vector<int> inverse(rank);
            for (int axis = 0; axis < rank; ++axis) {
                inverse[TensorMeta::normalizeAxis(order[axis], rank)] = axis;
            }
            out.impl->prev = {impl};
            out.impl->_backward = [inverse = std::move(inverse)](const TensorImpl& node, const TensorMeta& incoming) {
                const auto& parent = node.prev[0];
                if (parent->requiresGrad) parent->accumulateGrad(incoming.permute(inverse));
            };
        }
        return out;
    }

    /**
     * @brief Returns the transpose of the tensor.
     */
    Tensor T() const {
        Tensor out(impl->hostData().T(), detail::recordOperation(impl->requiresGrad), "transpose");
        if (out.impl->requiresGrad) {
            out.impl->prev = {impl};
            out.impl->_backward = [](const TensorImpl& node, const TensorMeta& incGrad) {
                const auto& p0 = node.prev[0];

                if (p0->requiresGrad)
                    p0->accumulateGrad(incGrad.T());
            };
        }

        return out;
    }

    /**
     * @brief Computes matrix multiplication of two tensors.
     */
    static Tensor matmul(const Tensor& t1, const Tensor& t2) {
        Tensor out(TensorMeta::matmul(t1.impl->hostData(), t2.impl->hostData()),
                   detail::recordOperation(t1.impl->requiresGrad || t2.impl->requiresGrad), "matmul");
        if (out.impl->requiresGrad) {
            out.impl->prev = {t1.impl, t2.impl};
            out.impl->_backward = [](const TensorImpl& node, const TensorMeta& incGrad) {
                const auto& p0 = node.prev[0];
                const auto& p1 = node.prev[1];

                if (p0->requiresGrad)
                    p0->accumulateGrad(TensorMeta::matmulGradient(p0->hostData(), p1->hostData(), incGrad, true));
                if (p1->requiresGrad)
                    p1->accumulateGrad(TensorMeta::matmulGradient(p0->hostData(), p1->hostData(), incGrad, false));
            };
        }

        return out;
    }

    /// Raise each element to a scalar exponent.
    Tensor pow(double n) const {
        Tensor out(TensorMeta::pow(impl->hostData(), n), detail::recordOperation(impl->requiresGrad), "pow");
        if (out.impl->requiresGrad) {
            out.impl->prev = {impl};
            out.impl->_backward = [n](const TensorImpl& node, const TensorMeta& incGrad) {
                const auto& p0 = node.prev[0];

                if (p0->requiresGrad) {
                    if (n == 0) {
                        p0->accumulateGrad(TensorMeta(incGrad.shape()));
                    } else if (n == 2) {
                        p0->accumulateGrad(TensorMeta::broadcast(
                            p0->hostData(), incGrad, [](double value, double gradient) {
                                return (value * 2.0) * gradient;
                            }));
                    } else {
                        p0->accumulateGrad(TensorMeta::broadcast(
                            p0->hostData(), incGrad, [n](double value, double gradient) {
                                const double power = n == 3.0 ? value * value : std::pow(value, n - 1.0);
                                return (power * n) * gradient;
                            }));
                    }
                }
            };
        }
        return out;
    }

    Tensor sqrt() const {
        return unaryMath(TensorMeta::sqrt, "sqrt", [](double, double result, double gradient) {
            return gradient / (2.0 * result);
        });
    }

    Tensor log() const {
        return unaryMath(TensorMeta::log, "log", [](double value, double, double gradient) {
            return value < 0.0 ? std::numeric_limits<double>::quiet_NaN() : gradient / value;
        });
    }

    Tensor log2() const {
        return unaryMath(TensorMeta::log2, "log2", [](double value, double, double gradient) {
            return logarithmGradient(value, gradient, ln2);
        });
    }

    Tensor log10() const {
        return unaryMath(TensorMeta::log10, "log10", [](double value, double, double gradient) {
            return logarithmGradient(value, gradient, ln10);
        });
    }

    Tensor log1p() const {
        return unaryMath(TensorMeta::log1p, "log1p", [](double value, double, double gradient) {
            return value < -1.0 ? std::numeric_limits<double>::quiet_NaN() : gradient / (1.0 + value);
        });
    }

    Tensor sin() const {
        return unaryMath(TensorMeta::sin, "sin", [](double value, double, double gradient) {
            return gradient * std::cos(value);
        });
    }

    Tensor cos() const {
        return unaryMath(TensorMeta::cos, "cos", [](double value, double, double gradient) {
            return -gradient * std::sin(value);
        });
    }

    Tensor tan() const {
        return unaryMath(TensorMeta::tan, "tan", [](double, double result, double gradient) {
            return gradient * (1.0 + result * result);
        });
    }

    Tensor asin() const {
        return unaryMath(TensorMeta::asin, "asin", [](double value, double, double gradient) {
            return gradient / std::sqrt((1.0 - value) * (1.0 + value));
        });
    }

    Tensor acos() const {
        return unaryMath(TensorMeta::acos, "acos", [](double value, double, double gradient) {
            return -gradient / std::sqrt((1.0 - value) * (1.0 + value));
        });
    }

    Tensor atan() const {
        return unaryMath(TensorMeta::atan, "atan", [](double value, double, double gradient) {
            const double radius = std::hypot(1.0, value);
            return (gradient / radius) / radius;
        });
    }

    /// Compute the signed angle in radians using broadcast-compatible coordinates.
    static Tensor atan2(const Tensor& y, const Tensor& x) {
        Tensor out(TensorMeta::atan2(y.impl->hostData(), x.impl->hostData()),
                   detail::recordOperation(y.impl->requiresGrad || x.impl->requiresGrad), "atan2");
        if (out.impl->requiresGrad) {
            out.impl->prev = {y.impl, x.impl};
            out.impl->_backward = [](const TensorImpl& node, const TensorMeta& incoming) {
                const auto& y = node.prev[0];
                const auto& x = node.prev[1];
                if (y->requiresGrad) y->accumulateGrad(atan2Gradient(y->hostData(), x->hostData(), incoming, true));
                if (x->requiresGrad) x->accumulateGrad(atan2Gradient(y->hostData(), x->hostData(), incoming, false));
            };
        }
        return out;
    }

    Tensor sinh() const {
        return unaryMath(TensorMeta::sinh, "sinh", [](double value, double, double gradient) {
            return gradient * std::cosh(value);
        });
    }

    Tensor cosh() const {
        return unaryMath(TensorMeta::cosh, "cosh", [](double value, double, double gradient) {
            return gradient * std::sinh(value);
        });
    }

    /**
     * @brief Resets the gradient to zero.
     */
    void zeroGrad() { impl->zeroGrad(); }

    /**
     * @brief Updates tag of a tensor
     */
    void updateTag(std::string tag) { impl->tag = std::move(tag); }

    /**
     * @brief Performs backpropagation from this tensor.
     */
    void backward() {
        impl->seedGradient();
        impl->backward();
    }

    /**
     * @brief Generates a random tensor.
     */
    static Tensor rand(const std::vector<int>& shape, bool requiresGrad = false, std::string tensorTag = "") {
        TensorMeta out(shape);
        out.fillRandomData();
        return Tensor(std::move(out), requiresGrad, std::move(tensorTag));
    }

    /// Refill this tensor and clear its stored gradient.
    Tensor& init(std::string_view mode) {
        impl->hostData().init(mode);
        zeroGrad();
        return *this;
    }

    template <typename Engine>
    Tensor& init(std::string_view mode, Engine& engine) {
        impl->hostData().init(mode, engine);
        zeroGrad();
        return *this;
    }

    /**
     * @brief Retrieves the data of the tensor.
     */
    TensorMeta fetchData() const { return detach(); }

    /// Subtract a scaled, accumulated gradient in place after backward.
    /// If no gradient has been materialized, leave the data unchanged.
    void applyGradient(double learningRate) { impl->applyGradient(learningRate); }

    void updateData(TensorMeta updatedData) {
        if (!impl->hasSameShape(updatedData)) {
            throw std::invalid_argument("New tensor data must match the current shape");
        }
        impl->updateData(std::move(updatedData));
    }

    /**
     * @brief Retrieves the gradient of the tensor.
     */
    TensorMeta fetchGrad() const { return impl->fetchGrad(); }

    /**
     * @brief Updates the gradient with a new value.
     */
    void updateGrad(TensorMeta incGrad) {
        if (!impl->hasSameShape(incGrad)) {
            throw std::invalid_argument("Gradient shape must match the tensor data shape");
        }
        impl->updateGrad(std::move(incGrad));
    }

   private:
#ifdef RASH_ENABLE_CUDA
    explicit Tensor(std::shared_ptr<TensorImpl> storage) : impl(std::move(storage)) { registerTensor(); }

    void transferTo(int deviceIndex) {
        if (device_idx() != deviceIndex) impl->commitTransfer(impl->prepareTransfer(deviceIndex));
    }
#endif
    static constexpr double ln2 = 0.69314718055994530942;
    static constexpr double ln10 = 2.30258509299404568402;

    static double logarithmGradient(double value, double gradient, double naturalLogOfBase) {
        if (value < 0.0) return std::numeric_limits<double>::quiet_NaN();
        const double denominator = value * naturalLogOfBase;
        if (std::isnormal(denominator)) return gradient / denominator;
        // Divide by the base factor first if the denominator is outside the normal range.
        return (gradient / naturalLogOfBase) / value;
    }

    static TensorMeta atan2Gradient(const TensorMeta& y, const TensorMeta& x, const TensorMeta& incoming, bool forY) {
        auto partial = TensorMeta::broadcast(y, x, [forY](double yValue, double xValue) {
            const double radiusSquared = xValue * xValue + yValue * yValue;
            if (std::isnormal(radiusSquared)) {
                return (forY ? xValue : -yValue) / radiusSquared;
            }

            const double scale = std::max(std::abs(xValue), std::abs(yValue));
            if (scale == 0.0 || !std::isfinite(xValue) || !std::isfinite(yValue)) {
                return std::numeric_limits<double>::quiet_NaN();
            }
            // Scale enormous and tiny coordinates before squaring.
            const double scaledX = xValue / scale;
            const double scaledY = yValue / scale;
            const double scaledRadiusSquared = scaledX * scaledX + scaledY * scaledY;
            return ((forY ? scaledX : -scaledY) / scaledRadiusSquared) / scale;
        });
        for (std::size_t i = 0; i < partial.rawData.size(); ++i) {
            partial.rawData[i] *= incoming.rawData[i];
        }
        return partial;
    }

    template <typename Forward, typename Backward>
    Tensor unaryMath(Forward forward, const char* tag, Backward backward) const {
        Tensor out(forward(impl->hostData()), detail::recordOperation(impl->requiresGrad), tag);
        if (out.impl->requiresGrad) {
            out.impl->prev = {impl};
            out.impl->_backward = [backward](const TensorImpl& node, const TensorMeta& incoming) {
                const auto& parent = node.prev[0];
                const auto& input = parent->hostData().rawData;
                const auto& output = node.hostData().rawData;
                TensorMeta gradient(incoming.shape());
                for (std::size_t i = 0; i < gradient.rawData.size(); ++i) {
                    gradient.rawData[i] = backward(input[i], output[i], incoming.rawData[i]);
                }
                parent->accumulateGrad(std::move(gradient));
            };
        }
        return out;
    }
};

}  // namespace rash
