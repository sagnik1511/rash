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
    TensorMeta data_, grad;
    std::string tag;

    /**
     * @brief Constructs a TensorImpl with specified data and gradient requirements.
     *
     * @param data The tensor data.
     * @param requiresGrad Indicates if gradients are required.
     * @param tensorTag A tag for identifying the tensor.
     */
    TensorImpl(TensorMeta data, bool requiresGrad, std::string tensorTag)
        : requiresGrad(requiresGrad), data_(std::move(data)), tag(std::move(tensorTag)) {}

    /**
     * @brief Performs backpropagation through the computation graph.
     */
    void backward() {
        if (!requiresGrad || !_backward) return;

        // Small graphs can schedule backward entirely in local scratch storage.
        alignas(std::max_align_t) std::byte storage[2048];
        std::pmr::monotonic_buffer_resource scratch(storage, sizeof(storage));
        std::pmr::unordered_map<TensorImpl*, std::size_t> pending(&scratch);
        pending.emplace(this, 0);
        std::pmr::vector<TensorImpl*> order({this}, &scratch);
        for (std::size_t i = 0; i < order.size(); ++i) {
            for (const auto& parent : order[i]->prev) {
                if (!parent->requiresGrad) continue;
                auto [entry, inserted] = pending.try_emplace(parent.get(), 0);
                ++entry->second;
                if (inserted) order.push_back(parent.get());
            }
        }

        order.resize(1);
        for (std::size_t i = 0; i < order.size(); ++i) {
            auto* node = order[i];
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

    TensorMeta fetchGrad() const { return hasGrad && !gradientIsZero ? grad : TensorMeta(data_.shape()); }

    bool hasGradient() const { return hasGrad; }

    // Optimizers may need an explicit zero gradient to advance their moment estimates.
    const TensorMeta& gradientForRead() {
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
        grad = std::move(updGrad);
        hasGrad = true;
        gradientIsZero = false;
    }

    /**
     * @brief Updates the data with a new value.
     *
     * @param updData The new data value.
     */
    void updateData(TensorMeta updData) { data_ = std::move(updData); }

    void applyGradient(double learningRate) {
        if (!hasGrad) return;
        const auto& gradient = gradientForRead().rawData;
        for (std::size_t i = 0; i < data_.rawData.size(); ++i) {
            const double scaledGradient = gradient[i] * learningRate;
            data_.rawData[i] -= scaledGradient;
        }
    }

   private:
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
        os << tensor.impl->data_ << ", requires_grad=" << bool2String(tensor.impl->requiresGrad) << ", ";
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
    std::vector<int> shape() const { return impl->data_.shape(); }

    /// Read the length of one axis without copying the shape.
    int size(int axis) const { return impl->data_.size(axis); }

    /**
     * @brief Adds two tensors.
     */
    Tensor operator+(const Tensor& other) const {
        Tensor out(impl->data_ + other.impl->data_,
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
        Tensor out(-impl->data_, detail::recordOperation(impl->requiresGrad), "neg");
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
        Tensor out(impl->data_ - other.impl->data_,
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
        Tensor out(impl->data_ * other.impl->data_,
                   detail::recordOperation(impl->requiresGrad || other.impl->requiresGrad), "mul");

        if (out.impl->requiresGrad) {
            out.impl->prev = {impl, other.impl};
            out.impl->_backward = [](const TensorImpl& node, const TensorMeta& incGrad) {
                const auto& p0 = node.prev[0];
                const auto& p1 = node.prev[1];

                if (p0->requiresGrad)
                    p0->accumulateBinaryGradient(incGrad, p1->data_, std::multiplies<double>{});
                if (p1->requiresGrad)
                    p1->accumulateBinaryGradient(incGrad, p0->data_, std::multiplies<double>{});
            };
        }

        return out;
    }

    /**
     * @brief Divides two tensors.
     */
    Tensor operator/(const Tensor& other) const {
        Tensor out(impl->data_ / other.impl->data_,
                   detail::recordOperation(impl->requiresGrad || other.impl->requiresGrad), "div");

        if (out.impl->requiresGrad) {
            out.impl->prev = {impl, other.impl};
            out.impl->_backward = [](const TensorImpl& node, const TensorMeta& incGrad) {
                const auto& p0 = node.prev[0];
                const auto& p1 = node.prev[1];

                if (p0->requiresGrad)
                    p0->accumulateBinaryGradient(incGrad, p1->data_, std::divides<double>{});
                if (p1->requiresGrad) {
                    auto contribution = TensorMeta::broadcast(p0->data_, p1->data_, [](double left, double right) {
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
        Tensor out(impl->data_ > other.impl->data_, false, "gt");

        return out;
    }

    /**
     * @brief Greater than equals to comparison of two tensors.
     */
    Tensor operator>=(const Tensor& other) const {
        Tensor out(impl->data_ >= other.impl->data_, false, "ge");

        return out;
    }

    /**
     * @brief Less than comparison of two tensors.
     */
    Tensor operator<(const Tensor& other) const {
        Tensor out(impl->data_ < other.impl->data_, false, "lt");

        return out;
    }

    /**
     * @brief Less than equals to comparison of two tensors.
     */
    Tensor operator<=(const Tensor& other) const {
        Tensor out(impl->data_ <= other.impl->data_, false, "le");

        return out;
    }

    /**
     * @brief Computes element-wise exponential of the tensor.
     */
    Tensor exp() const {
        Tensor out(TensorMeta::exp(impl->data_), detail::recordOperation(impl->requiresGrad), "exp");
        if (out.impl->requiresGrad) {
            out.impl->prev = {impl};
            out.impl->_backward = [expVal = out.impl->data_](const TensorImpl& node, const TensorMeta& incGrad) {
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
        auto plan = impl->data_.planSlice(ranges);
        Tensor out(impl->data_.gatherSlice(plan), detail::recordOperation(impl->requiresGrad), "slice");
        if (out.impl->requiresGrad) {
            out.impl->prev = {impl};
            out.impl->_backward = [plan = std::move(plan)](const TensorImpl& node, const TensorMeta& incoming) {
                const auto& parent = node.prev[0];
                if (parent->requiresGrad) {
                    parent->accumulateGrad(parent->data_.scatterSlice(plan, incoming));
                }
            };
        }
        return out;
    }

    /// Slice one axis, keeping it in the output shape.
    Tensor slice(int axis, std::optional<int> start,
                 std::optional<int> stop, int step = 1) const {
        return slice(impl->data_.axisSlice(axis, {start, stop, step}));
    }

    /// Change the shape without changing element order.
    Tensor reshape(std::vector<int> shape) const {
        Tensor out(impl->data_.reshape(std::move(shape)), detail::recordOperation(impl->requiresGrad), "reshape");
        if (out.impl->requiresGrad) {
            out.impl->prev = {impl};
            out.impl->_backward = [](const TensorImpl& node, const TensorMeta& incoming) {
                const auto& parent = node.prev[0];
                if (!parent->requiresGrad) return;

                // Reshape preserves flat order, so an existing gradient can receive the values directly.
                auto& grad = parent->grad;
                if (parent->hasGradient() && grad.hasSameShape(parent->data_) &&
                    grad.rawData.size() == incoming.rawData.size()) {
                    parent->accumulateGradientValues([&](std::size_t i) { return incoming.rawData[i]; });
                } else {
                    parent->accumulateGrad(incoming.reshape(parent->data_.shape()));
                }
            };
        }
        return out;
    }

    /// Reorder all axes. Backward applies the inverse permutation to the incoming gradient.
    Tensor permute(const std::vector<int>& order) const {
        Tensor out(impl->data_.permute(order), detail::recordOperation(impl->requiresGrad), "permute");
        if (out.impl->requiresGrad) {
            const int rank = impl->data_.ndim();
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
        Tensor out(impl->data_.T(), detail::recordOperation(impl->requiresGrad), "transpose");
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
        Tensor out(TensorMeta::matmul(t1.impl->data_, t2.impl->data_),
                   detail::recordOperation(t1.impl->requiresGrad || t2.impl->requiresGrad), "matmul");
        if (out.impl->requiresGrad) {
            out.impl->prev = {t1.impl, t2.impl};
            out.impl->_backward = [](const TensorImpl& node, const TensorMeta& incGrad) {
                const auto& p0 = node.prev[0];
                const auto& p1 = node.prev[1];

                if (p0->requiresGrad)
                    p0->accumulateGrad(TensorMeta::matmulGradient(p0->data_, p1->data_, incGrad, true));
                if (p1->requiresGrad)
                    p1->accumulateGrad(TensorMeta::matmulGradient(p0->data_, p1->data_, incGrad, false));
            };
        }

        return out;
    }

    /// Raise each element to a scalar exponent.
    Tensor pow(double n) const {
        Tensor out(TensorMeta::pow(impl->data_, n), detail::recordOperation(impl->requiresGrad), "pow");
        if (out.impl->requiresGrad) {
            out.impl->prev = {impl};
            out.impl->_backward = [n](const TensorImpl& node, const TensorMeta& incGrad) {
                const auto& p0 = node.prev[0];

                if (p0->requiresGrad) {
                    if (n == 0) {
                        p0->accumulateGrad(TensorMeta(incGrad.shape()));
                    } else if (n == 2) {
                        p0->accumulateGrad(TensorMeta::broadcast(
                            p0->data_, incGrad, [](double value, double gradient) {
                                return (value * 2.0) * gradient;
                            }));
                    } else {
                        p0->accumulateGrad(TensorMeta::broadcast(
                            p0->data_, incGrad, [n](double value, double gradient) {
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
        Tensor out(TensorMeta::atan2(y.impl->data_, x.impl->data_),
                   detail::recordOperation(y.impl->requiresGrad || x.impl->requiresGrad), "atan2");
        if (out.impl->requiresGrad) {
            out.impl->prev = {y.impl, x.impl};
            out.impl->_backward = [](const TensorImpl& node, const TensorMeta& incoming) {
                const auto& y = node.prev[0];
                const auto& x = node.prev[1];
                if (y->requiresGrad) y->accumulateGrad(atan2Gradient(y->data_, x->data_, incoming, true));
                if (x->requiresGrad) x->accumulateGrad(atan2Gradient(y->data_, x->data_, incoming, false));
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
        impl->ensureGrad();
        impl->grad.updateAll(1.0);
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
        impl->data_.init(mode);
        zeroGrad();
        return *this;
    }

    template <typename Engine>
    Tensor& init(std::string_view mode, Engine& engine) {
        impl->data_.init(mode, engine);
        zeroGrad();
        return *this;
    }

    /**
     * @brief Retrieves the data of the tensor.
     */
    TensorMeta fetchData() const { return impl->data_; }

    /// Subtract a scaled, accumulated gradient in place after backward.
    /// If no gradient has been materialized, leave the data unchanged.
    void applyGradient(double learningRate) { impl->applyGradient(learningRate); }

    void updateData(TensorMeta updatedData) {
        if (!impl->data_.hasSameShape(updatedData)) {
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
        if (!impl->data_.hasSameShape(incGrad)) {
            throw std::invalid_argument("Gradient shape must match the tensor data shape");
        }
        impl->updateGrad(std::move(incGrad));
    }

   private:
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
        Tensor out(forward(impl->data_), detail::recordOperation(impl->requiresGrad), tag);
        if (out.impl->requiresGrad) {
            out.impl->prev = {impl};
            out.impl->_backward = [backward](const TensorImpl& node, const TensorMeta& incoming) {
                const auto& parent = node.prev[0];
                const auto& input = parent->data_.rawData;
                const auto& output = node.data_.rawData;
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
