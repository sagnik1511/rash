#pragma once

#include <atomic>
#include <cstddef>
#include <functional>
#include <iostream>
#include <memory>
#include <memory_resource>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include "tensorMeta.hpp"

inline const char* bool2String(bool val) { return val ? "true" : "false"; }

namespace rash {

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
            if (node->_backward) node->_backward(*node, node->grad);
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
        }
    }

    TensorMeta fetchGrad() const { return hasGrad ? grad : TensorMeta(data_.shape()); }

    bool hasGradient() const { return hasGrad; }

    /**
     * @brief Resets gradients to zero.
     */
    void zeroGrad() {
        if (hasGrad) grad.updateAll(0.0);
    }

    /**
     * @brief Accumulates gradients, handling broadcasting where necessary.
     */
    void accumulateGrad(const TensorMeta& incGrad) {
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

    /**
     * @brief Updates the gradient with a new value.
     *
     * @param updGrad The new gradient value.
     */
    void updateGrad(TensorMeta updGrad) {
        grad = std::move(updGrad);
        hasGrad = true;
    }

    /**
     * @brief Updates the data with a new value.
     *
     * @param updData The new data value.
     */
    void updateData(TensorMeta updData) { data_ = std::move(updData); }

    void applyGradient(double learningRate) {
        if (!hasGrad) return;
        for (std::size_t i = 0; i < data_.rawData.size(); ++i) {
            const double scaledGradient = grad.rawData[i] * learningRate;
            data_.rawData[i] -= scaledGradient;
        }
    }

   private:
    bool hasGrad = false;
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
                os << tensor.impl->grad;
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
    std::vector<int> shape() { return impl->data_.shape(); }

    /**
     * @brief Adds two tensors.
     */
    Tensor operator+(const Tensor& other) {
        Tensor out(this->impl->data_ + other.impl->data_, this->impl->requiresGrad || other.impl->requiresGrad, "add");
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
    Tensor operator-() {
        Tensor out(-impl->data_, impl->requiresGrad, "neg");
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
    Tensor operator-(const Tensor& other) {
        Tensor out(this->impl->data_ - other.impl->data_, this->impl->requiresGrad || other.impl->requiresGrad, "sub");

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
    Tensor operator*(const Tensor& other) {
        Tensor out(this->impl->data_ * other.impl->data_, this->impl->requiresGrad || other.impl->requiresGrad, "mul");

        if (out.impl->requiresGrad) {
            out.impl->prev = {impl, other.impl};
            out.impl->_backward = [](const TensorImpl& node, const TensorMeta& incGrad) {
                const auto& p0 = node.prev[0];
                const auto& p1 = node.prev[1];

                if (p0->requiresGrad)
                    p0->accumulateGrad(incGrad * p1->data_);
                if (p1->requiresGrad)
                    p1->accumulateGrad(incGrad * p0->data_);
            };
        }

        return out;
    }

    /**
     * @brief Divides two tensors.
     */
    Tensor operator/(const Tensor& other) {
        Tensor out(impl->data_ / other.impl->data_, impl->requiresGrad || other.impl->requiresGrad, "div");

        if (out.impl->requiresGrad) {
            out.impl->prev = {impl, other.impl};
            out.impl->_backward = [](const TensorImpl& node, const TensorMeta& incGrad) {
                const auto& p0 = node.prev[0];
                const auto& p1 = node.prev[1];

                if (p0->requiresGrad)
                    p0->accumulateGrad(incGrad / p1->data_);
                if (p1->requiresGrad)
                    p1->accumulateGrad(-incGrad * (p0->data_ / (p1->data_ * p1->data_)));
            };
        }

        return out;
    }

    /**
     * @brief Greater than comparison of two tensors.
     */
    Tensor operator>(const Tensor& other) {
        Tensor out(impl->data_ > other.impl->data_, false, "gt");

        return out;
    }

    /**
     * @brief Greater than equals to comparison of two tensors.
     */
    Tensor operator>=(const Tensor& other) {
        Tensor out(impl->data_ >= other.impl->data_, false, "ge");

        return out;
    }

    /**
     * @brief Less than comparison of two tensors.
     */
    Tensor operator<(const Tensor& other) {
        Tensor out(impl->data_ < other.impl->data_, false, "lt");

        return out;
    }

    /**
     * @brief Less than equals to comparison of two tensors.
     */
    Tensor operator<=(const Tensor& other) {
        Tensor out(impl->data_ <= other.impl->data_, false, "le");

        return out;
    }

    /**
     * @brief Computes element-wise exponential of the tensor.
     */
    Tensor exp() {
        Tensor out(TensorMeta::exp(impl->data_), impl->requiresGrad, "exp");
        if (out.impl->requiresGrad) {
            out.impl->prev = {impl};
            out.impl->_backward = [expVal = out.impl->data_](const TensorImpl& node, const TensorMeta& incGrad) {
                node.prev[0]->accumulateGrad(incGrad * expVal);
            };
        }

        return out;
    }

    /**
     * @brief Returns the transpose of the tensor.
     */
    Tensor T() const {
        Tensor out(impl->data_.T(), impl->requiresGrad, "transpose");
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
        Tensor out(TensorMeta::matmul(t1.impl->data_, t2.impl->data_), t1.impl->requiresGrad || t2.impl->requiresGrad,
                   "matmul");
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

    /**
     *  @brief Computes power of a tensor
     */
    Tensor pow(int n) {
        Tensor out(TensorMeta::pow(impl->data_, n), impl->requiresGrad, "pow");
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
                        p0->accumulateGrad((TensorMeta::pow(p0->data_, double(n) - 1.0) * double(n)) * incGrad);
                    }
                }
            };
        }
        return out;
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
};

}  // namespace rash
