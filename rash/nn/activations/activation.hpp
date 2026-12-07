#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <utility>

#include "../../tensor.hpp"

namespace rash {
/**
 * @brief Abstract base class for activation functions.
 */
class Activation {
   public:
    /**
     * @brief Applies the activation function to the input tensor.
     *
     * @param t The input tensor.
     * @return The output tensor after applying the activation function.
     */
    virtual Tensor forward(const Tensor& t) = 0;

    /**
     * @brief General destructor for the Activation class.
     */
    virtual ~Activation() = default;

    /**
     * @brief Applies the activation function to the input tensor.
     *
     * @param t The input tensor.
     * @return The output tensor after applying the activation function.
     */
    Tensor operator()(const Tensor& t) { return forward(t); }
};

/**
 * @brief ReLU (Rectified Linear Unit) activation function.
 *
 * This class implements the ReLU activation function, which is defined as:
 * f(x) = max(0, x)
 */
class ReLU : public Activation {
#ifdef RASH_ENABLE_CUDA
    Tensor cudaForward(const Tensor& input) {
        const auto& values = input.impl->deviceData();
        const bool track = detail::recordOperation(input.impl->requiresGrad);
        detail::cuda::Buffer output(values.device(), values.size());
        // One saved byte per element makes the derivative independent of changes to the output.
        const auto words = (values.size() + sizeof(double) - 1) / sizeof(double);
        auto mask = track ? std::make_shared<detail::cuda::Buffer>(values.device(), words) : nullptr;
        detail::cuda::relu(values, output, mask.get());
        auto result = Tensor::fromDevice(input.shape(), std::move(output), track, "relu");
        if (track) {
            result.impl->prev = {input.impl};
            result.impl->setCudaBackward([mask = std::move(mask)](const TensorImpl& node, const detail::cuda::Buffer& incoming) {
                detail::cuda::Buffer gradient(incoming.device(), incoming.size());
                detail::cuda::reluBackward(*mask, incoming, gradient);
                node.prev[0]->accumulateDeviceGradient(std::move(gradient));
            });
        }
        return result;
    }
#endif
    /**
     * @brief Applies the ReLU activation function to the input tensor.
     *
     * @param t The input tensor.
     * @return The output tensor after applying the ReLU activation function.
     */
    virtual Tensor forward(const Tensor& t) override {
#ifdef RASH_ENABLE_CUDA
        if (t.device_idx() >= 0) return cudaForward(t);
#endif
        const auto& input = t.impl->hostData();
        if (!detail::recordOperation(t.impl->requiresGrad)) {
            return Tensor(TensorMeta::transform(input, [](double value) { return value < 0.0 ? 0.0 : value; }),
                          false, "relu");
        }

        std::vector<bool> mask;
        mask.reserve(input.rawData.size());
        TensorMeta values(input.shape());
        for (std::size_t i = 0; i < input.rawData.size(); ++i) {
            const double value = input.rawData[i];
            const bool positive = value > 0.0;
            mask.push_back(positive);
            values.rawData[i] = value < 0.0 ? 0.0 : value;
        }

        Tensor out(std::move(values), true, "relu");
        out.impl->prev = {t.impl};
        out.impl->_backward = [mask = std::move(mask)](const TensorImpl& node, const TensorMeta& incGrad) {
            TensorMeta grad(incGrad.shape());
            for (std::size_t i = 0; i < mask.size(); ++i) {
                grad.rawData[i] = mask[i] ? incGrad.rawData[i] : 0.0;
            }
            node.prev[0]->accumulateGrad(std::move(grad));
        };
        return out;
    }

   public:
    ReLU() = default;
};

namespace detail {

template <typename Forward, typename Derivative>
Tensor pointwiseActivation(const Tensor& t, const char* tag, Forward forward, Derivative derivative) {
    Tensor out(TensorMeta::transform(t.impl->hostData(), forward), recordOperation(t.impl->requiresGrad), tag);
    if (out.impl->requiresGrad) {
        out.impl->prev = {t.impl};
        out.impl->_backward = [derivative](const TensorImpl& node, const TensorMeta& incoming) {
            const auto& parent = node.prev[0];
            const auto& input = parent->hostData().rawData;
            const auto& output = node.hostData().rawData;
            TensorMeta grad(incoming.shape());
            for (std::size_t i = 0; i < grad.rawData.size(); ++i) {
                grad.rawData[i] = incoming.rawData[i] * derivative(input[i], output[i]);
            }
            parent->accumulateGrad(std::move(grad));
        };
    }
    return out;
}

}  // namespace detail

/// Logistic sigmoid with an overflow-safe exponential.
class Sigmoid : public Activation {
   public:
    Tensor forward(const Tensor& t) override {
        return detail::pointwiseActivation(
            t, "sigmoid",
            [](double value) {
                const double expValue = std::exp(-std::abs(value));
                return (value >= 0.0 ? 1.0 : expValue) / (1.0 + expValue);
            },
            [](double, double output) { return output * (1.0 - output); });
    }
};

/// Elementwise hyperbolic tangent.
class Tanh : public Activation {
   public:
    Tensor forward(const Tensor& t) override {
        return detail::pointwiseActivation(
            t, "tanh", [](double value) { return std::tanh(value); },
            [](double, double output) { return 1.0 - output * output; });
    }
};

/// Linear with a configurable slope on the negative side.
class LeakyReLU : public Activation {
   public:
    explicit LeakyReLU(double negativeSlope = 0.01) : negativeSlope_(negativeSlope) {}

    Tensor forward(const Tensor& t) override {
        const double slope = negativeSlope_;
        return detail::pointwiseActivation(
            t, "leaky_relu", [slope](double value) { return value > 0.0 ? value : slope * value; },
            [slope](double input, double) { return input > 0.0 ? 1.0 : slope; });
    }

   private:
    double negativeSlope_;
};

/// Normalize logits along one axis, defaulting to the last axis.
class Softmax : public Activation {
   public:
    explicit Softmax(int axis = -1) : axis_(axis) {}

    Tensor forward(const Tensor& t) override {
        const auto& input = t.impl->hostData();
        const int axis = axis_ < 0 ? axis_ + input.ndim() : axis_;
        if (axis < 0 || axis >= input.ndim()) {
            throw std::out_of_range("Softmax axis is out of range");
        }

        auto shape = input.shape();
        Slices slices{static_cast<std::size_t>(shape[axis]), 1};
        for (int dim = axis + 1; dim < input.ndim(); ++dim) {
            slices.stride *= shape[dim];
        }
        TensorMeta values(std::move(shape));
        slices.forEach(values.rawData.size(), [&](std::size_t start) {
            double maxValue = input.rawData[start];
            for (std::size_t i = 1; i < slices.extent; ++i) {
                maxValue = std::max(maxValue, input.rawData[start + i * slices.stride]);
            }

            double sum = 0.0;
            for (std::size_t i = 0; i < slices.extent; ++i) {
                const auto index = start + i * slices.stride;
                values.rawData[index] = std::exp(input.rawData[index] - maxValue);
                sum += values.rawData[index];
            }

            for (std::size_t i = 0; i < slices.extent; ++i) {
                values.rawData[start + i * slices.stride] /= sum;
            }
        });

        Tensor out(std::move(values), detail::recordOperation(t.impl->requiresGrad), "softmax");
        if (out.impl->requiresGrad) {
            out.impl->prev = {t.impl};
            out.impl->_backward = [slices](const TensorImpl& node, const TensorMeta& incoming) {
                const auto& probabilities = node.hostData().rawData;
                TensorMeta grad(incoming.shape());
                slices.forEach(probabilities.size(), [&](std::size_t start) {
                    double weightedGrad = 0.0;
                    for (std::size_t i = 0; i < slices.extent; ++i) {
                        const auto index = start + i * slices.stride;
                        weightedGrad += incoming.rawData[index] * probabilities[index];
                    }
                    for (std::size_t i = 0; i < slices.extent; ++i) {
                        const auto index = start + i * slices.stride;
                        grad.rawData[index] = probabilities[index] * (incoming.rawData[index] - weightedGrad);
                    }
                });
                node.prev[0]->accumulateGrad(std::move(grad));
            };
        }
        return out;
    }

   private:
    struct Slices {
        std::size_t extent;
        std::size_t stride;

        template <typename Function>
        void forEach(std::size_t size, Function function) const {
            if (size == 0) return;

            // In row-major storage adjacent slices are interleaved by the inner stride.
            const std::size_t blockSize = extent * stride;
            for (std::size_t block = 0; block < size; block += blockSize) {
                for (std::size_t offset = 0; offset < stride; ++offset) {
                    function(block + offset);
                }
            }
        }
    };

    int axis_;
};

}  // namespace rash

namespace rash::nn {

using ::rash::Activation;
using ::rash::ReLU;
using ::rash::Sigmoid;
using ::rash::Tanh;
using ::rash::LeakyReLU;
using ::rash::Softmax;

}  // namespace rash::nn
