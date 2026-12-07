#pragma once

#ifdef RASH_ENABLE_CUDA
#include <optional>

#include "../backend/cuda_layers.hpp"
#include "../tensor.hpp"

namespace rash::nn::device_detail {

namespace cuda = rash::detail::cuda;
using Parents = std::vector<std::shared_ptr<TensorImpl>>;

inline void requireDevice(int device, std::initializer_list<const Tensor*> tensors) {
    for (const auto* tensor : tensors) {
        if (tensor && tensor->device_idx() != device) {
            throw std::invalid_argument("Layer inputs, parameters and buffers must use the same device");
        }
    }
}

inline const cuda::Buffer* values(const Tensor* tensor) {
    return tensor ? &tensor->impl->deviceData() : nullptr;
}

template <class Forward, class Backward>
Tensor layer(std::vector<int> shape, int device, const char* tag, Parents parents,
             Forward forward, Backward backward) {
    bool track = false;
    for (const auto& parent : parents) track |= parent->requiresGrad;
    track = detail::recordOperation(track);
    cuda::Buffer output(device, TensorImpl::checkedElements(shape));
    forward(output, track);
    auto result = Tensor::fromDevice(std::move(shape), std::move(output), track, tag);
    if (track) {
        result.impl->prev = std::move(parents);
        result.impl->setCudaBackward(std::move(backward));
    }
    return result;
}

class Gradients {
public:
    explicit Gradients(const Parents& parents) : parents_(parents), gradients_(parents.size()) {
        for (std::size_t i = 0; i < parents.size(); ++i) {
            if (!parents[i]->requiresGrad) continue;
            const auto& data = parents[i]->deviceData();
            gradients_[i].emplace(data.device(), data.size());
        }
    }

    cuda::Buffer* operator[](std::size_t index) {
        return index < gradients_.size() && gradients_[index] ? &*gradients_[index] : nullptr;
    }

    void accumulate() {
        for (std::size_t i = 0; i < parents_.size(); ++i) {
            if (gradients_[i]) parents_[i]->accumulateDeviceGradient(std::move(*gradients_[i]));
        }
    }

private:
    const Parents& parents_;
    std::vector<std::optional<cuda::Buffer>> gradients_;
};

template <class Forward, class Backward>
Tensor unary(const Tensor& input, std::vector<int> shape, const char* tag, Forward forward, Backward backward) {
    return layer(std::move(shape), input.device_idx(), tag, {input.impl}, forward,
                 [backward](const TensorImpl& node, const cuda::Buffer& incoming) {
        Gradients gradients(node.prev);
        if (auto* dx = gradients[0]) backward(node, incoming, *dx);
        gradients.accumulate();
    });
}

inline Tensor spatial(const Tensor& input, std::vector<int> shape, cuda::Spatial layout,
                      cuda::SpatialTransform kind, const char* tag) {
    auto winners = kind == cuda::SpatialTransform::maxPool ? std::make_shared<cuda::Buffer>() : nullptr;
    return unary(input, std::move(shape), tag,
                 [&](cuda::Buffer& output, bool track) {
        if (track && winners) {
            const auto bytes = output.size() * sizeof(int);
            *winners = cuda::Buffer(output.device(), (bytes + sizeof(double) - 1) / sizeof(double));
        }
        cuda::spatialForward(input.impl->deviceData(), output, winners.get(), layout, kind);
    }, [layout, kind, winners](const TensorImpl&, const cuda::Buffer& incoming, cuda::Buffer& dx) {
        cuda::spatialBackward(incoming, dx, winners.get(), layout, kind);
    });
}
}  // namespace rash::nn::device_detail
#endif
