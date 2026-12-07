#pragma once

#include <algorithm>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include "../tensor.hpp"
#include "device_layer.hpp"

namespace rash {

/// Owns child layers and exposes their trainable tensors.
class Network {
   public:
    using Inputs = std::initializer_list<Tensor>;
    using NamedParameter = std::pair<std::string, Tensor>;
    struct NamedState {
        std::string name;
        Tensor tensor;
        bool buffer;
    };

    virtual ~Network() = default;
    Network(const Network&) = delete;
    Network& operator=(const Network&) = delete;

    /// Set the mode for this network and its registered children.
    void train() noexcept { setTraining(true); }
    void infer() noexcept { setTraining(false); }

    Tensor forward(const Tensor& input) { return forward(input, training_); }
    Tensor forward(Inputs inputs) { return forward(inputs, training_); }

    Tensor forward(const Tensor& input, bool train) {
        return runForward(train, [&](bool mode) { return forwardImpl(input, mode); });
    }

    Tensor forward(Inputs inputs, bool train) {
        if (inputs.size() == 1) return forward(*inputs.begin(), train);
        return runForward(train, [&](bool mode) { return forwardImpl(inputs, mode); });
    }

    Tensor operator()(const Tensor& input) { return forward(input); }
    Tensor operator()(const Tensor& input, bool train) { return forward(input, train); }

    /// Move all registered parameters and buffers, including child state, to a CUDA GPU.
    Network& to_gpu(int deviceIndex = 0) {
        TensorImpl::validateGpuIndex(deviceIndex);
#ifdef RASH_ENABLE_CUDA
        transferTo(deviceIndex);
#endif
        return *this;
    }

    /// Move all registered parameters and buffers, including child state, to CPU memory.
    Network& to_cpu() {
#ifdef RASH_ENABLE_CUDA
        transferTo(-1);
#endif
        return *this;
    }

    std::vector<Tensor> parameters() const {
        std::vector<Tensor> output;
        std::unordered_set<const TensorImpl*> seen;
        collectState<false>({}, seen, [&](const std::string&, const Tensor& tensor, bool) { output.push_back(tensor); }, false);
        return output;
    }

    std::vector<NamedParameter> namedParameters() const {
        std::vector<NamedParameter> output;
        std::unordered_set<const TensorImpl*> seen;
        const auto append = [&](const std::string& name, const Tensor& tensor, bool) { output.emplace_back(name, tensor); };
        collectState<false>({}, seen, append, true);
        return output;
    }

    /// Shared handles for the registered parameters and persistent buffers.
    std::vector<NamedState> namedState() const {
        std::vector<NamedState> output;
        std::unordered_set<const TensorImpl*> seen;
        collectState<true>({}, seen, [&](const std::string& name, const Tensor& tensor, bool buffer) {
            output.push_back({name, tensor, buffer});
        }, true);
        return output;
    }

   protected:
    Network() = default;

    // List-based modules can still accept a single tensor through their existing callback.
    virtual Tensor forwardImpl(const Tensor& input, bool train) {
        return forwardImpl(Inputs{input}, train);
    }

    virtual Tensor forwardImpl(Inputs, bool) {
        throw std::invalid_argument("Network has no forward implementation for this input count");
    }

    template <typename Child, typename... Args>
    Child& addModule(std::string name, Args&&... args) {
        static_assert(std::is_base_of_v<Network, Child>, "Child layers must derive from rash::Network");
        validateName(name);
        auto child = std::make_unique<Child>(std::forward<Args>(args)...);
        auto& layer = *child;
        static_cast<Network&>(layer).setTraining(training_);
        entries_.push_back({std::move(name), std::move(child)});
        return layer;
    }

    void registerParameter(std::string name, const Tensor& parameter) {
        validateName(name);
        if (!parameter.impl || !parameter.impl->requiresGrad) {
            throw std::invalid_argument("Network parameters must track gradients");
        }
        entries_.push_back({std::move(name), State{parameter, false}});
    }

    void registerBuffer(std::string name, const Tensor& buffer) {
        validateName(name);
        if (!buffer.impl || buffer.impl->requiresGrad) {
            throw std::invalid_argument("Network buffers must be initialized and untracked");
        }
        entries_.push_back({std::move(name), State{buffer, true}});
    }

    bool trainingMode() const noexcept { return training_; }

    template <typename Forward>
    Tensor runForward(bool train, Forward run) {
        if (train && detail::recordingGradients) return run(true);

        const detail::InferenceGuard guard;
        auto result = run(false);
        // A passthrough can return a tensor that was tracked before this call.
        if (result.impl->requiresGrad) {
#ifdef RASH_ENABLE_CUDA
            if (result.device_idx() >= 0) {
                detail::cuda::Buffer values(result.device_idx(), result.impl->deviceData().size());
                detail::cuda::copy(result.impl->deviceData(), values);
                return Tensor::fromDevice(result.shape(), std::move(values), false, result.impl->tag);
            }
#endif
            return Tensor(result.fetchData(), false, result.impl->tag);
        }
        return result;
    }

   private:
#ifdef RASH_ENABLE_CUDA
    void transferTo(int deviceIndex) {
        std::vector<std::pair<TensorImpl*, TensorImpl::Transfer>> transfers;
        std::unordered_set<const TensorImpl*> seen;
        collectState<true>({}, seen, [&](const std::string&, const Tensor& tensor, bool) {
            if (tensor.device_idx() != deviceIndex) {
                transfers.emplace_back(tensor.impl.get(), tensor.impl->prepareTransfer(deviceIndex));
            }
        }, false);
        for (auto& [tensor, transfer] : transfers) tensor->commitTransfer(std::move(transfer));
    }
#endif

    struct State {
        Tensor tensor;
        bool buffer;
    };

    struct Entry {
        std::string name;
        std::variant<State, std::unique_ptr<Network>> value;
    };

    std::vector<Entry> entries_;
    bool training_ = true;

    void setTraining(bool mode) noexcept {
        training_ = mode;
        for (auto& entry : entries_) {
            if (auto* child = std::get_if<std::unique_ptr<Network>>(&entry.value)) {
                (*child)->setTraining(mode);
            }
        }
    }

    void validateName(const std::string& name) const {
        if (name.empty() || name.find('.') != std::string::npos) {
            throw std::invalid_argument("Network names must be nonempty and contain no dots");
        }
        if (std::any_of(entries_.begin(), entries_.end(), [&](const Entry& entry) { return entry.name == name; })) {
            throw std::invalid_argument("Duplicate network entry: " + name);
        }
    }

    template <bool IncludeBuffers, typename Visit>
    void collectState(const std::string& prefix, std::unordered_set<const TensorImpl*>& seen,
                      const Visit& visit, bool named) const {
        for (const auto& entry : entries_) {
            if (const auto* state = std::get_if<State>(&entry.value)) {
                if constexpr (!IncludeBuffers) {
                    if (state->buffer) continue;
                }
                if (seen.insert(state->tensor.impl.get()).second) {
                    visit(named ? prefix + entry.name : std::string{}, state->tensor, state->buffer);
                }
            } else {
                const auto& child = std::get<std::unique_ptr<Network>>(entry.value);
                child->collectState<IncludeBuffers>(named ? prefix + entry.name + "." : std::string{}, seen, visit, named);
            }
        }
    }
};

}  // namespace rash

namespace rash::nn {

using ::rash::Network;

}  // namespace rash::nn
