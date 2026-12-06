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

namespace rash {

/// Owns child layers and exposes their trainable tensors.
class Network {
   public:
    using Inputs = std::initializer_list<Tensor>;
    using NamedParameter = std::pair<std::string, Tensor>;

    virtual ~Network() = default;
    Network(const Network&) = delete;
    Network& operator=(const Network&) = delete;

    Tensor forward(Inputs inputs, bool train) {
        if (train && detail::recordingGradients) return forwardImpl(inputs, true);

        const detail::InferenceGuard guard;
        auto result = forwardImpl(inputs, false);
        // A passthrough can return a tensor that was tracked before this call.
        if (result.impl->requiresGrad) return Tensor(result.fetchData(), false, result.impl->tag);
        return result;
    }

    Tensor operator()(const Tensor& input, bool train) { return forward({input}, train); }

    std::vector<Tensor> parameters() const {
        std::vector<Tensor> output;
        std::unordered_set<const TensorImpl*> seen;
        collectParameters({}, seen, [&](const std::string&, const Tensor& tensor) { output.push_back(tensor); }, false);
        return output;
    }

    std::vector<NamedParameter> namedParameters() const {
        std::vector<NamedParameter> output;
        std::unordered_set<const TensorImpl*> seen;
        const auto append = [&](const std::string& name, const Tensor& tensor) { output.emplace_back(name, tensor); };
        collectParameters({}, seen, append, true);
        return output;
    }

   protected:
    Network() = default;

    virtual Tensor forwardImpl(Inputs inputs, bool train) = 0;

    template <typename Child, typename... Args>
    Child& addModule(std::string name, Args&&... args) {
        static_assert(std::is_base_of_v<Network, Child>, "Child layers must derive from rash::Network");
        validateName(name);
        auto child = std::make_unique<Child>(std::forward<Args>(args)...);
        auto& layer = *child;
        entries_.push_back({std::move(name), std::move(child)});
        return layer;
    }

    void registerParameter(std::string name, const Tensor& parameter) {
        validateName(name);
        if (!parameter.impl || !parameter.impl->requiresGrad) {
            throw std::invalid_argument("Network parameters must track gradients");
        }
        entries_.push_back({std::move(name), parameter});
    }

   private:
    struct Entry {
        std::string name;
        std::variant<Tensor, std::unique_ptr<Network>> value;
    };

    std::vector<Entry> entries_;

    void validateName(const std::string& name) const {
        if (name.empty() || name.find('.') != std::string::npos) {
            throw std::invalid_argument("Network names must be nonempty and contain no dots");
        }
        if (std::any_of(entries_.begin(), entries_.end(), [&](const Entry& entry) { return entry.name == name; })) {
            throw std::invalid_argument("Duplicate network entry: " + name);
        }
    }

    template <typename Visit>
    void collectParameters(const std::string& prefix, std::unordered_set<const TensorImpl*>& seen,
                           const Visit& visit, bool named) const {
        for (const auto& entry : entries_) {
            if (const auto* tensor = std::get_if<Tensor>(&entry.value)) {
                if (seen.insert(tensor->impl.get()).second) {
                    visit(named ? prefix + entry.name : std::string{}, *tensor);
                }
            } else {
                const auto& child = std::get<std::unique_ptr<Network>>(entry.value);
                child->collectParameters(named ? prefix + entry.name + "." : std::string{}, seen, visit, named);
            }
        }
    }
};

}  // namespace rash

namespace rash::nn {

using ::rash::Network;

}  // namespace rash::nn
