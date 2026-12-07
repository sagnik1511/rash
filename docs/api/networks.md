# Networks and checkpoints

[API reference](../api.md) · [Quickstart](../quickstart.md)

## Network and Linear

Derive from `rash::nn::Network`. For a single input, override `Tensor forwardImpl(const Tensor& input, bool train)` and call the model as `model(input)` or `model.forward(input)`. The callback receives the supplied tensor by reference, including the entire batch from `TensorDataLoader`.

For multiple inputs, override `Tensor forwardImpl(Inputs inputs, bool train)` and call `model.forward({first, second})`. `Inputs` is a `std::initializer_list<Tensor>`. Existing list-based callbacks can still receive one tensor through either calling form.

| API | Behavior |
| --- | --- |
| `model.train()` | Sets training mode for subsequent calls on the model and its registered descendants. New networks start in training mode. Call `loss.backward()` to accumulate gradients. |
| `model.infer()` | Sets inference mode for subsequent calls on the model and its registered descendants. Forward skips recording, BatchNorm uses running statistics, and Dropout passes activations through. |
| `model(input)`, `model.forward(input)`, `model.forward({first, second})` | Runs forward in the stored mode. |
| `model.forward(input, true)`, `model(input, false)` | Supplies the mode for a single call while preserving the stored mode. A callback can pass its `train` argument to children when it needs to forward that explicit override. |
| `addModule<Layer>(name, args...)` | In a subclass, constructs and owns a child layer and returns a reference to it. Reusing that reference in forward shares the layer's parameters. |
| `registerBuffer(name, tensor)` | In a subclass, registers an initialized, untracked tensor as persistent model state. Buffers stay out of `parameters()`. |
| `registerParameter(name, tensor)` | In a subclass, registers a trainable tensor owned by the layer. Built-in layers register their own parameters. |
| `parameters()`, `namedParameters()` | Collect trainable handles recursively in registration order. Shared tensors appear once, and names use the first registered path, such as `hidden.weight`. |
| `namedState()` | Returns registered parameters and persistent buffers recursively as entries with `name`, `tensor`, and `buffer` fields. The tensor is a shared handle, and shared state appears once under its first registered path. |

`rash::nn::Linear(inFeatures, outFeatures)` applies `input × weight + bias` over the last axis. It accepts one input of shape `{..., inFeatures}` and returns `{..., outFeatures}`. The layer initializes weights uniformly within ±1/√inFeatures and biases to zero. Pass a seeded random engine as the third constructor argument to set the draw sequence. `weight()` and `bias()` return shared tensor handles for inspection or initialization.

Both Linear feature counts must be positive. Its weight has shape `{inFeatures, outFeatures}`, and its bias has shape `{outFeatures}`. The trailing input dimension must match `inFeatures`, while all leading axes carry through to the result.

```cpp
#include <vector>
#include "rash/nn.hpp"

class Head final : public rash::nn::Network {
public:
    Head() : projection_(addModule<rash::nn::Linear>("projection", 2, 1)) {
        projection_.weight().updateData(rash::TensorMeta({2, 3}, {2, 1}));
        projection_.bias().updateData(rash::TensorMeta({1}, {1}));
    }

private:
    rash::nn::Linear& projection_;

    rash::Tensor forwardImpl(const rash::Tensor& input, bool) override {
        return projection_(input);
    }
};

int main() {
    Head model;
    model.infer();
    const rash::Tensor batch({1, 2, 3, 4}, {2, 2}, false, "batch");
    const auto predictions = model(batch).detach(); // shape {2, 1}, values {9, 19}
    return predictions.rawData == std::vector<double>{9, 19} ? 0 : 1;
}
```

Registered names must be unique within the parent and cannot contain dots. Register parameters with gradient tracking enabled and buffers with tracking disabled. For a state-owning model on CUDA, see [device transfers](devices.md).

See the [training tutorial](../tutorials/04-training.md) for a complete subclass and both forward modes.

## Save and load a checkpoint

Include `rash/nn/checkpoint.hpp` or `rash/nn.hpp`. Save a constructed network with `rash::nn::saveModel(model, path)`. Then use `rash::nn::loadModel(model, path)` on a separately constructed model with the same architecture and configuration.

```cpp
rash::nn::Linear trained(2, 1);
trained.weight().updateData(rash::TensorMeta({2, 3}, {2, 1}));
rash::nn::saveModel(trained, "model.rash");

rash::nn::Linear restored(2, 1);
rash::nn::loadModel(restored, "model.rash");
// restored.weight().detach().rawData contains {2, 3}.
```

| Call | Parameters and constraints | Result |
| --- | --- | --- |
| `saveModel(model, path)` | A constructed CPU network and a filesystem path with a writable parent directory. | Returns `void` and writes the registered state to the checkpoint file. |
| `loadModel(model, path)` | A constructed CPU network with matching named parameter and buffer shapes, and a compatible checkpoint file. | Returns `void` and updates the existing registered tensors in place. |

Checkpoints store named parameters and persistent buffers, including BatchNorm running statistics. Names are matched independently of registration order. Shared tensors are stored once under their first registered name. `namedState()` lists registered state with shared handles.

Loading checks the file version, names, entry kinds, shapes, and element counts before updating the model. It preserves existing tensor handles and clears their gradients. Load before a new forward pass and select the model mode with `train()` or `infer()`. Construct the layer architecture separately and recreate the optimizer as needed. Checkpoints store model values rather than optimizer history, random generator state, or the recorded graph.

Saving writes to a temporary sibling location before renaming the finished file. The binary format is versioned and stores double values as little-endian IEEE 754 binary64.
