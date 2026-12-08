# Networks and checkpoints

[API reference](../api.md) · [Quickstart](../quickstart.md)

## Network and Linear

Derive from `rash::nn::Network`. For a single input, override `Tensor forwardImpl(const Tensor& input, bool train)` and call the model as `model(input)` or `model.forward(input)`. The callback receives the supplied tensor by reference, including the entire batch from `TensorDataLoader`.

For multiple inputs, override `Tensor forwardImpl(Inputs inputs, bool train)` and call `model.forward({first, second})`. `Inputs` is a `std::initializer_list<Tensor>`. Existing list-based callbacks can still receive one tensor through either calling form.

### `train(), infer()`

**Parameters** Both take no arguments.

**Returns** Both return `void` and set the stored mode for the model and registered children. Training allows gradient recording. Inference suppresses recording, uses running BatchNorm statistics, and passes through Dropout.

```cpp
rash::nn::Linear model(2, 1);
model.train();
model.infer();
```

### `forward(input), operator()(input), forward(inputs)`

**Parameters** Pass one tensor or a list of tensors matching the subclass callback. An optional trailing `bool train` overrides the mode for one call. A callback can forward the supplied mode to its children.

**Returns** The model’s output `Tensor`. The stored mode is preserved by a single-call override.

```cpp
rash::nn::Linear model(2, 1);
rash::Tensor batch({3, 2});
auto a = model(batch);
auto b = model.forward(batch, false);
auto c = model.forward({batch});
```

### `addModule<Layer>(name, args...)`

**Parameters** From a subclass, pass a unique child name without dots and forward the layer constructor arguments.

**Returns** A reference to the registered child, owned by the parent.

```cpp
auto& layer = addModule<rash::nn::Linear>("hidden", 2, 4);  // in a subclass
```

### `registerBuffer(name, tensor), registerParameter(name, tensor)`

**Parameters** From a subclass, pass a unique name without dots and an initialized tensor. Enable gradient tracking for parameters and disable it for buffers.

**Returns** Both return `void`. Parameters participate in optimizer collection and checkpoints. Buffers participate in checkpoints.

```cpp
// In a subclass constructor
registerBuffer("running", rash::Tensor({2}));
registerParameter("scale", rash::Tensor({2}, true));
```

### `parameters(), namedParameters(), namedState()`

**Parameters** These take no arguments. They visit registered descendants in registration order and deduplicate shared handles by first registered path.

**Returns** `parameters()` collects trainable handles. `namedParameters()` includes their paths. `namedState()` also includes buffers and returns entries with `name`, `tensor`, and `buffer`.

```cpp
rash::nn::Linear model(2, 1);
auto parameters = model.parameters();
auto named = model.namedParameters();
auto state = model.namedState();
```

### `Linear(inFeatures, outFeatures), weight(), bias()`

**Parameters** Positive input and output feature counts. Pass an optional random engine as the third argument. The call takes a tensor with trailing dimension `inFeatures`. The accessors take no arguments.

**Returns** Forward returns shape `{..., outFeatures}`. The accessors return shared handles of shape `{inFeatures, outFeatures}` and `{outFeatures}`.

```cpp
rash::nn::Linear model(2, 1);
auto weight = model.weight();
auto bias = model.bias();
auto predictions = model(rash::Tensor({3, 2}));  // {3, 1}
```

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

### `saveModel(model, path)`

**Parameters** A constructed CPU network and a filesystem path with a writable parent directory.

**Returns** `void`. The call writes registered parameters and persistent buffers.

```cpp
rash::nn::Linear model(2, 1);
rash::nn::saveModel(model, "model.rash");
```

### `loadModel(model, path)`

**Parameters** A constructed CPU network with matching named parameter and buffer shapes, and a compatible checkpoint file.

**Returns** `void`. The call restores values in place and clears stored gradients.

```cpp
rash::nn::Linear model(2, 1);
rash::nn::loadModel(model, "model.rash");
```

Checkpoints store named parameters and persistent buffers, including BatchNorm running statistics. Names are matched independently of registration order. Shared tensors are stored once under their first registered name. `namedState()` lists registered state with shared handles.

Loading checks the file version, names, entry kinds, shapes, and element counts before updating the model. It preserves existing tensor handles and clears their gradients. Load before a new forward pass and select the model mode with `train()` or `infer()`. Construct the layer architecture separately and recreate the optimizer as needed. Checkpoints store model values rather than optimizer history, random generator state, or the recorded graph.

Saving writes to a temporary sibling location before renaming the finished file. The binary format is versioned and stores double values as little-endian IEEE 754 binary64.
