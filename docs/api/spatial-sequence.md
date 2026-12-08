# Convolution, attention, and sequence layers

[API reference](../api.md) · [Quickstart](../quickstart.md)

## Convolution, attention, BatchNorm, and Dropout

Include `rash/nn.hpp` for layers, activations, and optimizers in `rash::nn`. The full `rash/rash.hpp` include also provides them. These layers use the `rash::nn::` prefix and the same call convention as `Linear`. Use a family header for a narrow include.



Established names such as `rash::Network`, `rash::Linear`, and `rash::SGD` remain available.

### `Conv2d(inChannels, outChannels, kernel, stride = 1, padding = 0)`

**Parameters** Include `rash/nn/convolution/conv2d.hpp`. Channels, kernel, and stride are positive. Padding is nonnegative, and the padded extent must fit the kernel. Spatial parameters accept square integers or height-width pairs.

**Returns** An NCHW cross-correlation with `outChannels`. `weight()` and `bias()` take no arguments and return shared handles.

```cpp
rash::nn::Conv2d conv(1, 2, 3, 2, 1);
rash::Tensor input({4, 1, 8, 8});
auto output = conv(input);   // {4, 2, 4, 4}
auto filters = conv.weight();
auto bias = conv.bias();
```

### `MultiheadAttention(features, heads, causal = false)`

**Parameters** Include `rash/nn/attention/multihead.hpp`. Positive features must divide evenly into positive heads. Pass one `{N, tokens, features}` tensor for self-attention or three for query, key, and value. Key and value need matching token counts. Causal mode also requires equal query and key lengths.

**Returns** A tensor matching the query shape. Four registered projections are named query, key, value, and output.

```cpp
rash::nn::MultiheadAttention attention(8, 2, true);
rash::Tensor tokens({2, 5, 8});
auto self = attention(tokens);                         // {2, 5, 8}
auto cross = attention.forward({tokens, tokens, tokens});
```

### `BatchNorm(channels, epsilon = 1e-5, momentum = 0.1)`

**Parameters** Include `rash/nn/normalization/batchnorm.hpp`. Set positive channels, finite positive epsilon, and momentum in `[0, 1]`. Pass a nonempty `{N, C, ...}` tensor with matching channels.

**Returns** A normalized tensor of the input shape. Training uses batch statistics. Inference uses the stored statistics. The accessors take no arguments and return shared scale and bias or copied running statistics.

```cpp
rash::nn::BatchNorm norm(2);
rash::Tensor features({4, 2, 4, 4});
auto normalized = norm(features);
auto scale = norm.weight();
auto bias = norm.bias();
auto mean = norm.runningMean();
auto variance = norm.runningVariance();
```

### `Dropout(probability = 0.5), Dropout(probability, seed)`

**Parameters** Include `rash/nn/regularization/dropout.hpp`. Use a probability in `[0, 1]` and an optional random seed. Forward accepts an initialized tensor.

**Returns** A tensor of the same shape. Training zeroes dropped values and scales survivors. Inference passes values through.

```cpp
rash::nn::Dropout drop(0.25, 42);
rash::Tensor x({2, 4}, true);
auto masked = drop(x);
drop.infer();
auto original = drop(x);
```

For each Conv2d spatial axis, the output size is `floor((input + 2 * padding - kernel) / stride) + 1`. Filters perform cross-correlation, which keeps the kernel in its original orientation. Weights and biases can be initialized through the shared handles returned by `weight()` and `bias()`.

Attention accepts one input for self-attention or three inputs via `forward({query, key, value}, train)`. The tensors must share batch size and feature count. Key and value must share token count. Causal attention additionally requires equal query and key lengths and masks positions after the query. The score tensor has shape `[N, heads, queryTokens, keyTokens]`.

BatchNorm exposes trainable `weight()` and `bias()` handles and copies of its statistics through `runningMean()` and `runningVariance()`. Training uses population variance for normalization and updates the running variance with the unbiased estimate when a channel has more than one observation. A single observation contributes variance zero. The update weights the new estimate by `momentum`. Running statistics are outside the optimizer's parameter list.

Dropout accepts probabilities from zero through one. Zero preserves the input and one produces zeros with zero input gradients during training. A seeded layer owns its random engine. Evaluation consumes no random draws.

Kernel and stride dimensions must be positive, padding must be nonnegative, and the padded extent must fit the kernel. Attention requires positive feature and head counts, and at least one token. BatchNorm requires positive channels and finite positive epsilon, with momentum in `[0, 1]`.

```cpp
rash::nn::Conv2d conv(1, 2, 3, 2, 1);              // kernel 3, stride 2, padding 1
rash::nn::BatchNorm norm(2);                       // one scale and bias per channel
rash::nn::Dropout drop(0.25);
rash::Tensor image({4, 1, 8, 8});
auto feature = drop(norm(conv(image)));            // shape {4, 2, 4, 4}
```

```cpp
rash::nn::MultiheadAttention attention(8, 2, true); // 2 heads, 4 features per head
rash::Tensor tokens({2, 5, 8});
auto context = attention(tokens);                 // shape {2, 5, 8}
```

See the [layer tutorial](../tutorials/08-layers.md) for a convolution block and an attention example.

## Fold BatchNorm for inference

**Parameters** Pass a CPU `Linear`, `Conv1d`, or `Conv2d` and the directly following `BatchNorm` with matching output channels.

**Returns** A `std::unique_ptr` to an independent inference-only instance of the original layer type.

Call `rash::nn::foldBatchNorm(layer, norm)` from `rash/nn/normalization/fold_batchnorm.hpp` or `rash/nn.hpp` when a `Linear`, `Conv1d`, or `Conv2d` feeds directly into `BatchNorm`. It returns a `std::unique_ptr` to a layer of the same type with the learned affine transformation and running statistics folded into its weights and bias.

The result is an inference-only snapshot with no trainable parameters. The original layer and BatchNorm are independent of that snapshot, so changes to their values take effect in the folded layer when you build a new snapshot. Prepare it after training or checkpoint loading. A folded `Linear` accepts `[batch, features]`, where the last axis matches BatchNorm's channel axis. Keep the original layer for any branch that uses its pre-normalization output.

```cpp
rash::nn::Linear projection(4, 2);
rash::nn::BatchNorm norm(2);
auto folded = rash::nn::foldBatchNorm(projection, norm);
rash::Tensor features({3, 4});
auto result = (*folded)(features); // shape {3, 2}, with no backward graph
```

The source layer's output channels must equal the BatchNorm channel count. Build the folded layer from CPU state after updating its running statistics.

## Conv1d and recurrent layers

### `Conv1d(inChannels, outChannels, kernelSize, stride = 1, padding = 0)`

**Parameters** Include `rash/nn/convolution/conv1d.hpp`. Positive channels, kernel, and stride, and nonnegative padding. The padded temporal extent must fit one kernel.

**Returns** A cross-correlation tensor shaped `{N, outChannels, outL}`. Weight and bias accessors return shared handles.

```cpp
rash::nn::Conv1d conv(2, 4, 3, 1, 1);
rash::Tensor signal({3, 2, 10});
auto filtered = conv(signal);  // {3, 4, 10}
auto filters = conv.weight();
auto bias = conv.bias();
```

### `Rnn(inputSize, hiddenSize)`

**Parameters** Include `rash/nn/recurrent/rnn.hpp`. Positive input and hidden widths, a `{N, T, inputSize}` sequence with at least one timestep, and optionally an initial hidden tensor shaped `{N, hiddenSize}`.

**Returns** The tanh hidden sequence shaped `{N, T, hiddenSize}`.

```cpp
rash::nn::Rnn rnn(4, 6);
rash::Tensor sequence({3, 10, 4}), hidden({3, 6});
auto output = rnn.forward({sequence, hidden});  // {3, 10, 6}
```

### `Lstm(inputSize, hiddenSize), forwardWithState()`

**Parameters** Include `rash/nn/recurrent/lstm.hpp`. Use positive widths and input shape `{N, T, inputSize}`. Optionally supply an initial hidden state, or both hidden and cell states, of shape `{N, hiddenSize}`.

**Returns** Normal forward returns the hidden sequence. `forwardWithState()` returns a `Lstm::Result` with `sequence`, final `hidden`, and final `cell` tensors.

```cpp
rash::nn::Lstm lstm(4, 6);
rash::Tensor sequence({3, 10, 4}), hidden({3, 6}), cell({3, 6});
auto output = lstm(sequence);  // {3, 10, 6}
auto fromZeros = lstm.forwardWithState(sequence);
auto fromState = lstm.forwardWithState(sequence, hidden, cell);
```

### `Gru(inputSize, hiddenSize)`

**Parameters** Include `rash/nn/recurrent/gru.hpp`. Positive widths and a nonempty sequence shaped `{N, T, inputSize}`. The optional hidden input is `{N, hiddenSize}`.

**Returns** The gated hidden sequence shaped `{N, T, hiddenSize}`.

```cpp
rash::nn::Gru gru(4, 6);
rash::Tensor sequence({3, 10, 4}), hidden({3, 6});
auto output = gru(sequence);                      // {3, 10, 6}
auto warmStart = gru.forward({sequence, hidden});
```

### `inputWeight(), hiddenWeight(), inputBias(), hiddenBias()`

**Parameters** The recurrent parameter accessors take no arguments.

**Returns** Shared handles for input and recurrent projections and their biases. The gate packing differs by recurrent layer.

```cpp
rash::nn::Lstm lstm(4, 6);
auto inputWeight = lstm.inputWeight();
auto hiddenWeight = lstm.hiddenWeight();
auto inputBias = lstm.inputBias();
auto hiddenBias = lstm.hiddenBias();
```

`Conv1d` performs cross-correlation with zero padding and produces `outL = floor((L + 2 * padding - kernelSize) / stride) + 1`. Kernel and stride must be positive. Padding must be nonnegative, and the padded input must fit one kernel. The trainable `weight()` and `bias()` have shapes `[outChannels, inChannels, kernelSize]` and `[outChannels]`. Backward accumulates contributions from all windows that touch each input value or filter coefficient.

The recurrent layers run one forward direction and require at least one timestep. Each call starts with zeros unless you pass explicit states. Use `layer.forward({sequence, hidden})` for any of the three or `lstm.forward({sequence, hidden, cell})` for both Lstm states. Each supplied state has shape `[N, hiddenSize]`. The ordinary call returns the hidden sequence, and its last timestep is the final hidden state. `lstm.forwardWithState(sequence)` and `lstm.forwardWithState(sequence, hidden, cell)` return `sequence`, `hidden`, and `cell` tensors in a `Lstm::Result`. Combine any losses on those outputs before calling backward once. Use `train()` or `infer()` to set the mode.

`Rnn` uses tanh. `Lstm` packs the input, forget, candidate, and output gates in that order. `Gru` packs reset, update, and candidate gates and applies the reset gate after the recurrent candidate projection, including its hidden bias. See [PyTorch’s GRU equations](https://docs.pytorch.org/docs/2.15/generated/torch.nn.GRU.html). The registered `inputWeight()` and `hiddenWeight()` tensors have shapes `[inputSize, gates * hiddenSize]` and `[hiddenSize, gates * hiddenSize]`. The two biases have shape `[gates * hiddenSize]`. All four handles participate in optimizers and model checkpoints. Backward traverses time in reverse and differentiates the sequence input, supplied states, and parameters when they track gradients.

```cpp
rash::nn::Conv1d convolution(2, 4, 3, 1, 1);
rash::Tensor signal({3, 2, 10});
auto filtered = convolution(signal);          // {3, 4, 10} as batch, channels, time

rash::nn::Lstm lstm(4, 6);
auto state = lstm.forwardWithState(filtered.permute({0, 2, 1}));
                                             // sequence {3, 10, 6}
                                             // hidden and cell {3, 6} each
```

See the [sequence tutorial](../tutorials/08-layers.md#train-a-signal-sequence-model) for convolution followed by recurrence and the [backward-through-time walkthrough](../tutorials/08-layers.md#backpropagate-through-time) for the hidden and cell gradient paths.
