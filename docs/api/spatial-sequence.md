# Convolution, attention, and sequence layers

[API reference](../api.md) · [Quickstart](../quickstart.md)

## Convolution, attention, BatchNorm, and Dropout

Include `rash/nn.hpp` for layers, activations, and optimizers in `rash::nn`. The full `rash/rash.hpp` include also provides them. These layers use the `rash::nn::` prefix and the same call convention as `Linear`. Use a family header for a narrow include.

| Layer | Header |
| --- | --- |
| `MultiheadAttention` | `rash/nn/attention/multihead.hpp` |
| `Conv2d` | `rash/nn/convolution/conv2d.hpp` |
| `BatchNorm` | `rash/nn/normalization/batchnorm.hpp` |
| `Dropout` | `rash/nn/regularization/dropout.hpp` |

Established names such as `rash::Network`, `rash::Linear`, and `rash::SGD` remain available.

| Layer | Input and output | Parameters and mode |
| --- | --- | --- |
| `Conv2d(inChannels, outChannels, kernel, stride = 1, padding = 0)` | `[N, C, H, W]` → `[N, outChannels, outH, outW]` | Trainable filters `[outChannels, inChannels, kernelH, kernelW]` and bias. Kernel, stride, and padding may be square integers or height-width pairs. Padding supplies zeros. |
| `MultiheadAttention(features, heads, causal = false)` | `[N, queryTokens, features]` → the same shape | Four trainable `Linear` projections named `query`, `key`, `value`, and `output`. Features must be divisible by the number of heads. |
| `BatchNorm(channels, epsilon = 1e-5, momentum = 0.1)` | Nonempty `[N, C, ...]` → the same shape | Trainable scale and bias. Training uses batch statistics across `N` and spatial axes. Evaluation uses the running mean and variance. |
| `Dropout(probability = 0.5)` or `Dropout(probability, seed)` | Any initialized tensor → the same shape | No parameters. Training keeps each element with probability `1 - probability` and scales surviving elements by its reciprocal. Evaluation is the identity. |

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

| Layer | Header | Input and output |
| --- | --- | --- |
| `Conv1d(inChannels, outChannels, kernelSize, stride = 1, padding = 0)` | `rash/nn/convolution/conv1d.hpp` | `[N, inChannels, L]` → `[N, outChannels, outL]` |
| `Rnn(inputSize, hiddenSize)` | `rash/nn/recurrent/rnn.hpp` | `[N, T, inputSize]` → `[N, T, hiddenSize]` |
| `Lstm(inputSize, hiddenSize)` | `rash/nn/recurrent/lstm.hpp` | `[N, T, inputSize]` → `[N, T, hiddenSize]` |
| `Gru(inputSize, hiddenSize)` | `rash/nn/recurrent/gru.hpp` | `[N, T, inputSize]` → `[N, T, hiddenSize]` |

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
