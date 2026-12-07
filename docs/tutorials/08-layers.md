# Build with neural network layers

[All tutorials](index.md) · [Layer API](../api/spatial-sequence.md#convolution-attention-batchnorm-and-dropout) · [Pooling API](../api/shape-feature.md#pooling) · [Embedding and normalization API](../api/shape-feature.md#embedding-and-normalization) · [Next lesson](09-losses.md)

A layer can own trainable parameters. Register it with `addModule` so the parent can set the training or inference mode of its children. The same layers and activations run on CUDA when you move the model and input to one GPU. See the [CUDA training example and coverage](12-cuda.md).

```text
Image [N, C, H, W] → Conv2d → BatchNorm → ReLU → Dropout
model.train() → model(image) → loss.backward() → optimizer.step()
model.infer() → model(image) → prediction

Tokens [N, T, E] → query, key, value projections → split into heads
                → Softmax(scaled scores) × values → combine heads → output projection
```

`Conv2d` expects a batch axis even for one image. The convolution below uses padding 1 and stride 1, so a 3 × 3 kernel preserves height and width. BatchNorm normalizes each channel across the batch and spatial axes. In evaluation it uses the running statistics, and Dropout passes the activations through.

```cpp
#include <iostream>
#include "rash/nn.hpp"

class ImageBlock final : public rash::nn::Network {
public:
    ImageBlock()
        : convolution_(addModule<rash::nn::Conv2d>("conv", 1, 2, 3, 1, 1)),
          normalization_(addModule<rash::nn::BatchNorm>("norm", 2)),
          dropout_(addModule<rash::nn::Dropout>("dropout", 0.25, 42)) {}

private:
    rash::nn::Conv2d& convolution_;
    rash::nn::BatchNorm& normalization_;
    rash::nn::Dropout& dropout_;
    rash::nn::ReLU relu_;

    rash::Tensor forwardImpl(const rash::Tensor& images, bool) override {
        const auto features = convolution_(images);
        return dropout_(relu_(normalization_(features)));
    }
};

void printShape(const rash::Tensor& tensor) {
    for (const int axis : tensor.fetchData().shape()) std::cout << ' ' << axis;
    std::cout << '\n';
}

int main() {
    ImageBlock imageBlock;
    rash::nn::SGD optimizer(imageBlock.parameters(), 0.01);
    const rash::Tensor image({1, 2, 3, 4, 5, 6, 7, 8, 9}, {1, 1, 3, 3}, false, "image");

    imageBlock.train();
    optimizer.zeroGrad();
    const auto prediction = imageBlock(image);
    const rash::Tensor target(prediction.shape(), false);
    const rash::Tensor weight(0.5, false, "MAE weight");
    const auto squaredError = rash::nn::criterion::meanSquaredError(prediction, target);
    const auto absoluteError = rash::nn::criterion::meanAbsoluteError(prediction, target);
    auto objective = squaredError + absoluteError * weight;
    objective.backward();
    optimizer.step();

    imageBlock.infer();
    std::cout << "Image output";
    printShape(imageBlock(image));
    std::cout << "Image parameter tensors " << imageBlock.parameters().size() << '\n';

    rash::nn::MultiheadAttention attention(4, 2, true);
    const rash::Tensor tokens({1, 3, 4}, false);
    std::cout << "Attention output";
    attention.infer();
    printShape(attention(tokens));
}
```

```text
Image output 1 2 3 3
Image parameter tensors 4
Attention output 1 3 4
```

The attention layer takes batch-first tensors. Passing one tensor uses it as the input for all three projections. Call `attention.forward({query, key, value})` for cross-attention, where key and value have the same token count and query may have a different count. Set the constructor's third argument to `true` for causal attention and provide equal query and key lengths. Each query then sees its own position and earlier positions.


### Downsample with pooling

Use a pooling layer after an activation to reduce the height and width of a feature map. A kernel of 2 uses a 2 × 2 window and defaults to stride 2. In this example, both layers turn one image with one channel into a `[1, 1, 1, 1]` tensor. Max pooling takes the strongest value in the window. Average pooling summarizes all four values.

![A window with values 1, 2, 3, and 4 produces a max of 4 or an average of 2.5. With an incoming gradient of 1, max pooling sends 1 to the location of 4, while average pooling sends one quarter to each location.](../diagrams/pool2d.svg)

```cpp
#include <iostream>
#include "rash/nn.hpp"

void print(const rash::TensorMeta& values) {
    for (double value : values.rawData) std::cout << ' ' << value;
    std::cout << '\n';
}

int main() {
    rash::Tensor image({1, 2, 3, 4}, {1, 1, 2, 2}, true, "image");
    rash::nn::MaxPool2d maxPool(2);
    rash::nn::AvgPool2d avgPool(2);

    auto maximum = maxPool(image);
    maximum.backward();
    std::cout << "Max";
    print(maximum.fetchData());
    std::cout << "Max gradient";
    print(image.fetchGrad());

    image.zeroGrad();
    auto average = avgPool(image);
    average.backward();
    std::cout << "Average";
    print(average.fetchData());
    std::cout << "Average gradient";
    print(image.fetchGrad());
}
```

```text
Max 4
Max gradient 0 0 0 1
Average 2.5
Average gradient 0.25 0.25 0.25 0.25
```

Both layers pool each channel independently. If you add padding, each window uses only the values that overlap the original image. For example, an average window that touches just one real pixel returns that pixel's value.

### Resize feature maps and reshape tensors

Use `Resize2d` when a layer expects a specific image height and width. It resamples the values in each channel. Use `Reshape` after you have the values you want and need a different layout. It preserves their number and order. Both can be registered in a network with `addModule`, and both work with backward.

![A two-by-two feature map is resized to a three-by-three map using bilinear interpolation. Reshape then lays the nine values out in a single row.](../diagrams/resize-reshape-layers.svg)

```cpp
#include <iostream>
#include "rash/nn.hpp"

int main() {
    rash::Tensor image({1, 2, 3, 4}, {1, 1, 2, 2}, true, "image");
    rash::nn::Resize2d resize({3, 3});
    rash::nn::Reshape reshape({-1, 9});

    auto features = reshape(resize(image));
    std::cout << "Features";
    for (double value : features.fetchData().rawData) std::cout << ' ' << value;
    std::cout << '\n';

    features.backward();
    std::cout << "Input gradients";
    for (double value : image.fetchGrad().rawData) std::cout << ' ' << value;
    std::cout << '\n';
}
```

```text
Features 1 1.5 2 2 2.5 3 3 3.5 4
Input gradients 2.25 2.25 2.25 2.25
```

Calling `backward()` on the feature row seeds each of its nine values with a gradient of one. Reshape puts those gradients back in the 3 × 3 spatial layout. Bilinear resize then distributes each gradient to the input pixels that contributed to that value. The gradient at the center output `2.5` contributes one quarter to each input pixel. Select `Resize2d::Mode::Nearest` to send each output gradient to the single input pixel it sampled.

### Build image and token features

Adaptive average pooling gives images a fixed spatial output, even when batches arrive at different resolutions. Flatten then turns the channel and spatial axes into the feature axis expected by a classifier. GroupNorm computes statistics within each image, so the normalization of one image is independent of the others in the batch.

An embedding table converts token IDs into feature vectors. LayerNorm can normalize each token's features while preserving the batch and token axes. Use the same pattern to feed the vectors into an attention layer.

![Image features pass through GroupNorm, adaptive pooling, and flattening. Token IDs pass through Embedding and LayerNorm.](../diagrams/image-token-layers.svg)

```cpp
#include <iostream>
#include "rash/nn.hpp"

class TokenFeatures final : public rash::nn::Network {
public:
    TokenFeatures()
        : embedding_(addModule<rash::nn::Embedding>("embedding", 8, 4, 0)),
          norm_(addModule<rash::nn::LayerNorm>("norm", 4)) {}

private:
    rash::nn::Embedding& embedding_;
    rash::nn::LayerNorm& norm_;

    rash::Tensor forwardImpl(const rash::Tensor& ids, bool) override {
        return norm_(embedding_(ids));
    }
};

void printShape(const char* label, const rash::Tensor& tensor) {
    std::cout << label;
    for (int extent : tensor.shape()) std::cout << ' ' << extent;
    std::cout << '\n';
}

int main() {
    rash::nn::GroupNorm imageNorm(2, 2);
    rash::nn::AdaptiveAvgPool2d pool({1, 2});
    rash::nn::Flatten flatten;
    rash::nn::Unflatten restore(1, {2, 1, 2});
    const rash::Tensor image({1, 2, 3, 4, 4, 3, 2, 1}, {1, 2, 2, 2}, true, "image");
    const auto features = flatten(pool(imageNorm(image)));
    printShape("Image features", features);
    printShape("Feature map", restore(features));

    TokenFeatures model;
    const rash::Tensor ids({1, 2, 1, 0, 3, 2}, {2, 3}, false, "ids");
    model.train();
    const auto encoded = model(ids);
    printShape("Token features", encoded);
    const rash::Tensor target(encoded.shape(), false);
    auto loss = rash::nn::criterion::meanSquaredError(encoded, target);
    loss.backward();
    std::cout << "Token parameter tensors " << model.parameters().size() << '\n';
}
```

```text
Image features 1 4
Feature map 1 2 1 2
Token features 2 3 4
Token parameter tensors 3
```

The embedding weight, LayerNorm weight, and LayerNorm bias all belong to the token network and are available to an optimizer or checkpoint. Lookups of padding index 0 contribute zero gradient to that embedding row. If you pass the result into attention, padding IDs still occupy token positions.

### Train a signal sequence model

`Conv1d` reads a signal as `[batch, channels, length]`. Rearrange its output to `[batch, steps, features]` before giving it to a recurrent layer. The convolution below shortens each six-step signal to three steps. The Gru returns a five-feature hidden state at each step. Backward carries the later steps' gradient contributions into the earlier steps that influenced them.

![Conv1d produces channel-first features. Permuting produces a batch-first sequence. Hidden state flows forward across three steps, and gradients flow backward in reverse order.](../diagrams/recurrent-sequence.svg)

```cpp
#include <iostream>
#include "rash/nn.hpp"

class SignalModel final : public rash::nn::Network {
public:
    SignalModel()
        : conv_(addModule<rash::nn::Conv1d>("conv", 1, 4, 3, 2, 1)),
          gru_(addModule<rash::nn::Gru>("gru", 4, 5)) {}

private:
    rash::nn::Conv1d& conv_;
    rash::nn::Gru& gru_;

    rash::Tensor forwardImpl(const rash::Tensor& signal, bool) override {
        return gru_(conv_(signal).permute({0, 2, 1}));
    }
};

void printShape(const char* label, const rash::Tensor& tensor) {
    std::cout << label;
    for (int extent : tensor.shape()) std::cout << ' ' << extent;
    std::cout << '\n';
}

int main() {
    const rash::Tensor signal({1, 2, 3, 4, 5, 6, 6, 5, 4, 3, 2, 1}, {2, 1, 6}, false, "signal");
    SignalModel model;
    rash::nn::SGD optimizer(model.parameters(), 0.01);
    model.train();
    optimizer.zeroGrad();
    const auto features = model(signal);
    const rash::Tensor target(features.shape(), false);
    auto loss = rash::nn::criterion::meanSquaredError(features, target);
    loss.backward();
    optimizer.step();
    printShape("Gru sequence", features);

    // Read the raw signal as a batch of six one-feature steps.
    const auto samples = signal.permute({0, 2, 1});
    rash::nn::Rnn rnn(1, 5);
    rnn.infer();
    printShape("Rnn sequence", rnn(samples));

    rash::nn::Lstm lstm(1, 5);
    lstm.infer();
    const auto first = lstm.forwardWithState(samples.slice(1, 0, 3));
    const auto last = lstm.forwardWithState(samples.slice(1, 3, 6), first.hidden, first.cell);
    printShape("Lstm final hidden", last.hidden);
    printShape("Lstm final cell", last.cell);
}
```

```text
Gru sequence 2 3 5
Rnn sequence 2 6 5
Lstm final hidden 2 5
Lstm final cell 2 5
```

The two Lstm calls process consecutive chunks of the same batch. Passing their state tensors directly in training also lets gradients flow across the chunk boundary. Combine the losses for connected chunks and call backward once before updating the parameters.

#### Backpropagate through time

The recurrent layers read a batch in `[batch, steps, features]` order. At each step, the cell combines the current input `x_t` with the previous hidden state `h_(t-1)` using the same weights and biases across time. `Rnn` applies `tanh` to the sum of the input and hidden projections. `Gru` blends the previous hidden state with a new candidate using the update gate. Its reset gate scales the hidden projection that goes into the candidate. `Lstm` also carries a cell state `c_t`. Its forget and input gates update that state, and its output gate controls how much of that state contributes to `h_t`.

In training, RASH registers one backward callback for the whole recurrent sequence. It visits steps from last to first. At each step, it adds the gradient from the loss at this output to the hidden gradient carried back from the next step. It differentiates the cell with that sum, writes the gradient for `x_t` when tracked, and adds the step's contribution to the shared weights and biases. The backward carry lets a loss at step 3 affect inputs at steps 2 and 1 even when the loss reads only the last output.

For `Rnn`, the combined hidden gradient goes through the derivative of `tanh`, then through the hidden projection to the previous state. For `Gru`, it also has a direct route through the update gate's blend with the previous state. That direct contribution adds to the gradient from differentiating the gates and candidate.

##### Follow the two Lstm gradient paths

The diagram attaches the loss to `h_3` to show how both paths reach earlier steps. The Gru training example above instead computes mean squared error over every returned timestep.

![Lstm backward through three timesteps, with hidden gradients in the upper lane and cell gradients in the lower lane. The hidden gradient also contributes to the cell gradient at each step, and the cell gradient contributes to the previous hidden state through the recurrent gates.](../diagrams/lstm-backward.svg)

[Step through the Lstm backward pass](../diagrams/lstm-backward-steps.html).

1. **Hidden path.** At step `t`, the loss gradient and the hidden carry from step `t+1` combine into the gradient at `h_t`. This differentiates the output gate and sends part of the gradient into `c_t` through `h_t = o_t * tanh(c_t)`.
2. **Cell path.** That contribution adds to the cell carry arriving from step `t+1`. The accumulated gradient at `c_t` differentiates the forget, input, and candidate terms. Its direct contribution to `c_(t-1)` is the accumulated cell gradient multiplied elementwise by the forget gate `f_t`.
3. **Carry both gradients back.** The gate gradients pass through the recurrent weights to compute the gradient at `h_(t-1)`. The direct cell carry goes back separately to `c_(t-1)`, so the next backward step receives both.

If a loss uses the final `cell` returned by `forwardWithState()`, its contribution seeds the cell carry before the backward loop starts. The gradients that reach the start accumulate into supplied initial hidden and cell tensors when those tensors track gradients.

### Choose a loss

The example combines mean squared error with half the mean absolute error against a zero target. For a real training batch, pass the expected values in a tensor with the same shape as the prediction.

![The prediction feeds MSE and MAE. Backward gives their derivatives weights of one and one half, then adds both contributions before continuing through the model.](../diagrams/criterion-loss-chain.svg)

For classification, return logits from the final `Linear` layer and train with `rash::nn::criterion::crossEntropy(logits, classIndices)`. Use one zero-based class index per row. Call `loss.backward()` before stepping the optimizer. Apply `rash::nn::Softmax` when you need probabilities for reporting. For binary or multilabel classification, use `rash::nn::criterion::binaryCrossEntropyWithLogits(logits, targets)` with one target in `[0, 1]` for each logit. See the [loss API](../api/training.md#loss-functions).


### Report classification metrics

Call `rash::metrics::accuracy(predictions, labels)` when you already have all the predicted class indices. To evaluate one batch at a time, create a `rash::metrics::ConfusionMatrix` with the number of classes. Feed each batch's flat logits and labels to `updateConfusionMatrixFromScores`, then call `accuracy(matrix)` or `macroF1(matrix)` after the last batch. To report loss, pass each batch's mean and sample count to `addBatchLoss` and read it with `meanLoss`. A smaller final batch contributes only its actual number of samples. See the [metrics API](../api/metrics.md#classification-metrics).


### Run a folded Conv and BatchNorm

After a Conv and BatchNorm pair is trained, fold it once before running inference. The folded layer uses the running mean and variance already stored by BatchNorm. This example sets the original filter and BatchNorm parameters explicitly so its output is reproducible.

```cpp
#include <iostream>
#include "rash/nn.hpp"

int main() {
    rash::nn::Conv2d conv(1, 1, 1);
    rash::nn::BatchNorm norm(1, 0.25);
    conv.weight().updateData(rash::TensorMeta({2.0}, {1, 1, 1, 1}));
    norm.weight().updateData(rash::TensorMeta({3.0}, {1}));
    norm.bias().updateData(rash::TensorMeta({1.0}, {1}));

    auto folded = rash::nn::foldBatchNorm(conv, norm);
    const rash::Tensor image({1, 2}, {1, 1, 1, 2}, false, "image");
    const auto values = (*folded)(image).fetchData();
    for (double pixel : values.rawData) std::cout << pixel << '\n';
}
```

```text
6.36656
11.7331
```

Rebuild the folded layer after loading a different checkpoint. See the [folding API](../api/spatial-sequence.md#fold-batchnorm-for-inference) for supported input layouts.

### Save a trained model

Use `rash::nn::saveModel(imageBlock, "image-block.rash")` after training. To evaluate later, construct another `ImageBlock` and call `rash::nn::loadModel(restored, "image-block.rash")` before setting `restored.infer()` and calling `restored(image)`. This restores the convolution parameters and BatchNorm's running statistics together. Follow the [checkpoint and batch evaluation lesson](10-checkpoints-and-metrics.md) for a complete program.
