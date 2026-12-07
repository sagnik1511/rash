# Build with neural network layers

[All tutorials](index.md) · [Layer API](../api.md#convolution-attention-batchnorm-and-dropout) · [Next lesson](09-losses.md)

A layer owns its trainable parameters. Register it with `addModule` so the parent can set the training or inference mode of its children.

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


### Choose a loss

The example combines mean squared error with half the mean absolute error against a zero target. For a real training batch, pass the expected values in a tensor with the same shape as the prediction.

![The prediction feeds MSE and MAE. Backward gives their derivatives weights of one and one half, then adds both contributions before continuing through the model.](../diagrams/criterion-loss-chain.svg)

For classification, return logits from the final `Linear` layer and train with `rash::nn::criterion::crossEntropy(logits, classIndices)`. Use one zero-based class index per row. Call `loss.backward()` before stepping the optimizer. Apply `rash::nn::Softmax` when you need probabilities for reporting. For binary or multilabel classification, use `rash::nn::criterion::binaryCrossEntropyWithLogits(logits, targets)` with one target in `[0, 1]` for each logit. See the [loss API](../api.md#loss-functions).


### Report classification metrics

Call `rash::metrics::accuracy(predictions, labels)` when you already have all the predicted class indices. To evaluate one batch at a time, create a `rash::metrics::ConfusionMatrix` with the number of classes. Feed each batch's flat logits and labels to `updateConfusionMatrixFromScores`, then call `accuracy(matrix)` or `macroF1(matrix)` after the last batch. To report loss, pass each batch's mean and sample count to `addBatchLoss` and read it with `meanLoss`. A smaller final batch contributes only its actual number of samples. See the [metrics API](../api.md#classification-metrics).


### Save a trained model

Use `rash::nn::saveModel(imageBlock, "image-block.rash")` after training. To evaluate later, construct another `ImageBlock` and call `rash::nn::loadModel(restored, "image-block.rash")` before setting `restored.infer()` and calling `restored(image)`. This restores the convolution parameters and BatchNorm's running statistics together. Follow the [checkpoint and batch evaluation lesson](10-checkpoints-and-metrics.md) for a complete program.
