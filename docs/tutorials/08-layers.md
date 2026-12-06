# Build with neural network layers

[All tutorials](index.md) · [Layer API](../api.md#convolution-attention-batchnorm-and-dropout)

A layer owns its trainable parameters. Register it with `addModule` and pass the parent's `train` flag through each call.

```text
Image [N, C, H, W] → Conv2d → BatchNorm → ReLU → Dropout
                                      train  → loss.backward() → optimizer.step()
                                      eval   → prediction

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

    rash::Tensor forwardImpl(Inputs inputs, bool train) override {
        const auto features = convolution_(*inputs.begin(), train);
        return dropout_(relu_(normalization_(features, train)), train);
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

    optimizer.zeroGrad();
    const auto prediction = imageBlock(image, true);
    prediction.pow(2).backward();
    optimizer.step();

    std::cout << "Image output";
    printShape(imageBlock(image, false));
    std::cout << "Image parameter tensors " << imageBlock.parameters().size() << '\n';

    rash::nn::MultiheadAttention attention(4, 2, true);
    const rash::Tensor tokens({1, 3, 4}, false);
    std::cout << "Attention output";
    printShape(attention(tokens, false));
}
```

```text
Image output 1 2 3 3
Image parameter tensors 4
Attention output 1 3 4
```

The attention layer takes batch-first tensors. Passing one tensor uses it as the input for all three projections. Call `attention.forward({query, key, value}, train)` for cross-attention, where key and value have the same token count and query may have a different count. Set the constructor's third argument to `true` for causal attention and provide equal query and key lengths. Each query then sees its own position and earlier positions.
