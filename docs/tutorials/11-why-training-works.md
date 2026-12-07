# Why training improves predictions

[Tutorials](index.md) · [Following gradients](02-autograd.md) · [Train a linear model](04-training.md)

A network learns by comparing its predictions with known answers. The forward pass produces predictions using the current weights. The loss measures how far those predictions are from the targets. Backpropagation computes how changing each weight would affect the loss, and the optimizer uses those gradients to update the weights. Repeating this process can improve the fit when the model can represent the pattern and the updates are sized appropriately.

## Give the model a way to bend

Take four samples from `y = 1 + x²`. For inputs from 0 to 3, the target lies between 1 and 10.

| Input `x` | 0 | 1 | 2 | 3 |
| --- | ---: | ---: | ---: | ---: |
| Target `y` | 1 | 2 | 5 | 10 |

The best straight-line fit, `ŷ = 3x`, still misses all four samples. Give the model a square activation and it can represent the curve exactly.

![The target points lie on a rising quadratic curve. The best straight line passes below the two endpoint targets and above the two middle targets.](../diagrams/quadratic-model-fit.svg)

Our small network uses a fixed nonlinear feature `h = (x / 3)²` and a trainable readout `ŷ = b + w × h`. Dividing by 3 keeps the feature between 0 and 1 on this dataset. Squaring lets the prediction curve in `x`. The bias `b` sets the prediction at `x = 0`, and the weight `w` sets how much it rises by `x = 3`. The exact fit is `b = 1` and `w = 9`. Training starts with `b = 1` and `w = 0` and uses the examples to recover the fit.

## Forward computes the predictions and loss

At the initial weights every prediction is 1. The residual `e = ŷ − y` is negative when the prediction falls short. We use **half mean squared error**, the average of `e² / 2` over the four samples. Squaring penalizes both underpredictions and overpredictions. The factor of one half makes the derivative of each sample's loss `e`. The initial batch loss is `(0² + 1² + 4² + 9²) / 8 = 12.25`.

## Backpropagation tells each weight how to move

For a single sample, raising `b` by a small amount changes the prediction by that same amount. Raising `w` by the same amount changes the prediction by that amount times `h`. The chain rule multiplies those sensitivities by `e` to give each sample's contribution to the two gradients.

| Input `x` | Feature `h` | Initial prediction `ŷ` | Residual `e` | Bias contribution `e` | Weight contribution `e × h` |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 1 | 0 | 0 | 0 |
| 1 | 1/9 | 1 | −1 | −1 | −1/9 |
| 2 | 4/9 | 1 | −4 | −4 | −16/9 |
| 3 | 1 | 1 | −9 | −9 | −9 |

![The initial bias and weight gradient contributions for each input. Both point most strongly toward a larger prediction at x = 3. The square feature reduces the influence of x = 1 and x = 2 on the weight gradient.](../diagrams/quadratic-sample-gradients.svg)

The input affects learning twice. It helps determine the residual through the forward pass, and its feature `h` controls how sensitive the prediction is to the weight. At `x = 0`, changing `w` can never change the prediction because `h = 0`. At `x = 3`, the full change in `w` reaches the prediction because `h = 1`. If the parameters that produce a feature are trainable too, backpropagation keeps going through the activation. For the square `h = z²`, the gradient arriving at `h` gets multiplied by `2z` on its way to `z`.

RASH averages the four contributions because the loss is a mean. The batch gradients are `∂L/∂b = −3.5` and `∂L/∂w = −49/18 ≈ −2.7222`. The optimizer subtracts the learning rate times each gradient. With a learning rate of 0.5, the new bias is `2.75` and the new weight is about `1.3611`.

The prediction at `x = 3` moves from 1 to 4.1111, toward the target of 10. The prediction at `x = 0` moves from 1 to 2.75, away from its target. Both samples share the same bias, and the update lowers the **total batch loss** from 12.25 to about 5.16.

## Animate one forward, backward, and update step

Use **Play**, **Next**, or the step slider to watch RASH record `Linear → MSE → loss`, then follow those dependencies in reverse. Inside the diagram, each node shows its forward value until a gradient arrives. The loss starts with a gradient of 1, the MSE receives 0.5, and the prediction tensor receives one gradient per sample. The weight and bias receive the final accumulated gradients. After the SGD update, the animation runs a fresh forward pass using the new weights. Filled dots show the current predictions, hollow dots show the previous checkpoint, and ticks mark the targets. Continue to see how the gaps change through 200 updates.

<iframe src="../diagrams/quadratic-training-step.html" title="Interactive forward, backward, and SGD walkthrough" style="display:block;width:100%;height:43rem;border:0;" loading="lazy"></iframe>

[Open the animation on its own](../diagrams/quadratic-training-step.html).

Use the control to compare SGD with raw gradients, value clipping at ±2, or a global L2 norm limit of 2. Value clipping changes the first gradients to `[-2, -2]`, giving `w = 1` and `b = 2` after the update. Norm clipping measures the combined size, about 4.4340, then scales both gradients by `2 / 4.4340`. The resulting gradients are about `[-1.2279, -1.5787]`, giving `w = 0.6139` and `b = 1.7894`.

To try the comparison in C++, put one of these calls between `loss.backward()` and `optimizer.step()` in the example below. The documented output uses the raw gradients.

```cpp
rash::nn::clipGradNorm(readout.parameters(), 2.0);
// Alternatively, use rash::nn::clipGradValue(readout.parameters(), 2.0).
```

[Clipping parameters, return values, and device behavior](../api/training.md#gradient-clipping)

## Repeating the update brings the weights near the minimum

![Left: the predicted curve moves from a flat line at step 0 to close to the target observations at step 40. Right: the weight and bias move along descending equal-loss contours toward the minimum at w = 9 and b = 1.](../diagrams/quadratic-training-progress.svg)

Fixing the square feature gives this example a single best pair of readout parameters. Each sample's prediction is linear in the two parameters, and the squared errors form a convex bowl over `(w, b)`. The distinct feature values make its bottom unique. With the chosen learning rate, the updates move down that bowl. The bias first rises to compensate for the low predictions. As the weight grows and the curve bends upward, the bias can return toward 1.

Networks with multiple trainable layers can have more complicated loss surfaces. Backpropagation gives a **local** direction of change, and an oversized step can raise the loss. A low training loss also only measures fit on the samples used for updates. Evaluate on held-out data to find out whether the learned weights predict new samples well.

## Run the example in RASH

The two `Tensor` inputs are fixed. The `Linear` readout owns the trainable parameters. Each iteration clears stale gradients, computes a fresh prediction and scalar loss, calls `backward()`, and then takes one full-batch SGD step. Step 0 is the state before any update.

```cpp
#include <iomanip>
#include <iostream>

#include "rash/nn.hpp"

int main() {
    const rash::Tensor inputs({0, 1, 2, 3}, {4, 1}, false, "inputs");
    const rash::Tensor targets({1, 2, 5, 10}, {4, 1}, false, "targets");
    const rash::Tensor inputScale(3.0, false, "input scale");
    const rash::Tensor half(0.5, false, "half squared error");
    const auto normalized = inputs / inputScale;
    const auto feature = normalized * normalized;

    rash::nn::Linear readout(1, 1);
    readout.weight().updateData(rash::TensorMeta({0}, {1, 1}));
    readout.bias().updateData(rash::TensorMeta({1}, {1}));
    rash::nn::SGD optimizer(readout.parameters(), 0.5);

    std::cout << std::fixed << std::setprecision(4);
    readout.train();
    for (int step = 0; step < 200; ++step) {
        optimizer.zeroGrad();
        const auto predictions = readout(feature);
        auto loss = rash::nn::criterion::meanSquaredError(predictions, targets) * half;

        if (step == 0 || step == 1 || step == 10 || step == 40) {
            std::cout << "step " << step
                      << "  w " << readout.weight().fetchData().rawData.front()
                      << "  b " << readout.bias().fetchData().rawData.front()
                      << "  loss " << loss.fetchData().rawData.front() << '\n';
        }

        loss.backward();
        optimizer.step();
    }

    readout.infer();
    const auto predictions = readout(feature).fetchData();
    std::cout << "step 200 predictions";
    for (const auto value : predictions.rawData) {
        std::cout << ' ' << value;
    }
    std::cout << '\n';
}
```

```text
step 0  w 0.0000  b 1.0000  loss 12.2500
step 1  w 1.3611  b 2.7500  loss 5.1575
step 10  w 5.1443  b 2.7206  loss 1.1486
step 40  w 8.4772  b 1.2334  loss 0.0211
step 200 predictions 1.0000 2.0000 5.0000 10.0000
```

[Build this example](index.md#build-and-run-a-lesson) · [Compare other losses](09-losses.md)
