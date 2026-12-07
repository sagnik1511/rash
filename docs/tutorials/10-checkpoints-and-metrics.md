# Restore a model and evaluate it in batches

[All tutorials](index.md) · [Previous lesson](09-losses.md) · [Checkpoint API](../api/networks.md#save-and-load-a-checkpoint) · [Metrics API](../api/metrics.md#classification-metrics)

Train a small classifier with BatchNorm, reload its checkpoint into a fresh model, and score five validation examples in batches of two. The last batch has one example, which is why the mean loss uses each batch's actual sample count.

## Train and save the model

The classifier registers its BatchNorm and Linear layers with `addModule`. A checkpoint includes their trainable parameters and BatchNorm's persistent running statistics. Recreate the same network before calling `loadModel`. To continue training, create an optimizer as well. Optimizer history is outside the checkpoint.

Save this complete program as `build/tutorials/checkpoints_and_metrics.cpp`.

```cpp
#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

#include "rash/rash.hpp"

class Classifier final : public rash::nn::Network {
public:
    Classifier()
        : norm_(addModule<rash::nn::BatchNorm>("norm", 1, 1e-5, 1.0)),
          head_(addModule<rash::nn::Linear>("head", 1, 2)) {
        head_.weight().updateData(rash::TensorMeta({0.0, 0.0}, {1, 2}));
    }

private:
    rash::nn::BatchNorm& norm_;
    rash::nn::Linear& head_;

    rash::Tensor forwardImpl(const rash::Tensor& input, bool) override {
        return head_(norm_(input));
    }
};

int main() {
    namespace metrics = rash::metrics;
    const rash::Tensor train({-3.0, -2.0, 2.0, 3.0}, {4, 1}, false, "train");
    const std::vector<int> trainLabels{0, 0, 1, 1};

    Classifier model;
    rash::nn::SGD optimizer(model.parameters(), 0.1);
    model.train();
    for (int step = 0; step < 20; ++step) {
        optimizer.zeroGrad();
        auto loss = rash::nn::criterion::crossEntropy(model(train), trainLabels);
        loss.backward();
        optimizer.step();
    }

    const char* checkpoint = "build/tutorials/classifier.rash";
    rash::nn::saveModel(model, checkpoint);
    Classifier restored;
    rash::nn::loadModel(restored, checkpoint);

    const rash::Tensor validation({-4.0, -1.0, 1.0, 4.0, 5.0}, {5, 1}, false, "validation");
    const std::vector<int> labels{0, 0, 1, 0, 1};
    model.infer();
    restored.infer();
    const auto original = model(validation).fetchData();
    const auto reloaded = restored(validation);
    std::cout << std::boolalpha << "Restored logits match "
              << (original.rawData == reloaded.fetchData().rawData) << '\n';

    metrics::ConfusionMatrix confusion(2);
    metrics::MeanLossState mean;
    const int count = static_cast<int>(labels.size());
    constexpr int batchSize = 2;
    for (int begin = 0; begin < count; begin += batchSize) {
        const int end = std::min(begin + batchSize, count);
        const std::vector<int> batchLabels(labels.begin() + begin, labels.begin() + end);
        const auto logits = restored(validation.slice(0, begin, end));
        const auto loss = rash::nn::criterion::crossEntropy(logits, batchLabels);
        metrics::updateConfusionMatrixFromScores(confusion, logits.fetchData().rawData, batchLabels);
        metrics::addBatchLoss(mean, static_cast<double>(loss.fetchData()), batchLabels.size());
    }

    std::cout << metrics::correctCount(confusion) << '/' << confusion.samples() << " correct\n";
    std::cout << "Macro F1 " << metrics::macroF1(confusion) << '\n';
    std::cout << "Actual 0 predicted 1 " << metrics::confusionCount(confusion, 0, 1) << '\n';
    const auto fullLoss = rash::nn::criterion::crossEntropy(reloaded, labels);
    std::cout << "Batch-weighted loss matches full validation loss "
              << (std::abs(metrics::meanLoss(mean).value() -
                           static_cast<double>(fullLoss.fetchData())) < 1e-12) << '\n';
}
```

```sh
make build/tutorials/checkpoints_and_metrics.cpp
OPENBLAS_NUM_THREADS=1 ./build/bin/checkpoints_and_metrics
```

```text
Restored logits match true
4/5 correct
Macro F1 0.8
Actual 0 predicted 1 1
Batch-weighted loss matches full validation loss true
```

## Read the validation results

Call `infer()` before evaluation so BatchNorm uses the restored running statistics and the model skips gradient recording. The example deliberately assigns one positive validation input to class 0. That row contributes to the confusion matrix at actual class 0, predicted class 1.

The confusion matrix combines counts across batches before `accuracy`, `precision`, `recall`, or `macroF1` reads them. The mean loss state accumulates each batch's mean times its sample count, then divides by the total count. An unweighted average of the three batch means would give the final single sample too much influence.

The lesson slices an in-memory validation tensor to make the batch boundaries visible. For data on disk, use the same metric updates inside a [DataLoader loop](06-batching.md) and obtain each batch with `next()`.
