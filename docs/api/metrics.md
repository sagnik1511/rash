# Classification and loss metrics

[API reference](../api.md) · [Quickstart](../quickstart.md)

## Classification metrics

Use the standalone functions in `rash::metrics` with standard vectors. Include `rash/metrics/classification.hpp` for classification and `rash/metrics/mean_loss.hpp` for loss reporting. The `rash/rash.hpp` umbrella includes both.

| Function | Parameters and constraints | Result |
| --- | --- | --- |
| `accuracy(predictions, labels)` | Equally sized vectors of nonnegative class IDs. | Fraction of equal IDs as a `double`, or zero for empty input. |
| `predictClasses(scores, classes)` | Positive number of classes and finite row-major scores with `classes` scores per row. | One zero-based class ID per row. Ties select the lowest index. |
| `confusionMatrix(predictions, labels, classes)` | Both vectors have the same length. IDs are in `[0, classes)`. | Owning `ConfusionMatrix` with actual rows and predicted columns. |
| `updateConfusionMatrix(matrix, predictions, labels)`, `updateConfusionMatrixFromScores(matrix, scores, labels)` | One prediction or score row per label, within the matrix class range. | Adds batch counts to the supplied matrix in place. |
| `precision(matrix, label)`, `recall(matrix, label)`, `f1(matrix, label)` | The label is a configured class index. | A per-class `double`. A missing denominator yields zero. |
| `accuracy(matrix)`, `macroF1(matrix)` | Uses the counts in the supplied confusion matrix. | Fraction correct or mean per-class F1. Macro F1 includes absent classes. |
| `addBatchLoss(state, batchMean, count)`, `meanLoss(state)` | Each mean is weighted by the number of samples. The accumulated sum must be finite. | Update the state in place, then read an `std::optional<double>` that is empty until a nonempty batch contributes. |

```cpp
#include <vector>
#include "rash/metrics/classification.hpp"
#include "rash/metrics/mean_loss.hpp"

int main() {
    namespace m = rash::metrics;
    const std::vector<int> predictions{0, 1, 1};
    const std::vector<int> labels{0, 1, 0};
    const double accuracy = m::accuracy(predictions, labels);

    m::ConfusionMatrix matrix(2);
    m::updateConfusionMatrix(matrix, predictions, labels);
    m::updateConfusionMatrixFromScores(matrix, {3.0, 1.0, 0.0, 2.0}, {0, 1});

    m::MeanLossState loss;
    m::addBatchLoss(loss, 0.25, labels.size());
    return accuracy == 2.0 / 3.0 && m::correctCount(matrix) == 4 &&
           m::meanLoss(loss).value() == 0.25 ? 0 : 1;
}
```

Pass flat scores from a tensor with `logits.detach().rawData` when computing metrics after inference.

Use `confusionCount(matrix, actual, predicted)` to read one cell or `correctCount(matrix)` for the diagonal total. `matrix.samples()` gives the number of predictions, and `matrix.counts()` exposes all the row-major counts for custom metrics. Reset those counts with `resetConfusionMatrix(matrix)` or reset a mean loss state with `loss = {}`.
