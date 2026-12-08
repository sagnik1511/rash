# Classification and loss metrics

[API reference](../api.md) · [Quickstart](../quickstart.md)

## Classification metrics

Use the standalone functions in `rash::metrics` with standard vectors. Include `rash/metrics/classification.hpp` for classification and `rash/metrics/mean_loss.hpp` for loss reporting. The `rash/rash.hpp` umbrella includes both.

### `accuracy(predictions, labels), accuracy(matrix)`

**Parameters** Pass equal-length vectors of nonnegative class IDs, or a populated confusion matrix.

**Returns** A `double` fraction of correct predictions, or zero for empty input.

```cpp
namespace m = rash::metrics;
double exact = m::accuracy({0, 1, 1}, {0, 1, 0});  // 2.0 / 3.0
auto matrix = m::confusionMatrix({0, 1, 1}, {0, 1, 0}, 2);
double counted = m::accuracy(matrix);
```

### `predictClasses(scores, classes)`

**Parameters** Finite row-major scores and a positive class count. Each row has `classes` scores.

**Returns** A vector containing the winning zero-based class per row. Ties select the lowest index.

```cpp
auto predictions = rash::metrics::predictClasses({3.0, 1.0, 0.0, 2.0}, 2);  // {0, 1}
```

### `ConfusionMatrix(classes), confusionMatrix(predictions, labels, classes)`

**Parameters** Pass a positive class count. The factory also takes equally sized ID vectors with values in `[0, classes)`.

**Returns** A matrix of counts, with actual rows and predicted columns. The constructor starts with all zeroes.

```cpp
namespace m = rash::metrics;
m::ConfusionMatrix empty(2);
auto counted = m::confusionMatrix({0, 1, 1}, {0, 1, 0}, 2);
```

### `updateConfusionMatrix(), updateConfusionMatrixFromScores()`

**Parameters** Pass the destination matrix, then one prediction or row of finite scores per label, and the labels. All IDs must fit the matrix class range.

**Returns** Both return `void` and add the batch counts into the matrix.

```cpp
namespace m = rash::metrics;
m::ConfusionMatrix matrix(2);
m::updateConfusionMatrix(matrix, {0, 1}, {0, 0});
m::updateConfusionMatrixFromScores(matrix, {0.0, 3.0}, {1});
```

### `precision(matrix, label), recall(matrix, label), f1(matrix, label)`

**Parameters** Pass a confusion matrix and a configured zero-based class index.

**Returns** A per-class `double`. Precision divides correct predictions by predicted positives. Recall divides by actual positives. F1 is their harmonic mean. A missing denominator yields zero.

```cpp
namespace m = rash::metrics;
auto matrix = m::confusionMatrix({0, 1, 1}, {0, 1, 0}, 2);
double p = m::precision(matrix, 1);  // 0.5
double r = m::recall(matrix, 1);     // 1.0
double f = m::f1(matrix, 1);         // 2.0 / 3.0
```

### `macroF1(matrix)`

**Parameters** Pass configured counts in a confusion matrix.

**Returns** The mean of per-class F1 scores, including absent classes.

```cpp
auto matrix = rash::metrics::confusionMatrix({0}, {0}, 2);
double score = rash::metrics::macroF1(matrix);  // 0.5
```

### `confusionCount(), correctCount(), samples(), counts(), resetConfusionMatrix()`

**Parameters** Pass the matrix to the free functions. `confusionCount()` also takes actual and predicted indices in that order. The matrix methods take no arguments.

**Returns** One cell count, the diagonal total, the sample count, or a reference to the row-major counts, respectively. Reset returns `void` and clears the counts.

```cpp
namespace m = rash::metrics;
auto matrix = m::confusionMatrix({0, 1, 1}, {0, 1, 0}, 2);
auto mistakes = m::confusionCount(matrix, 0, 1);  // 1
auto correct = m::correctCount(matrix);           // 2
auto total = matrix.samples();                    // 3
const auto& cells = matrix.counts();
m::resetConfusionMatrix(matrix);
```

### `addBatchLoss(state, batchMean, count), meanLoss(state)`

**Parameters** Pass a `MeanLossState` and weight each batch mean by its sample count. The accumulated sum must be finite. `meanLoss()` takes the state alone.

**Returns** `addBatchLoss()` returns `void` and updates the state. `meanLoss()` returns an optional `double`, empty until a nonempty batch contributes.

```cpp
namespace m = rash::metrics;
m::MeanLossState loss;
m::addBatchLoss(loss, 0.25, 3);
m::addBatchLoss(loss, 1.0, 1);
auto average = m::meanLoss(loss);  // 0.4375
```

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
