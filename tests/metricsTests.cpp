#include "rash/metrics/classification.hpp"
#include "rash/metrics/mean_loss.hpp"
#include "testSupport.hpp"

#include <limits>
#include <stdexcept>
#include <vector>

namespace {

namespace metric = rash::metrics;
using rash_test::expectError;
using rash_test::expectNear;
using rash_test::require;

void classificationFunctions() {
    const std::vector<double> scores{3, 1, 0, 1, 2, 0, 0, 1, 4, 5, 5, 2};
    const std::vector<int> labels{0, 0, 2, 1};
    require(metric::predictClasses(scores, 3) == std::vector<int>{0, 1, 2, 0}, "Class prediction and tie break");
    expectNear(metric::accuracy({0, 1, 2, 0}, labels), 0.5, "Standalone accuracy");

    metric::ConfusionMatrix matrix(3);
    metric::updateConfusionMatrixFromScores(matrix, scores, labels);
    metric::updateConfusionMatrix(matrix, {2, 1, 0}, {2, 1, 2});

    require(matrix.samples() == 7 && metric::correctCount(matrix) == 4, "Classification counts");
    require(matrix.counts() == std::vector<std::size_t>{1, 1, 0, 1, 1, 0, 1, 0, 2},
            "Confusion matrix orientation");
    require(metric::confusionCount(matrix, 2, 0) == 1 && metric::confusionCount(matrix, 0, 2) == 0,
            "Confusion lookup");
    expectNear(metric::accuracy(matrix), 4.0 / 7.0, "Accuracy from counts");
    expectNear(metric::precision(matrix, 0), 1.0 / 3.0, "Precision");
    expectNear(metric::recall(matrix, 2), 2.0 / 3.0, "Recall");
    expectNear(metric::f1(matrix, 0), 0.4, "Class F1");
    expectNear(metric::macroF1(matrix), 1.7 / 3.0, "Macro F1");
}

void emptyAndReset() {
    auto matrix = metric::confusionMatrix({0, 0}, {0, 0}, 2);
    require(matrix.classes() == 2, "Configured classes");
    expectNear(metric::precision(matrix, 1), 0, "Precision without predictions");
    expectNear(metric::recall(matrix, 1), 0, "Recall without samples");
    expectNear(metric::macroF1(matrix), 0.5, "Macro F1 includes absent configured classes");
    metric::resetConfusionMatrix(matrix);
    require(matrix.samples() == 0 && matrix.counts() == std::vector<std::size_t>(4, 0), "Reset confusion matrix");
    expectNear(metric::accuracy(matrix), 0, "Empty confusion accuracy");
    expectNear(metric::accuracy({}, {}), 0, "Empty vector accuracy");
}

void weightedLossFunctions() {
    metric::MeanLossState loss;
    require(!metric::meanLoss(loss), "Fresh loss state");
    metric::addBatchLoss(loss, 9.0, 0);
    require(!metric::meanLoss(loss), "Empty update recorded loss");
    metric::addBatchLoss(loss, 0.9, 4);
    metric::addBatchLoss(loss, 0.2, 3);
    const double expected = (0.9 * 4 + 0.2 * 3) / 7;
    expectNear(metric::meanLoss(loss).value(), expected, "Sample-weighted batch loss");
    expectError<std::invalid_argument>([&] { metric::addBatchLoss(loss, std::numeric_limits<double>::infinity(), 1); },
                                       "Accepted non-finite loss");
    expectNear(metric::meanLoss(loss).value(), expected, "Rejected update mutated loss");
}

void rejectInvalidBatches() {
    expectError<std::invalid_argument>([] { metric::ConfusionMatrix invalid(0); }, "Accepted zero classes");
    auto matrix = metric::confusionMatrix({0}, {1}, 2);
    expectError<std::invalid_argument>([&] { metric::updateConfusionMatrix(matrix, {0, 1}, {1}); },
                                       "Accepted unequal batch sizes");
    expectError<std::invalid_argument>([&] { metric::updateConfusionMatrixFromScores(matrix, {3, 1, 2}, {0, 1}); },
                                       "Accepted partial score row");
    expectError<std::out_of_range>([&] { metric::updateConfusionMatrix(matrix, {0, 2}, {1, 1}); },
                                  "Accepted invalid prediction");
    expectError<std::out_of_range>([&] { metric::updateConfusionMatrixFromScores(matrix, {3, 1, 2, 0}, {0, -1}); },
                                  "Accepted invalid label");
    expectError<std::out_of_range>([&] { metric::recall(matrix, 2); }, "Accepted invalid class query");
    require(matrix.samples() == 1 && metric::correctCount(matrix) == 0 && metric::confusionCount(matrix, 1, 0) == 1,
            "Rejected update mutated counts");
}

}  // namespace

int main() {
    return rash_test::runCases({
        {"standalone classification metric functions", classificationFunctions},
        {"absent classes, empty metrics, and reset", emptyAndReset},
        {"sample-weighted loss functions", weightedLossFunctions},
        {"invalid classification batches", rejectInvalidBatches},
    });
}
