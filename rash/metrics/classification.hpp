#pragma once

#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace rash::metrics {
namespace classification_detail {

inline std::size_t classWidth(int classes) {
    if (classes <= 0) throw std::invalid_argument("Classification class count must be positive");
    return static_cast<std::size_t>(classes);
}

inline void validateClass(int label, int classes) {
    if (label < 0 || label >= classes) throw std::out_of_range("Classification class index out of range");
}

inline std::size_t scoreRows(const std::vector<double>& scores, std::size_t width) {
    if (scores.size() % width != 0) throw std::invalid_argument("Incomplete classification score row");
    return scores.size() / width;
}

inline int predictedClass(const double* row, std::size_t classes) {
    return static_cast<int>(std::max_element(row, row + classes) - row);
}

inline double ratio(std::size_t numerator, std::size_t denominator) noexcept {
    return denominator == 0 ? 0.0 : static_cast<double>(numerator) / denominator;
}

}  // namespace classification_detail

/// Accumulates counts only. Rows are actual classes and columns are predictions.
class ConfusionMatrix {
   public:
    explicit ConfusionMatrix(int classes) : counts_(matrixSize(classes), 0), classes_(classes) {}

    ConfusionMatrix(const ConfusionMatrix&) = default;
    ConfusionMatrix& operator=(const ConfusionMatrix&) = default;

    int classes() const noexcept { return classes_; }
    std::size_t samples() const noexcept { return samples_; }
    const std::vector<std::size_t>& counts() const noexcept { return counts_; }

   private:
    std::vector<std::size_t> counts_;
    int classes_;
    std::size_t samples_ = 0;

    static std::size_t matrixSize(int classes) {
        const auto width = classification_detail::classWidth(classes);
        if (width > std::vector<std::size_t>().max_size() / width) {
            throw std::length_error("Classification confusion matrix is too large");
        }
        return width * width;
    }

    template <typename Predict>
    void addRows(const std::vector<int>& labels, Predict predictionAt) {
        if (labels.size() > std::numeric_limits<std::size_t>::max() - samples_) {
            throw std::length_error("Classification sample count overflow");
        }
        for (const int label : labels) classification_detail::validateClass(label, classes_);
        const auto width = static_cast<std::size_t>(classes_);
        for (std::size_t row = 0; row < labels.size(); ++row) {
            ++counts_[static_cast<std::size_t>(labels[row]) * width + predictionAt(row)];
        }
        samples_ += labels.size();
    }

    friend void updateConfusionMatrix(ConfusionMatrix&, const std::vector<int>&, const std::vector<int>&);
    friend void updateConfusionMatrixFromScores(ConfusionMatrix&, const std::vector<double>&, const std::vector<int>&);
    friend void resetConfusionMatrix(ConfusionMatrix&) noexcept;
};

/// Convert flat row-major scores to class indices. Ties go to the lowest class index.
inline std::vector<int> predictClasses(const std::vector<double>& scores, int classes) {
    const auto width = classification_detail::classWidth(classes);
    std::vector<int> predictions(classification_detail::scoreRows(scores, width));
    for (std::size_t row = 0; row < predictions.size(); ++row) {
        predictions[row] = classification_detail::predictedClass(scores.data() + row * width, width);
    }
    return predictions;
}

inline void updateConfusionMatrix(ConfusionMatrix& matrix, const std::vector<int>& predictions,
                                  const std::vector<int>& labels) {
    if (predictions.size() != labels.size()) {
        throw std::invalid_argument("Expected one classification prediction per label");
    }
    for (const int prediction : predictions) classification_detail::validateClass(prediction, matrix.classes());
    matrix.addRows(labels, [&](std::size_t row) { return predictions[row]; });
}

inline void updateConfusionMatrixFromScores(ConfusionMatrix& matrix, const std::vector<double>& scores,
                                            const std::vector<int>& labels) {
    const auto width = static_cast<std::size_t>(matrix.classes());
    if (classification_detail::scoreRows(scores, width) != labels.size()) {
        throw std::invalid_argument("Expected one classification score row per label");
    }
    matrix.addRows(labels, [&](std::size_t row) {
        return classification_detail::predictedClass(scores.data() + row * width, width);
    });
}

inline ConfusionMatrix confusionMatrix(const std::vector<int>& predictions, const std::vector<int>& labels,
                                       int classes) {
    ConfusionMatrix matrix(classes);
    updateConfusionMatrix(matrix, predictions, labels);
    return matrix;
}

inline void resetConfusionMatrix(ConfusionMatrix& matrix) noexcept {
    std::fill(matrix.counts_.begin(), matrix.counts_.end(), std::size_t{0});
    matrix.samples_ = 0;
}

inline std::size_t confusionCount(const ConfusionMatrix& matrix, int actual, int predicted) {
    classification_detail::validateClass(actual, matrix.classes());
    classification_detail::validateClass(predicted, matrix.classes());
    return matrix.counts()[static_cast<std::size_t>(actual) * matrix.classes() + predicted];
}

inline std::size_t correctCount(const ConfusionMatrix& matrix) noexcept {
    const auto step = static_cast<std::size_t>(matrix.classes()) + 1;
    std::size_t correct = 0;
    for (std::size_t i = 0; i < matrix.counts().size(); i += step) correct += matrix.counts()[i];
    return correct;
}

inline double accuracy(const std::vector<int>& predictions, const std::vector<int>& labels) {
    if (predictions.size() != labels.size()) {
        throw std::invalid_argument("Expected one classification prediction per label");
    }
    std::size_t correct = 0;
    for (std::size_t i = 0; i < labels.size(); ++i) {
        if (predictions[i] < 0 || labels[i] < 0) throw std::out_of_range("Classification class index out of range");
        correct += predictions[i] == labels[i];
    }
    return classification_detail::ratio(correct, labels.size());
}

inline double accuracy(const ConfusionMatrix& matrix) noexcept {
    return classification_detail::ratio(correctCount(matrix), matrix.samples());
}

inline double precision(const ConfusionMatrix& matrix, int label) {
    classification_detail::validateClass(label, matrix.classes());
    const auto width = static_cast<std::size_t>(matrix.classes());
    const auto& counts = matrix.counts();
    std::size_t predicted = 0;
    for (std::size_t i = label; i < counts.size(); i += width) predicted += counts[i];
    return classification_detail::ratio(counts[static_cast<std::size_t>(label) * (width + 1)], predicted);
}

inline double recall(const ConfusionMatrix& matrix, int label) {
    classification_detail::validateClass(label, matrix.classes());
    const auto width = static_cast<std::size_t>(matrix.classes());
    const auto& counts = matrix.counts();
    const auto offset = static_cast<std::size_t>(label) * width;
    std::size_t actual = 0;
    for (std::size_t column = 0; column < width; ++column) actual += counts[offset + column];
    return classification_detail::ratio(counts[offset + label], actual);
}

inline double f1(const ConfusionMatrix& matrix, int label) {
    const double p = precision(matrix, label);
    const double r = recall(matrix, label);
    const double sum = p + r;
    return sum == 0.0 ? 0.0 : 2.0 * p * r / sum;
}

inline double macroF1(const ConfusionMatrix& matrix) {
    double sum = 0;
    for (int label = 0; label < matrix.classes(); ++label) sum += f1(matrix, label);
    return sum / matrix.classes();
}

}  // namespace rash::metrics
