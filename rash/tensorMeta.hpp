#pragma once
#include <cblas.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "utils.hpp"

#define DOUBLE_MAX std::numeric_limits<double>::infinity()

namespace rash {
namespace detail {

inline std::mt19937& defaultRandomEngine() {
    static thread_local std::mt19937 engine(std::random_device{}());
    return engine;
}

}  // namespace detail

/// Half-open slice bounds. Empty bounds extend to the edge in the direction of step.
struct Slice {
    std::optional<int> start = std::nullopt;
    std::optional<int> stop = std::nullopt;
    int step = 1;
};

/**
 * @class TensorMeta
 * @brief A class to represent tensor data with various operations and transformations.
 */
class TensorMeta {
    friend class TensorImpl;
    int numel = 0;
    std::vector<int> tensorSize;

    static int checkedNumel(const std::vector<int>& shape) {
        int nonzeroProduct = 1;
        bool hasEmptyAxis = false;
        for (int dim : shape) {
            if (dim < 0) throw std::invalid_argument("Tensor dimensions must be nonnegative");
            if (dim == 0) {
                hasEmptyAxis = true;
                continue;
            }
            if (nonzeroProduct > std::numeric_limits<int>::max() / dim) {
                throw std::length_error("Tensor shape exceeds the range of int indexing");
            }
            nonzeroProduct *= dim;
        }
        return hasEmptyAxis ? 0 : nonzeroProduct;
    }

    static int normalizeAxis(int axis, int rank) {
        if (axis < 0) axis += rank;
        if (axis < 0 || axis >= rank) throw std::out_of_range("Tensor axis is out of range");
        return axis;
    }

    friend class Tensor;

    struct SlicePlan {
        std::vector<int> shape;
        std::vector<std::int64_t> strides;
        std::int64_t offset = 0;
        int count = 0;
        int block = 1;
        std::int64_t blockStride = 1;
        int outerRank = 0;

        template <class Copy>
        void forEachBlock(Copy copy) const {
            if (count == 0) return;
            if (block == count) {
                copy(static_cast<std::size_t>(offset), 0, block);
                return;
            }

            std::vector<int> indices(outerRank, 0);
            auto source = offset;
            for (int destination = 0; destination < count; destination += block) {
                copy(static_cast<std::size_t>(source), destination, block);
                for (int axis = outerRank - 1; axis >= 0; --axis) {
                    if (++indices[axis] < shape[axis]) {
                        source += strides[axis];
                        break;
                    }
                    source -= static_cast<std::int64_t>(shape[axis] - 1) * strides[axis];
                    indices[axis] = 0;
                }
            }
        }
    };

    SlicePlan planSlice(const std::vector<Slice>& ranges) const {
        if (ranges.size() > tensorSize.size()) {
            throw std::invalid_argument("Too many slice ranges for the tensor rank");
        }
        SlicePlan plan;
        plan.shape = tensorSize;
        const auto originalStrides = fetchStride(tensorSize);
        plan.strides.assign(originalStrides.begin(), originalStrides.end());
        for (std::size_t axis = 0; axis < ranges.size(); ++axis) {
            const auto& range = ranges[axis];
            const std::int64_t step = range.step;
            if (step == 0) throw std::invalid_argument("Slice step must be nonzero");
            const std::int64_t length = tensorSize[axis];
            const std::int64_t low = step > 0 ? 0 : -1;
            const std::int64_t high = step > 0 ? length : length - 1;
            const auto bound = [&](std::optional<int> index, std::int64_t fallback) {
                if (!index) return fallback;
                std::int64_t value = *index;
                if (value < 0) value += length;
                return std::clamp(value, low, high);
            };
            const auto first = bound(range.start, step > 0 ? low : high);
            const auto last = bound(range.stop, step > 0 ? high : low);
            const auto distance = step > 0 ? last - first : first - last;
            const auto spacing = step > 0 ? step : -step;
            plan.shape[axis] = distance <= 0 ? 0 : static_cast<int>(1 + (distance - 1) / spacing);
            plan.offset += first * originalStrides[axis];
            plan.strides[axis] *= step;
        }
        plan.count = tensorSize.empty() ? numel : checkedNumel(plan.shape);
        if (plan.count == 0) return plan;

        // A trailing contiguous region can be copied as a block in either direction of the operation.
        plan.outerRank = ndim();
        while (plan.outerRank > 0) {
            const int axis = plan.outerRank - 1;
            if (plan.shape[axis] != 1 && plan.strides[axis] != plan.block) break;
            plan.block *= plan.shape[axis];
            --plan.outerRank;
        }
        if (plan.block == 1 && plan.outerRank > 0) {
            // Visit a full strided row before updating the outer coordinates.
            const int axis = --plan.outerRank;
            plan.block = plan.shape[axis];
            plan.blockStride = plan.strides[axis];
        }
        return plan;
    }

    std::vector<Slice> axisSlice(int axis, Slice range) const {
        const int normalized = normalizeAxis(axis, ndim());
        std::vector<Slice> ranges(normalized + 1);
        ranges[normalized] = range;
        return ranges;
    }

    TensorMeta gatherSlice(const SlicePlan& plan) const {
        if (tensorSize.empty()) return *this;
        std::vector<double> values;
        if (plan.blockStride == 1) {
            values.reserve(plan.count);
            plan.forEachBlock([&](std::size_t source, int, int length) {
                const auto* begin = rawData.data() + source;
                values.insert(values.end(), begin, begin + length);
            });
        } else {
            values.resize(plan.count);
            plan.forEachBlock([&](std::size_t source, int destination, int length) {
                auto position = static_cast<std::int64_t>(source);
                for (int index = 0; index < length; ++index, position += plan.blockStride) {
                    values[destination + index] = rawData[static_cast<std::size_t>(position)];
                }
            });
        }
        return TensorMeta(std::move(values), plan.shape);
    }

    TensorMeta scatterSlice(const SlicePlan& plan, const TensorMeta& incoming) const {
        if (tensorSize.empty()) return incoming;
        TensorMeta gradient(tensorSize);
        if (plan.blockStride == 1) {
            plan.forEachBlock([&](std::size_t source, int destination, int length) {
                std::copy_n(incoming.rawData.data() + destination, length, gradient.rawData.data() + source);
            });
        } else {
            plan.forEachBlock([&](std::size_t source, int destination, int length) {
                auto position = static_cast<std::int64_t>(source);
                for (int index = 0; index < length; ++index, position += plan.blockStride) {
                    gradient.rawData[static_cast<std::size_t>(position)] = incoming.rawData[destination + index];
                }
            });
        }
        return gradient;
    }

    static std::vector<int> sortedAxes(std::vector<int> axes, int rank) {
        for (auto& axis : axes) axis = normalizeAxis(axis, rank);
        std::sort(axes.rbegin(), axes.rend());
        if (std::adjacent_find(axes.begin(), axes.end()) != axes.end()) {
            throw std::invalid_argument("Tensor axes must be distinct");
        }
        return axes;
    }

   public:
    std::vector<double> rawData;

    // Data definition
    /**
     * @brief Constructs a TensorMeta object with given data and shape.
     * @param data The raw data.
     * @param size The shape of the tensor.
     * @throws std::runtime_error if the data size does not match the tensor shape.
     */
    TensorMeta(std::vector<double> data, std::vector<int> size)
        : numel(checkedNumel(size)), tensorSize(std::move(size)), rawData(std::move(data)) {
        if (rawData.size() != static_cast<std::size_t>(numel)) {
            throw std::runtime_error("Data size mismatch with tensorSize");
        }
    }

    /**
     * @brief Constructs a scalar TensorMeta object.
     * @param data The scalar value.
     */
    TensorMeta(double data) : numel(1), tensorSize({1}), rawData({data}) {}

    /**
     * @brief Constructs a zero-filled TensorMeta with a given shape.
     * @param size The shape of the tensor.
     */
    TensorMeta(std::vector<int> size)
        : numel(checkedNumel(size)), tensorSize(std::move(size)), rawData(numel, 0.0) {}

    /**
     * @brief Default constructor for TensorMeta.
     */
    TensorMeta() = default;

    TensorMeta(const TensorMeta&) = default;
    TensorMeta& operator=(const TensorMeta&) = default;
    TensorMeta(TensorMeta&&) noexcept = default;
    TensorMeta& operator=(TensorMeta&&) noexcept = default;

    /// Fill uniformly in [0, 1) using the current thread's default engine.
    void fillRandomData() {
        if (!rawData.empty()) init("uniform");
    }

    void init(std::string_view mode) { init(mode, detail::defaultRandomEngine()); }

    template <typename Engine>
    void init(std::string_view mode, Engine& engine) {
        if (mode == "uniform" || mode == "random") {
            fillRandomData(engine, std::uniform_real_distribution<double>{});
        } else if (mode == "normal") {
            fillRandomData(engine, std::normal_distribution<double>{});
        } else if (mode == "skewed") {
            fillRandomData(engine, std::lognormal_distribution<double>{});
        } else {
            throw std::invalid_argument("Unknown tensor initialization mode");
        }
    }

    /// Draw once per element. A caller-owned distribution retains its state between fills.
    template <typename Engine, typename Distribution>
    void fillRandomData(Engine& engine, Distribution&& distribution) {
        for (double& value : rawData) value = distribution(engine);
    }

    /**
     * @brief Updates all tensor elements to a specified value.
     * @param value The new value for all elements.
     */
    void updateAll(double value) { rawData.assign(numel, value); }

    /**
     * @brief Shows the tensor data in a formatted manner.
     * @param os The output stream.
     * @param shape The shape of the tensor.
     * @param flattenedData The flattened data of the tensor.
     * @param startIdx The starting index for displaying.
     */
    static void showRecursive(std::ostream& os, std::vector<int> shape, const std::vector<double>& flattenedData,
                              int startIdx = 0) {
        if (shape.empty()) {
            if (flattenedData.empty()) {
                os << "[]";
            } else {
                os << flattenedData[startIdx];
            }
        } else if (shape[0] == 0) {
            os << "[]";
        } else if (shape.size() == 1) {
            os << "[";
            for (int i = startIdx; i < startIdx + shape[0] - 1; i++) {
                os << flattenedData[i] << " ,";
            }
            os << flattenedData[startIdx + shape[0] - 1] << "]";
        } else {
            std::vector<int> childShape(shape.begin() + 1, shape.end());
            int totalElPerDim = 1;
            for (auto el : childShape) {
                totalElPerDim *= el;
            }
            os << "[";
            for (int i = 0; i < shape[0] - 1; i++) {
                showRecursive(os, childShape, flattenedData, startIdx + (i * totalElPerDim));
                os << ", \n";
            }
            showRecursive(os, childShape, flattenedData, startIdx + ((shape[0] - 1) * totalElPerDim));
            os << "]";
        }
    }

    /**
     * @brief Displays the tensor in a formatted manner.
     */
    static void display(std::ostream& oss, const TensorMeta& meta) {
        showRecursive(oss, meta.tensorSize, meta.rawData, 0);
    }

    /**
     * @brief Overloads the output stream operator for printing tensors.
     */
    friend std::ostream& operator<<(std::ostream& os, const TensorMeta& meta) {
        meta.display(os, meta);
        return os;
    }

    /**
     * @brief Removes singleton dimensions from the tensor.
     * @param dims The dimensions to be squeezed.
     * @return A new TensorMeta object with squeezed dimensions.
     */
    TensorMeta squeeze(std::vector<int> dims) const {
        std::vector<int> newSize(tensorSize);
        for (const int axis : sortedAxes(std::move(dims), ndim())) {
            if (tensorSize[axis] == 1) newSize.erase(newSize.begin() + axis);
        }

        return TensorMeta(rawData, newSize);
    }

    /**
     * @brief Removes a singleton dimension.
     * @param dim The dimension to be squeezed.
     * @return A new TensorMeta object.
     */
    TensorMeta squeeze(int dim = 0) const {
        std::vector<int> dims = {dim};
        return squeeze(dims);
    }

    /**
     * @brief Expands the tensor by inserting a singleton dimension.
     * @param dim The position of the new dimension.
     * @return A new TensorMeta object.
     */
    TensorMeta unsqueeze(int dim = 0) const {
        std::vector<int> newSize(tensorSize);
        newSize.insert(newSize.begin() + normalizeAxis(dim, ndim() + 1), 1);
        return TensorMeta(rawData, newSize);
    }

    /// Copy the values in storage order into a shape with the same element count.
    TensorMeta reshape(std::vector<int> shape) const {
        return TensorMeta(rawData, std::move(shape));
    }

    /**
     * @brief Computes the broadcasted shape for two tensors.
     * @param sz1 The shape of the first tensor.
     * @param sz2 The shape of the second tensor.
     * @return The broadcasted shape.
     * @throws std::length_error if broadcasting is not possible.
     */
    static std::vector<int> fetchBroadcastedSize(const std::vector<int>& sz1, const std::vector<int>& sz2) {
        return broadcastPrefix(sz1, static_cast<int>(sz1.size()), sz2, static_cast<int>(sz2.size()));
    }

    /**
     * @brief Computes the broadcasted shape for two tensors.
     * @param dat1 The first tensor.
     * @param dat2 The second tensor.
     * @return The broadcasted shape.
     */
    static std::vector<int> fetchBroadcastedSize(const TensorMeta& dat1, const TensorMeta& dat2) {
        return fetchBroadcastedSize(dat1.tensorSize, dat2.tensorSize);
    }

    static std::vector<int> fetchStride(const TensorMeta& data) { return fetchStride(data.tensorSize); }

    static std::vector<int> fetchStride(const std::vector<int>& shape) {
        int currDimStride = 1;
        std::vector<int> stride(shape.size(), 0);
        for (int idx = static_cast<int>(shape.size()) - 1; idx >= 0; idx--) {
            stride[idx] = currDimStride;
            currDimStride *= shape[idx];
        }

        return stride;
    }

    /**
     * @brief Computes the flat index for given indices in a tensor with a given shape and stride.
     * @param indices The indices in multi-dimensional space.
     * @param shape The shape of the tensor.
     * @param stride The stride of the tensor.
     * @return The computed flat index.
     */
    static int getIndex(const std::vector<int>& indices, const std::vector<int>& shape,
                        const std::vector<int>& stride) {
        int idx = 0;
        int dimOffset = indices.size() - shape.size();

        for (size_t i = 0; i < shape.size(); ++i) {
            idx += (shape[i] == 1) ? 0 : indices[i + dimOffset] * stride[i];
        }

        return idx;
    }

    /**
     * @brief Performs element-wise broadcasting operation on two tensors.
     * @param dat1 The first tensor.
     * @param dat2 The second tensor.
     * @param op The operation function.
     * @return The resulting tensor after applying the operation.
     */
    template <typename Op>
    static TensorMeta broadcast(const TensorMeta& dat1, const TensorMeta& dat2, Op op) {
        if ((dat1.ndim() == 0 && dat1.numel == 0) || (dat2.ndim() == 0 && dat2.numel == 0)) {
            throw std::invalid_argument("Cannot broadcast a default-constructed TensorMeta");
        }
        if (dat1.tensorSize == dat2.tensorSize) {
            TensorMeta out(dat1.tensorSize);
            std::transform(dat1.rawData.begin(), dat1.rawData.end(), dat2.rawData.begin(),
                           out.rawData.begin(), op);
            return out;
        }
        if (dat2.ndim() == 1 && dat2.tensorSize[0] == 1 && dat1.ndim() > 0) {
            const double scalar = dat2.rawData[0];
            return transform(dat1, [&op, scalar](double value) { return op(value, scalar); });
        }
        if (dat1.ndim() == 1 && dat1.tensorSize[0] == 1 && dat2.ndim() > 0) {
            const double scalar = dat1.rawData[0];
            return transform(dat2, [&op, scalar](double value) { return op(scalar, value); });
        }

        TensorMeta out(fetchBroadcastedSize(dat1, dat2));
        const std::array strides{broadcastStrides(dat1.tensorSize, out.ndim()),
                                 broadcastStrides(dat2.tensorSize, out.ndim())};
        forEachBroadcastRow(out.tensorSize, out.numel, strides, [&](int start, const auto& offsets, int width) {
            const auto* left = dat1.rawData.data() + offsets[0];
            const auto* right = dat2.rawData.data() + offsets[1];
            auto* output = out.rawData.data() + start;
            const int leftStep = strides[0].back();
            const int rightStep = strides[1].back();

            if (leftStep == 1 && rightStep == 1) {
                for (int col = 0; col < width; ++col) output[col] = op(left[col], right[col]);
            } else {
                for (int col = 0; col < width; ++col) output[col] = op(left[col * leftStep], right[col * rightStep]);
            }
        });
        return out;
    }

    template <typename Op>
    static TensorMeta transform(const TensorMeta& meta, Op op) {
        if (meta.ndim() == 0 && meta.numel == 0) return meta;
        TensorMeta out(meta.tensorSize);
        std::transform(meta.rawData.begin(), meta.rawData.end(), out.rawData.begin(), op);
        return out;
    }

    // Add a broadcast gradient into this tensor, summing over the expanded axes.
    void addBroadcastGradient(const TensorMeta& incoming) {
        if (tensorSize == incoming.tensorSize) {
            addSameShape(incoming);
            return;
        }

        const int rankOffset = incoming.ndim() - ndim();
        if (rankOffset < 0) {
            throw std::invalid_argument("Gradient rank is smaller than the target rank");
        }
        for (int dim = 0; dim < ndim(); ++dim) {
            if (tensorSize[dim] != 1 && tensorSize[dim] != incoming.tensorSize[dim + rankOffset]) {
                throw std::invalid_argument("Gradient shape cannot be reduced to the target shape");
            }
        }

        const std::array<std::vector<int>, 1> strides{broadcastStrides(tensorSize, incoming.ndim())};
        forEachBroadcastRow(incoming.tensorSize, incoming.numel, strides,
                            [&](int start, const auto& offsets, int width) {
            const auto* source = incoming.rawData.data() + start;
            auto* destination = rawData.data() + offsets[0];
            if (strides[0].back() == 0) {
                double sum = *destination;
                for (int col = 0; col < width; ++col) sum += source[col];
                *destination = sum;
            } else {
                for (int col = 0; col < width; ++col) destination[col] += source[col];
            }
        });
    }

   private:
    void addSameShape(const TensorMeta& other) {
        std::transform(rawData.begin(), rawData.end(), other.rawData.begin(), rawData.begin(),
                       [](double left, double right) { return left + right; });
    }

    template <std::size_t Operands, typename Visit>
    static void forEachBroadcastRow(const std::vector<int>& shape, int count,
                                    const std::array<std::vector<int>, Operands>& strides, Visit visit) {
        if (count == 0) return;

        const int lastAxis = static_cast<int>(shape.size()) - 1;
        const int width = shape.back();
        std::vector<int> indices(lastAxis, 0);
        std::array<int, Operands> offsets{};
        for (int start = 0; start < count; start += width) {
            visit(start, offsets, width);
            for (int axis = lastAxis - 1; axis >= 0; --axis) {
                const bool advance = ++indices[axis] < shape[axis];
                const int step = advance ? 1 : 1 - shape[axis];
                for (std::size_t operand = 0; operand < Operands; ++operand) {
                    offsets[operand] += step * strides[operand][axis];
                }
                if (advance) break;
                indices[axis] = 0;
            }
        }
    }

    static std::vector<int> broadcastStrides(const std::vector<int>& shape, int rank) {
        std::vector<int> strides(rank, 0);
        int stride = 1;
        for (int dim = static_cast<int>(shape.size()) - 1, axis = rank - 1; dim >= 0; --dim, --axis) {
            strides[axis] = shape[dim] == 1 ? 0 : stride;
            stride *= shape[dim];
        }
        return strides;
    }

   public:
    /**
     * @brief Returns the number of dimensions of the tensor.
     * @return The number of dimensions.
     */
    int ndim() const { return tensorSize.size(); }

    int size(int axis) const { return tensorSize[normalizeAxis(axis, ndim())]; }

    /**
     * @brief Returns the shape of the tensor.
     * @return The shape of the tensor.
     */
    std::vector<int> shape() const { return tensorSize; }

    bool hasSameShape(const TensorMeta& other) const { return tensorSize == other.tensorSize; }

    // Elementwise operators

    /**
     * @brief Computes the element-wise/broadcastabed addition of two tensors.
     * @param other The other tensor.
     * @return A new tensor with the result of the addition.
     */
    TensorMeta operator+(const TensorMeta& other) const {
        auto op = [](double val1, double val2) { return val1 + val2; };
        return TensorMeta::broadcast(*this, other, op);
    }

    /**
     * @brief Computes the element-wise/broadcastabed addition of a tensor and a scalar.
     * @param other The scalar value.
     * @return A new tensor with the result of the addition.
     */
    TensorMeta operator+(double other) const {
        return transform(*this, [other](double value) { return value + other; });
    }

    /**
     * @brief Computes the element-wise/broadcastabed addition of two tensors and assigns the result to the first
     * tensor.
     * @param other The other tensor.
     * @return A reference to the current tensor.
     * @throws std::runtime_error if the shapes are not compatible.
     */
    TensorMeta& operator+=(const TensorMeta& other) {
        if (tensorSize == other.tensorSize) {
            addSameShape(other);
        } else {
            *this = *this + other;
        }
        return *this;
    }

    /**
     * @brief Computes the element-wise/broadcastabed negation of the tensor.
     * @return A new tensor with the result of the negation.
     */
    TensorMeta operator-() const {
        return transform(*this, [](double value) { return 0.0 - value; });
    }

    /**
     * @brief Computes the element-wise/broadcastabed subtraction of two tensors.
     * @param other The other tensor.
     * @return A new tensor with the result of the subtraction.
     */
    TensorMeta operator-(const TensorMeta& other) const {
        auto op = [](double val1, double val2) { return val1 - val2; };
        return TensorMeta::broadcast(*this, other, op);
    }

    /**
     * @brief Computes the element-wise/broadcastabed subtraction of a tensor and a scalar.
     * @param other The scalar value.
     * @return A new tensor with the result of the subtraction.
     * @throws std::runtime_error if the shapes are not compatible.
     */
    TensorMeta operator-(double other) const {
        return transform(*this, [other](double value) { return value - other; });
    }

    /**
     * @brief Computes the element-wise/broadcastabed subtraction of two tensors and assigns the result to the first
     * tensor.
     * @param other The other tensor.
     * @return A reference to the current tensor.
     * @throws std::runtime_error if the shapes are not compatible.
     */
    TensorMeta& operator-=(const TensorMeta& other) {
        auto op = [](double val1, double val2) { return val1 - val2; };
        if (tensorSize == other.tensorSize) {
            std::transform(rawData.begin(), rawData.end(), other.rawData.begin(), rawData.begin(), op);
        } else {
            *this = TensorMeta::broadcast(*this, other, op);
        }
        return *this;
    }

    /**
     * @brief Computes the element-wise/broadcastabed multiplication of two tensors.
     * @param other The other tensor.
     * @return A new tensor with the result of the multiplication.
     */
    TensorMeta operator*(const TensorMeta& other) const {
        auto op = [](double val1, double val2) { return val1 * val2; };
        return TensorMeta::broadcast(*this, other, op);
    }

    /**
     * @brief Computes the element-wise/broadcastabed multiplication of a tensor and a scalar.
     * @param other The scalar value.
     * @return A new tensor with the result of the multiplication.
     */
    TensorMeta operator*(const double other) const {
        return transform(*this, [other](double value) { return value * other; });
    }

    TensorMeta operator/(const TensorMeta& other) const {
        auto op = [](double val1, double val2) { return val1 / val2; };
        return TensorMeta::broadcast(*this, other, op);
    }

    /**
     * @brief Computes the element-wise/broadcastabed/broadcastabed division of a tensor and a scalar.
     * @param other The scalar value.
     * @return A new tensor with the result of the division.
     */
    TensorMeta operator/(double other) const {
        return transform(*this, [other](double value) { return value / other; });
    }

    /**
     * @brief Computes element-wise/broadcastabed greater than operation.
     * @param other The other tensor.
     * @return A new tensor with the result of the operation.
     * @throws std::runtime_error if the shapes are not compatible.
     */
    TensorMeta operator>(const TensorMeta& other) const {
        auto op = [](double val1, double val2) { return val1 > val2; };
        return TensorMeta::broadcast(*this, other, op);
    }

    /**
     * @brief Computes element-wise/broadcastabed greater than operation with a scalar.
     * @param other The scalar value.
     * @return A new tensor with the result of the operation.
     */
    TensorMeta operator>(double other) const {
        return transform(*this, [other](double value) { return value > other; });
    }

    /**
     * @brief Computes element-wise/broadcastabed greater than or equal to operation.
     * @param other The other tensor.
     * @return A new tensor with the result of the operation.
     */
    TensorMeta operator>=(const TensorMeta& other) const {
        auto op = [](double val1, double val2) { return val1 >= val2; };
        return TensorMeta::broadcast(*this, other, op);
    }

    /**
     * @brief Computes element-wise/broadcastabed greater than or equal to operation with a scalar.
     * @param other The scalar value.
     * @return A new tensor with the result of the operation.
     */
    TensorMeta operator>=(double other) const {
        return transform(*this, [other](double value) { return value >= other; });
    }

    /**
     * @brief Computes element-wise/broadcastabed less than operation.
     * @param other The other tensor.
     * @return A new tensor with the result of the operation.
     */
    TensorMeta operator<(const TensorMeta& other) const {
        auto op = [](double val1, double val2) { return val1 < val2; };
        return TensorMeta::broadcast(*this, other, op);
    }

    /**
     * @brief Computes element-wise/broadcastabed less than operation with a scalar.
     * @param other The scalar value.
     * @return A new tensor with the result of the operation.
     */
    TensorMeta operator<(double other) const {
        return transform(*this, [other](double value) { return value < other; });
    }

    /**
     * @brief Computes element-wise/broadcastabed less than or equal to operation.
     * @param other The other tensor.
     * @return A new tensor with the result of the operation.
     */
    TensorMeta operator<=(const TensorMeta& other) const {
        auto op = [](double val1, double val2) { return val1 <= val2; };
        return TensorMeta::broadcast(*this, other, op);
    }

    /**
     * @brief Computes element-wise/broadcastabed less than or equal to operation with a scalar.
     * @param other The scalar value.
     * @return A new tensor with the result of the operation.
     */
    TensorMeta operator<=(double other) const {
        return transform(*this, [other](double value) { return value <= other; });
    }

    static TensorMeta pow(const TensorMeta& meta, double power) {
        if (power == 2.0) {
            return transform(meta, [](double value) { return value * value; });
        }
        return transform(meta, [power](double value) { return std::pow(value, power); });
    }

    /**
     * @brief Computes the element-wise/broadcastabed exponential of the tensor.
     * @param meta The input tensor.
     * @return A tensor with exponentiated values.
     */
    static TensorMeta exp(const TensorMeta& meta) {
        return transform(meta, [](double value) { return std::exp(value); });
    }

    static TensorMeta exp2(const TensorMeta& meta) {
        return transform(meta, [](double value) { return std::exp2(value); });
    }

    static TensorMeta expm1(const TensorMeta& meta) {
        return transform(meta, [](double value) { return std::expm1(value); });
    }

    static TensorMeta sqrt(const TensorMeta& meta) {
        return transform(meta, [](double value) { return std::sqrt(value); });
    }

    static TensorMeta log(const TensorMeta& meta) {
        return transform(meta, [](double value) { return std::log(value); });
    }

    static TensorMeta log2(const TensorMeta& meta) {
        return transform(meta, [](double value) { return std::log2(value); });
    }

    static TensorMeta log10(const TensorMeta& meta) {
        return transform(meta, [](double value) { return std::log10(value); });
    }

    static TensorMeta log1p(const TensorMeta& meta) {
        return transform(meta, [](double value) { return std::log1p(value); });
    }

    static TensorMeta sin(const TensorMeta& meta) {
        return transform(meta, [](double value) { return std::sin(value); });
    }

    static TensorMeta cos(const TensorMeta& meta) {
        return transform(meta, [](double value) { return std::cos(value); });
    }

    static TensorMeta tan(const TensorMeta& meta) {
        return transform(meta, [](double value) { return std::tan(value); });
    }

    static TensorMeta asin(const TensorMeta& meta) {
        return transform(meta, [](double value) { return std::asin(value); });
    }

    static TensorMeta acos(const TensorMeta& meta) {
        return transform(meta, [](double value) { return std::acos(value); });
    }

    static TensorMeta atan(const TensorMeta& meta) {
        return transform(meta, [](double value) { return std::atan(value); });
    }

    static TensorMeta atan2(const TensorMeta& y, const TensorMeta& x) {
        return broadcast(y, x, [](double yValue, double xValue) { return std::atan2(yValue, xValue); });
    }

    static TensorMeta sinh(const TensorMeta& meta) {
        return transform(meta, [](double value) { return std::sinh(value); });
    }

    static TensorMeta cosh(const TensorMeta& meta) {
        return transform(meta, [](double value) { return std::cosh(value); });
    }

    /**
     * @brief Computes the element-wise/broadcastabed absolute value of the tensor.
     * @param meta The input tensor.
     * @return A tensor with absolute values.
     */
    static TensorMeta abs(const TensorMeta& meta) {
        return transform(meta, [](double value) { return std::abs(value); });
    }

    /**
     * @brief Converts a scalar tensor to a double.
     * @return The scalar value.
     * @throws std::runtime_error if the tensor is not a scalar.
     */
    operator double() const {
        if (numel == 1 && (ndim() == 0 || (ndim() == 1 && tensorSize[0] == 1))) {
            return rawData[0];
        } else {
            throw std::runtime_error("Higher Dimensional data can't be converted to Scalar-type");
        }
    }

    // Matrix multiplication
    /**
     * @brief Validates if two tensors can be multiplied using matrix multiplication.
     * @param dat1 The first tensor.
     * @param dat2 The second tensor.
     * @return True if matrix multiplication is valid, false otherwise.
     */
    static bool validateMatmul(const TensorMeta& dat1, const TensorMeta& dat2) {
        try {
            fetchMatmulSize(dat1, dat2);
            return true;
        } catch (const std::logic_error&) {
            return false;
        }
    }

    /**
     * @brief Computes the output shape for matrix multiplication, considering broadcasting rules.
     * @param dat1 First tensor metadata.
     * @param dat2 Second tensor metadata.
     * @return The shape of the resulting matrix after matmul.
     * @throws std::logic_error If shapes are incompatible for matrix multiplication.
     */
    static std::vector<int> fetchMatmulSize(const TensorMeta& dat1, const TensorMeta& dat2) {
        const auto left = matrixShape(dat1, true);
        const auto right = matrixShape(dat2, false);
        if (left.size() < 2 || right.size() < 2 || left.back() != right[right.size() - 2]) {
            throw std::invalid_argument("Tensor shapes are incompatible for matmul");
        }
        auto result = matmulBatchShape(left, right);
        if (dat1.ndim() != 1) result.push_back(left[left.size() - 2]);
        if (dat2.ndim() != 1) result.push_back(right.back());
        if (result.empty()) result.push_back(1);
        return result;
    }

    /**
     * @brief Performs atomic matrix multiplication using BLAS (cblas_dgemm).
     * @param A First matrix (flattened vector).
     * @param B Second matrix (flattened vector).
     * @param out Output matrix (flattened vector).
     * @param offSetA Offset in A.
     * @param offSetB Offset in B.
     * @param offSetOut Offset in output matrix.
     * @param M Number of rows in A and output matrix.
     * @param K Number of columns in A and rows in B.
     * @param N Number of columns in B and output matrix.
     * @param transposeA Whether to read A as transposed.
     * @param transposeB Whether to read B as transposed.
     */
    static void matmulAtomic(const std::vector<double>& A, const std::vector<double>& B, std::vector<double>& out,
                             int offSetA, int offSetB, int offSetOut, int M, int K, int N,
                             bool transposeA = false, bool transposeB = false) {
        assert(A.size() >= static_cast<std::size_t>(offSetA + M * K) && "A vector is too small!");
        assert(B.size() >= static_cast<std::size_t>(offSetB + K * N) && "B vector is too small!");
        assert(out.size() >= static_cast<std::size_t>(offSetOut + M * N) && "Output vector is too small!");
        if (M == 0 || N == 0 || K == 0) return;

        cblas_dgemm(CblasRowMajor, transposeA ? CblasTrans : CblasNoTrans,
                    transposeB ? CblasTrans : CblasNoTrans, M, N, K, 1.0,
                    A.data() + offSetA, transposeA ? M : K,
                    B.data() + offSetB, transposeB ? K : N, 0.0, out.data() + offSetOut, N);
    }

    /**
     * @brief Computes the batch index offset for a given batch shape and strides.
     * @param shape Shape of the tensor.
     * @param stride Stride of the tensor.
     * @param indices Batch indices to compute offset.
     * @return The computed offset for the batch index.
     */
    static int getMatmulBatchIndex(const std::vector<int>& shape, const std::vector<int>& stride,
                                   const std::vector<int>& indices) {
        int offSet = 0;
        const int batchRank = static_cast<int>(shape.size()) - 2;
        const int dimShift = static_cast<int>(indices.size()) - batchRank;
        for (int idx = 0; idx < batchRank; ++idx) {
            offSet += (shape[idx] == 1) ? 0 : indices[idx + dimShift] * stride[idx];
        }
        return offSet;
    }

    /**
     * @brief Performs batched matrix multiplication with broadcasting.
     * @param dat1 First tensor metadata.
     * @param dat2 Second tensor metadata.
     * @return The metadata of the resulting tensor after batched matrix multiplication.
     */
    static TensorMeta matmulBroadcast(const TensorMeta& dat1, const TensorMeta& dat2) {
        return matmulMatrices(dat1, dat1.tensorSize, dat2, dat2.tensorSize);
    }

    static TensorMeta matmul(const TensorMeta& dat1, const TensorMeta& dat2) {
        const bool leftVector = dat1.ndim() == 1;
        const bool rightVector = dat2.ndim() == 1;
        if (!leftVector && !rightVector) {
            return matmulBroadcast(dat1, dat2);
        }

        TensorMeta out = matmulMatrices(dat1, matrixShape(dat1, true), dat2, matrixShape(dat2, false));
        if (rightVector) out.tensorSize.pop_back();
        if (leftVector) out.tensorSize.erase(out.tensorSize.end() - (rightVector ? 1 : 2));
        if (out.tensorSize.empty()) out.tensorSize.push_back(1);
        return out;
    }

    static TensorMeta matmulGradient(const TensorMeta& left, const TensorMeta& right,
                                    const TensorMeta& incoming, bool forLeft) {
        const bool leftVector = left.ndim() == 1;
        const bool rightVector = right.ndim() == 1;
        if (!leftVector && !rightVector) {
            if (forLeft) {
                return matmulMatrices(incoming, incoming.tensorSize, right, right.tensorSize, false, true);
            }
            return matmulMatrices(left, left.tensorSize, incoming, incoming.tensorSize, true, false);
        }

        // Restore the matrix axes omitted by vector matmul, without copying any data.
        auto incomingShape = incoming.tensorSize;
        if (leftVector && rightVector) {
            incomingShape = {1, 1};
        } else if (leftVector) {
            incomingShape.insert(incomingShape.end() - 1, 1);
        } else {
            incomingShape.push_back(1);
        }

        if (forLeft) {
            auto grad = matmulMatrices(incoming, incomingShape, right, matrixShape(right, false), false, true);
            if (leftVector) grad.tensorSize.erase(grad.tensorSize.end() - 2);
            return grad;
        }
        auto grad = matmulMatrices(left, matrixShape(left, true), incoming, incomingShape, true, false);
        if (rightVector) grad.tensorSize.pop_back();
        return grad;
    }

   private:
    static std::vector<int> broadcastPrefix(const std::vector<int>& sz1, int leftRank,
                                            const std::vector<int>& sz2, int rightRank) {
        const int rank = std::max(leftRank, rightRank);
        std::vector<int> result(rank);
        for (int offset = 1; offset <= rank; ++offset) {
            const int left = offset <= leftRank ? sz1[leftRank - offset] : 1;
            const int right = offset <= rightRank ? sz2[rightRank - offset] : 1;
            if (left != right && left != 1 && right != 1) {
                throw std::length_error("Tensor shapes cannot be broadcast together");
            }
            result[rank - offset] = left == 1 ? right : left;
        }
        return result;
    }

    static std::vector<int> matmulBatchShape(const std::vector<int>& left, const std::vector<int>& right) {
        return broadcastPrefix(left, static_cast<int>(left.size()) - 2, right, static_cast<int>(right.size()) - 2);
    }

    static std::vector<int> matrixShape(const TensorMeta& meta, bool leftOperand) {
        if (meta.ndim() != 1) return meta.tensorSize;
        if (leftOperand) return {1, meta.tensorSize[0]};
        return {meta.tensorSize[0], 1};
    }

    static TensorMeta matmulMatrices(const TensorMeta& left, const std::vector<int>& leftShape,
                                    const TensorMeta& right, const std::vector<int>& rightShape,
                                    bool transposeLeft = false, bool transposeRight = false) {
        if (leftShape.size() < 2 || rightShape.size() < 2) {
            throw std::invalid_argument("Matrix multiplication requires at least two matrix axes");
        }

        const int leftRows = leftShape[leftShape.size() - 2];
        const int leftCols = leftShape.back();
        const int rightRows = rightShape[rightShape.size() - 2];
        const int rightCols = rightShape.back();
        const int M = transposeLeft ? leftCols : leftRows;
        const int K = transposeLeft ? leftRows : leftCols;
        const int N = transposeRight ? rightRows : rightCols;
        if (K != (transposeRight ? rightCols : rightRows)) {
            throw std::runtime_error("Inconsistent data dimension, unable to perform matmul");
        }

        if (leftShape.size() == 2 && rightShape.size() == 2) {
            TensorMeta out(std::vector<int>{M, N});
            matmulAtomic(left.rawData, right.rawData, out.rawData, 0, 0, 0, M, K, N,
                         transposeLeft, transposeRight);
            return out;
        }

        const auto batchShape = matmulBatchShape(leftShape, rightShape);
        const int batches = checkedNumel(batchShape);
        auto outShape = batchShape;
        outShape.push_back(M);
        outShape.push_back(N);
        TensorMeta out(std::move(outShape));
        const auto leftStrides = fetchStride(leftShape);
        const auto rightStrides = fetchStride(rightShape);
        std::vector<int> indices(batchShape.size(), 0);
        for (int batch = 0; batch < batches; ++batch) {
            const int leftOffset = getMatmulBatchIndex(leftShape, leftStrides, indices);
            const int rightOffset = getMatmulBatchIndex(rightShape, rightStrides, indices);
            matmulAtomic(left.rawData, right.rawData, out.rawData, leftOffset, rightOffset, batch * M * N, M, K, N,
                         transposeLeft, transposeRight);
            for (int dim = static_cast<int>(indices.size()) - 1; dim >= 0; --dim) {
                if (++indices[dim] < batchShape[dim]) break;
                indices[dim] = 0;
            }
        }
        return out;
    }

   public:

// Reduce
    /**
     * @brief Computes the output shape after squeezing a tensor along given axes.
     * @param origShape Original shape of the tensor.
     * @param axis Axes along which to squeeze (optional).
     * @param keepdims If true, keeps dimensions as 1 instead of removing them.
     * @return The squeezed shape of the tensor.
     */
    static std::vector<int> fetchSqueezedShape(const std::vector<int>& origShape, std::vector<int> axis = {},
                                               bool keepdims = false) {
        if (!axis.size()) {
            return {1};
        }
        std::set<int> axes(axis.begin(), axis.end());
        std::vector<int> finShape(origShape.begin(), origShape.end());
        std::set<int>::reverse_iterator it;
        for (it = axes.rbegin(); it != axes.rend(); ++it) {
            int dim = *it;
            if (dim >= 0 && dim < static_cast<int>(origShape.size())) {
                if (keepdims) {
                    finShape[dim] = 1;
                } else {
                    finShape.erase(finShape.begin() + dim);
                }
            }
        }
        if (finShape.empty())
            finShape = {1};

        return finShape;
    }

    /**
     * @brief Performs atomic summation while considering squeezed dimensions.
     * @param indices Indices of the base tensor.
     * @param baseMeta Input tensor data.
     * @param outMeta Output tensor data.
     * @param baseShape Shape of the input tensor.
     * @param baseStride Stride of the input tensor.
     * @param outShape Shape of the output tensor.
     * @param outStride Stride of the output tensor.
     * @param axis Axes along which to sum.
     * @param keepdims If true, retains reduced dimensions as size 1.
     */
    void squeezedSumAtomic(const std::vector<int>& indices, const std::vector<double>& baseMeta,
                           std::vector<double>& outMeta, const std::vector<int>& baseShape,
                           const std::vector<int>& baseStride, const std::vector<int>& outShape,
                           const std::vector<int>& outStride, const std::vector<int>& axis, bool keepdims = false) {
        // Fetch output indices
        std::vector<int> outIndices = indices;
        if (!keepdims)
            outIndices = fetchSqueezedShape(indices, axis);

        // Find actual indices in flattened data
        int baseIdx = getIndex(indices, baseShape, baseStride);
        int outIdx = getIndex(outIndices, outShape, outStride);

        //  In place Sum Operation
        outMeta[outIdx] += baseMeta[baseIdx];
    }

    /**
     * @brief Determines the broadcasted axes when expanding one tensor to match another.
     * @param base Original tensor metadata.
     * @param broadcasted Expanded tensor metadata.
     * @return A pair containing axes to broadcast and added dimensions.
     */
    static std::pair<std::vector<int>, std::vector<int>> fetchBroadcastedAxes(const TensorMeta& base,
                                                                              const TensorMeta& broadcasted) {
        std::vector<int> axes;
        std::vector<int> addedDims;
        int shift = broadcasted.ndim() - base.ndim();
        for (int i = 0; i < shift; ++i) addedDims.push_back(i);
        for (int i = 0; i < base.ndim(); ++i) {
            if (base.tensorSize[i] != broadcasted.tensorSize[i + shift]) {
                axes.push_back(i + shift);
            }
        }

        return {axes, addedDims};
    }

    /**
     * @brief Fetches reduction axis information for a given tensor and axis.
     *
     * This function computes the necessary values for reducing a tensor along a specified axis:
     *
     * - `jump`: The stride for accessing elements in the flattened array.
     *
     * - `numBatches`: The number of independent reductions that occur.
     *
     * - `incrementBatchIdx`: The step size to move between batches during reduction.
     *
     * - `outShape`: The shape of the output tensor after reduction.
     *
     * @param meta The metadata of the input tensor.
     * @param axis The axis along which reduction is performed.
     * @param keepDims If true, keeps the reduced dimension as size 1; otherwise, it is removed.
     * @return A tuple containing (jump, numBatches, incrementBatchIdx, outShape).
     */
    static std::tuple<int, int, int, std::vector<int>> fetchReduceAxInfo(const TensorMeta& meta, int axis,
                                                                         bool keepDims = false) {
        axis = normalizeAxis(axis, meta.ndim());
        auto outShape = meta.tensorSize;
        if (keepDims) {
            outShape[axis] = 1;
        } else {
            outShape.erase(outShape.begin() + axis);
            if (outShape.empty()) outShape.push_back(1);
        }
        int jump = 1;
        int numBatches = 1;
        for (int i = 0; i < meta.ndim(); i++) {
            if (i < axis)
                numBatches *= meta.tensorSize[i];
            if (i > axis)
                jump *= meta.tensorSize[i];
        }
        int incrementBatchIdx = jump * meta.tensorSize[axis];

        return std::make_tuple(jump, numBatches, incrementBatchIdx, std::move(outShape));
    }

    /**
     * @brief Performs reduction along multiple axes using a given operation.
     *
     * This function applies reduction sequentially over multiple axes, reducing one at a time.
     * The reduction function (e.g., sum, max, min) is applied to each axis in order.
     *
     * @param meta The input tensor metadata.
     * @param axis A list of axes along which to perform the reduction.
     * @param op A binary function defining the reduction operation.
     * @param keepDims If true, retains reduced dimensions as size 1.
     * @param initVal The initial value for the reduction operation.
     * @return A new TensorMeta object representing the reduced tensor.
     */
    template <typename Op>
    static TensorMeta reduce(const TensorMeta& meta, std::vector<int> axis, Op op,
                             bool keepDims = false, double initVal = 0) {
        // If no axis specified then perform on the whole data
        if (axis.size() == 0) {
            axis = arange(0, meta.ndim());
        }
        if (axis.empty()) {
            return meta;
        }
        axis = sortedAxes(std::move(axis), meta.ndim());
        TensorMeta out = reduceSingle(meta, axis.front(), op, keepDims, initVal);
        for (auto it = axis.begin() + 1; it != axis.end(); ++it) {
            out = reduceSingle(out, *it, op, keepDims, initVal);
        }
        return out;
    }

    /**
     * @brief Performs reduction along a single axis.
     *
     * This function reduces the tensor along the specified axis using the provided binary operation.
     * It utilizes precomputed stride and batch size information for optimized indexing.
     *
     * @param meta The input tensor metadata.
     * @param ax The axis along which reduction is performed.
     * @param op A binary function defining the reduction operation (e.g., sum, max).
     * @param keepDims If true, retains the reduced dimension as size 1.
     * @param initVal The initial value for the reduction operation.
     * @return A new TensorMeta object representing the reduced tensor.
     */
    template <typename Op>
    static TensorMeta reduceSingle(const TensorMeta& meta, int ax, Op op,
                                   bool keepDims = false, double initVal = 0) {
        auto [jump, numBatches, incrementBatchIdx, outShape] = fetchReduceAxInfo(meta, ax, keepDims);
        TensorMeta out(std::move(outShape));
        if (initVal != 0.0) out.updateAll(initVal);

        if (meta.numel == 0) return out;

        if (jump == 1) {
            for (int batch = 0; batch < numBatches; ++batch) {
                const auto* input = meta.rawData.data() + batch * incrementBatchIdx;
                double value = out.rawData[batch];
                for (int i = 0; i < incrementBatchIdx; ++i) value = op(value, input[i]);
                out.rawData[batch] = value;
            }
            return out;
        }

        for (int batch = 0; batch < numBatches; ++batch) {
            const auto* input = meta.rawData.data() + batch * incrementBatchIdx;
            auto* output = out.rawData.data() + batch * jump;
            for (int offset = 0; offset < incrementBatchIdx; offset += jump) {
                for (int col = 0; col < jump; ++col) output[col] = op(output[col], input[offset + col]);
            }
        }

        return out;
    }

    static TensorMeta sum(const TensorMeta& meta, std::vector<int> dims = {}, bool keepDims = false) {
        auto op = [](double a, double b) { return a + b; };
        return reduce(meta, std::move(dims), op, keepDims);
    }

    static TensorMeta max(const TensorMeta& meta, std::vector<int> dims = {}, bool keepDims = false) {
        auto op = [](double a, double b) { return std::max(a, b); };
        return reduce(meta, std::move(dims), op, keepDims, -DOUBLE_MAX);
    }

    static TensorMeta min(const TensorMeta& meta, std::vector<int> dims = {}, bool keepDims = false) {
        auto op = [](double a, double b) { return std::min(a, b); };
        return reduce(meta, std::move(dims), op, keepDims, DOUBLE_MAX);
    }

    static TensorMeta mean(const TensorMeta& meta, std::vector<int> dims = {}, bool keepDims = false) {
        TensorMeta out = TensorMeta::sum(meta, dims, keepDims);
        int divisor = meta.numel;
        if (!dims.empty()) {
            divisor = 1;
            for (const int axis : dims) {
                divisor *= meta.tensorSize[normalizeAxis(axis, meta.ndim())];
            }
        }
        return out / static_cast<double>(divisor);
    }

    TensorMeta sum(std::vector<int> dims = {}, bool keepDims = false) {
        return sum(*this, std::move(dims), keepDims);
    }
    TensorMeta sum(std::initializer_list<int> dims, bool keepDims = false) { return sum(*this, dims, keepDims); }
    TensorMeta min(std::vector<int> dims = {}, bool keepDims = false) {
        return min(*this, std::move(dims), keepDims);
    }
    TensorMeta min(std::initializer_list<int> dims, bool keepDims = false) { return min(*this, dims, keepDims); }
    TensorMeta max(std::vector<int> dims = {}, bool keepDims = false) {
        return max(*this, std::move(dims), keepDims);
    }
    TensorMeta max(std::initializer_list<int> dims, bool keepDims = false) { return max(*this, dims, keepDims); }
    TensorMeta mean(std::vector<int> dims = {}, bool keepDims = false) {
        return mean(*this, std::move(dims), keepDims);
    }
    TensorMeta mean(std::initializer_list<int> dims, bool keepDims = false) { return mean(*this, dims, keepDims); }

    // Shape transformations
    /// Slice axes in order. Omitted trailing ranges select their entire axes.
    TensorMeta slice(const std::vector<Slice>& ranges) const {
        return gatherSlice(planSlice(ranges));
    }

    /// Slice one axis, keeping it in the output shape.
    TensorMeta slice(int axis, std::optional<int> start,
                     std::optional<int> stop, int step = 1) const {
        return slice(axisSlice(axis, {start, stop, step}));
    }

    /**
     * @brief Rearranges the dimensions of the tensor according to a given permutation.
     * @param perm The permutation order.
     * @return The permuted tensor metadata.
     * @throws std::logic_error If the axes do not form a permutation of the tensor dimensions.
     */
    TensorMeta permute(std::vector<int> perm) const {
        const int n = ndim();
        if (perm.size() != tensorSize.size()) {
            throw std::invalid_argument("Permutation rank must match the tensor rank");
        }

        std::vector<int> newShape(n);
        std::vector<int> destinationStride(n, -1);
        int previousNonSingleton = -1;
        bool preservesStorageOrder = true;
        for (int dim = 0; dim < n; ++dim) {
            const int sourceAxis = normalizeAxis(perm[dim], n);
            if (destinationStride[sourceAxis] != -1) {
                throw std::invalid_argument("Permutation axes must be distinct");
            }
            perm[dim] = sourceAxis;
            destinationStride[sourceAxis] = 0;
            newShape[dim] = tensorSize[sourceAxis];
            if (newShape[dim] != 1) {
                preservesStorageOrder = preservesStorageOrder && sourceAxis > previousNonSingleton;
                previousNonSingleton = sourceAxis;
            }
        }
        if (n == 0) return *this;
        if (preservesStorageOrder) return TensorMeta(rawData, std::move(newShape));

        const auto newStride = fetchStride(newShape);
        for (int dim = 0; dim < n; ++dim) {
            destinationStride[perm[dim]] = newStride[dim];
        }

        std::vector<int> indices(n, 0);
        std::vector<double> rawDataCopy(numel);
        int destination = 0;
        for (double value : rawData) {
            rawDataCopy[destination] = value;
            for (int dim = n - 1; dim >= 0; --dim) {
                if (++indices[dim] < tensorSize[dim]) {
                    destination += destinationStride[dim];
                    break;
                }
                destination -= (tensorSize[dim] - 1) * destinationStride[dim];
                indices[dim] = 0;
            }
        }

        return TensorMeta(std::move(rawDataCopy), std::move(newShape));
    }

    /**
     * @brief Transposes two dimensions of the tensor.
     * @param dim1 First dimension to swap (default: -1, last dimension).
     * @param dim2 Second dimension to swap (default: -2, second last dimension).
     * @return The transposed tensor metadata.
     */
    TensorMeta transpose(int dim1 = -1, int dim2 = -2) const {
        auto perm = arange(0, ndim());
        std::swap(perm[normalizeAxis(dim1, ndim())], perm[normalizeAxis(dim2, ndim())]);
        return permute(std::move(perm));
    }

    /**
     * @brief Returns the transposed version of the tensor by reversing all dimensions.
     * @return The transposed tensor metadata.
     */
    TensorMeta T() const {
        std::vector<int> perm = arange(0, ndim());
        std::reverse(perm.begin(), perm.end());

        return permute(std::move(perm));
    }

};
}  // namespace rash
