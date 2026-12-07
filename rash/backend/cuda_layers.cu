#include "cuda_layers.hpp"
#include "cuda_internal.cuh"

#include <cmath>

namespace rash::detail::cuda {
namespace {

template <class Operation>
__global__ void forGroups(std::size_t count, Operation operation) {
    for (std::size_t group = blockIdx.x; group < count; group += gridDim.x) {
        operation(group);
        __syncthreads();
    }
}

template <class Operation>
void launchGroups(int deviceIndex, std::size_t count, Operation operation) {
    if (!count) return;
    const Device device(deviceIndex);
    forGroups<<<std::min<std::size_t>(count, 1024), threads, 0, cudaStreamLegacy>>>(count, operation);
    check(cudaGetLastError());
}

template <bool Maximum = false>
__device__ double reduce(double value) {
    __shared__ double scratch[threads];
    scratch[threadIdx.x] = value;
    __syncthreads();
    for (int stride = threads / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            if constexpr (Maximum) scratch[threadIdx.x] = fmax(scratch[threadIdx.x], scratch[threadIdx.x + stride]);
            else scratch[threadIdx.x] += scratch[threadIdx.x + stride];
        }
        __syncthreads();
    }
    const double result = scratch[0];
    __syncthreads();
    return result;
}

__device__ double activate(double value, Activation kind, double slope) {
    if (kind == Activation::tanh) return tanh(value);
    if (kind == Activation::leakyRelu) return value > 0.0 ? value : value * slope;
    const double expValue = exp(-fabs(value));
    return (value >= 0.0 ? 1.0 : expValue) / (1.0 + expValue);
}

struct Pixel {
    std::size_t plane;
    int y, x;
};

__device__ Pixel pixel(std::size_t index, int height, int width) {
    return {index / (static_cast<std::size_t>(height) * width),
            static_cast<int>(index / width % height), static_cast<int>(index % width)};
}

__device__ std::size_t offset(std::size_t plane, int y, int x, int height, int width) {
    return (plane * height + y) * width + x;
}

struct Window { int begin, end; };

__device__ Window window(int index, int input, int output, int kernel, int stride, int pad, bool adaptive) {
    if (adaptive) {
        const auto start = static_cast<long long>(index) * input;
        return {static_cast<int>(start / output), static_cast<int>((start + input + output - 1) / output)};
    }
    const auto start = static_cast<long long>(index) * stride - pad;
    return {static_cast<int>(start < 0 ? 0 : start),
            static_cast<int>(start + kernel < input ? start + kernel : input)};
}

struct Coordinate { int first, second; double fraction; };

__device__ Coordinate coordinate(int i, int input, int output, bool nearest) {
    const double scale = static_cast<double>(input) / output;
    // Round the multiplication before subtracting so nearest-neighbor ties follow the host mapping.
    const double point = fmax(0.0, fmin(input - 1.0, __dmul_rn(i + 0.5, scale) - 0.5));
    if (nearest) {
        const int pos = static_cast<int>(floor(point + 0.5));
        return {pos, pos, 0.0};
    }
    const int pos = static_cast<int>(floor(point));
    return {pos, pos + 1 < input ? pos + 1 : pos, point - pos};
}

__device__ double mix(double a, double b, double fraction) {
    return fraction == 0.0 ? a : (1.0 - fraction) * a + fraction * b;
}

__device__ void scatterRow(double* row, Coordinate x, double amount) {
    if (x.fraction == 0.0) atomicAdd(row + x.first, amount);
    else {
        atomicAdd(row + x.first, (1.0 - x.fraction) * amount);
        atomicAdd(row + x.second, x.fraction * amount);
    }
}

__device__ std::size_t normIndex(Normalization layout, std::size_t group, std::size_t i) {
    if (!layout.batch) return group * layout.width + i;
    return ((i / layout.span) * layout.parameters + group) * layout.span + i % layout.span;
}

__device__ std::size_t normParameter(Normalization layout, std::size_t i) {
    return (i / layout.span) % layout.parameters;
}

__device__ unsigned long long randomBits(unsigned long long seed, std::size_t index) {
    auto x = seed + 0x9e3779b97f4a7c15ULL * (index + 1);
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

}  // namespace

void activation(const Buffer& input, Buffer& output, Activation kind, double slope) {
    const auto* x = input.data();
    auto* y = output.data();
    launch(output, [=] __device__ (std::size_t i) { y[i] = activate(x[i], kind, slope); });
}

void activationBackward(const Buffer& input, const Buffer& output, const Buffer& incoming,
                        Buffer& gradient, Activation kind, double slope) {
    const auto* x = input.data();
    const auto* y = output.data();
    const auto* upstream = incoming.data();
    auto* dx = gradient.data();
    launch(gradient, [=] __device__ (std::size_t i) {
        double derivative;
        if (kind == Activation::leakyRelu) derivative = x[i] > 0.0 ? 1.0 : slope;
        else if (kind == Activation::tanh) derivative = 1.0 - y[i] * y[i];
        else derivative = y[i] * (1.0 - y[i]);
        dx[i] = upstream[i] * derivative;
    });
}

void softmax(const Buffer& input, Buffer& output, int width, std::size_t stride, bool causal) {
    if (!output.size()) return;
    const auto* x = input.data();
    auto* y = output.data();
    launchGroups(output.device(), output.size() / width, [=] __device__ (std::size_t row) {
        const auto start = (row / stride) * width * stride + row % stride;
        const std::size_t limit = causal ? row % width + 1 : static_cast<std::size_t>(width);
        double maximum = -INFINITY;
        for (std::size_t i = threadIdx.x; i < limit; i += blockDim.x) maximum = fmax(maximum, x[start + i * stride]);
        maximum = reduce<true>(maximum);
        double sum = 0.0;
        for (std::size_t i = threadIdx.x; i < limit; i += blockDim.x) {
            const auto j = start + i * stride;
            y[j] = exp(x[j] - maximum);
            sum += y[j];
        }
        sum = reduce(sum);
        for (std::size_t i = threadIdx.x; i < static_cast<std::size_t>(width); i += blockDim.x) {
            const auto j = start + i * stride;
            y[j] = i < limit ? y[j] / sum : 0.0;
        }
    });
}

void softmaxBackward(const Buffer& values, const Buffer& incoming, Buffer& gradient,
                     int width, std::size_t stride, bool causal) {
    if (!gradient.size()) return;
    const auto* y = values.data();
    const auto* dy = incoming.data();
    auto* dx = gradient.data();
    launchGroups(gradient.device(), gradient.size() / width, [=] __device__ (std::size_t row) {
        const auto start = (row / stride) * width * stride + row % stride;
        const std::size_t limit = causal ? row % width + 1 : static_cast<std::size_t>(width);
        double dot = 0.0;
        for (std::size_t i = threadIdx.x; i < limit; i += blockDim.x) {
            const auto j = start + i * stride;
            dot += dy[j] * y[j];
        }
        dot = reduce(dot);
        for (std::size_t i = threadIdx.x; i < static_cast<std::size_t>(width); i += blockDim.x) {
            const auto j = start + i * stride;
            dx[j] = i < limit ? y[j] * (dy[j] - dot) : 0.0;
        }
    });
}

void reorderHeads(const Buffer& input, Buffer& output, int length, int heads, int width, bool split) {
    const auto* x = input.data();
    auto* y = output.data();
    launch(output, [=] __device__ (std::size_t i) {
        const auto row = i / width;
        const auto batch = row / heads / length;
        const auto head = split ? (row / length) % heads : row % heads;
        const auto token = split ? row % length : (row / heads) % length;
        const auto source = split ? (batch * length + token) * heads + head
                                  : (batch * heads + head) * length + token;
        y[i] = x[source * width + i % width];
    });
}

void sliceRows(const Buffer& input, Buffer& output, int rows, int first, int length, int inner, bool backward) {
    auto* y = output.data();
    const auto* x = input.data();
    const auto chunk = static_cast<std::size_t>(length) * inner;
    const auto stride = static_cast<std::size_t>(rows) * inner;
    const auto offset = static_cast<std::size_t>(first) * inner;
    if (backward) fill(output, 0.0);
    const auto count = backward ? input.size() : output.size();
    launch(output.device(), count, [=] __device__ (std::size_t i) {
        const auto j = i / chunk * stride + offset + i % chunk;
        if (backward) y[j] = x[i];
        else y[i] = x[j];
    });
}

void spatialForward(const Buffer& input, Buffer& output, Buffer* winners, Spatial s, SpatialTransform kind) {
    const auto* x = input.data();
    auto* y = output.data();
    auto* saved = winners ? reinterpret_cast<int*>(winners->data()) : nullptr;
    launch(output, [=] __device__ (std::size_t i) {
        const auto p = pixel(i, s.outHeight, s.outWidth);
        if (kind == SpatialTransform::nearest || kind == SpatialTransform::bilinear) {
            const bool nearest = kind == SpatialTransform::nearest;
            const auto row = coordinate(p.y, s.height, s.outHeight, nearest);
            const auto col = coordinate(p.x, s.width, s.outWidth, nearest);
            const auto top = offset(p.plane, row.first, 0, s.height, s.width);
            if (nearest) y[i] = x[top + col.first];
            else {
                const auto bottom = offset(p.plane, row.second, 0, s.height, s.width);
                const double upper = mix(x[top + col.first], x[top + col.second], col.fraction);
                y[i] = row.fraction == 0.0 ? upper
                    : mix(upper, mix(x[bottom + col.first], x[bottom + col.second], col.fraction), row.fraction);
            }
            return;
        }
        const bool adaptive = kind == SpatialTransform::adaptiveAvgPool;
        const auto rows = window(p.y, s.height, s.outHeight, s.kernelY, s.strideY, s.padY, adaptive);
        const auto cols = window(p.x, s.width, s.outWidth, s.kernelX, s.strideX, s.padX, adaptive);
        auto best = offset(p.plane, rows.begin, cols.begin, s.height, s.width);
        double sum = 0.0;
        for (int row = rows.begin; row < rows.end; ++row) {
            const auto base = offset(p.plane, row, 0, s.height, s.width);
            for (int col = cols.begin; col < cols.end; ++col) {
                const auto position = base + col;
                if (kind == SpatialTransform::maxPool) {
                    if (x[position] > x[best]) best = position;
                } else sum += x[position];
            }
        }
        if (kind == SpatialTransform::maxPool) {
            y[i] = x[best];
            if (saved) saved[i] = static_cast<int>(best);
        } else y[i] = sum / (static_cast<double>(rows.end - rows.begin) * (cols.end - cols.begin));
    });
}

void spatialBackward(const Buffer& incoming, Buffer& gradient, const Buffer* winners, Spatial s,
                     SpatialTransform kind) {
    fill(gradient, 0.0);
    const auto* dy = incoming.data();
    auto* dx = gradient.data();
    const auto* saved = winners ? reinterpret_cast<const int*>(winners->data()) : nullptr;
    launch(incoming, [=] __device__ (std::size_t i) {
        if (kind == SpatialTransform::maxPool) {
            atomicAdd(dx + saved[i], dy[i]);
            return;
        }
        const auto p = pixel(i, s.outHeight, s.outWidth);
        if (kind == SpatialTransform::nearest || kind == SpatialTransform::bilinear) {
            const bool nearest = kind == SpatialTransform::nearest;
            const auto row = coordinate(p.y, s.height, s.outHeight, nearest);
            const auto col = coordinate(p.x, s.width, s.outWidth, nearest);
            auto* top = dx + offset(p.plane, row.first, 0, s.height, s.width);
            if (row.fraction == 0.0) scatterRow(top, col, dy[i]);
            else {
                auto* bottom = dx + offset(p.plane, row.second, 0, s.height, s.width);
                scatterRow(top, col, (1.0 - row.fraction) * dy[i]);
                scatterRow(bottom, col, row.fraction * dy[i]);
            }
            return;
        }
        const bool adaptive = kind == SpatialTransform::adaptiveAvgPool;
        const auto rows = window(p.y, s.height, s.outHeight, s.kernelY, s.strideY, s.padY, adaptive);
        const auto cols = window(p.x, s.width, s.outWidth, s.kernelX, s.strideX, s.padX, adaptive);
        const double share = dy[i] / (static_cast<double>(rows.end - rows.begin) * (cols.end - cols.begin));
        for (int row = rows.begin; row < rows.end; ++row) {
            auto* destination = dx + offset(p.plane, row, 0, s.height, s.width);
            for (int col = cols.begin; col < cols.end; ++col) atomicAdd(destination + col, share);
        }
    });
}

void convolution(const Buffer& input, const Buffer& weights, const Buffer& bias, Buffer& output,
                 Spatial s, int inChannels, int outChannels) {
    const auto* x = input.data();
    const auto* w = weights.data();
    const auto* b = bias.data();
    auto* y = output.data();
    launch(output, [=] __device__ (std::size_t i) {
        const auto p = pixel(i, s.outHeight, s.outWidth);
        const int oc = p.plane % outChannels;
        const auto batch = p.plane / outChannels;
        const auto top = static_cast<long long>(p.y) * s.strideY - s.padY;
        const auto left = static_cast<long long>(p.x) * s.strideX - s.padX;
        double sum = b[oc];
        for (int c = 0; c < inChannels; ++c) {
            for (int ky = 0; ky < s.kernelY; ++ky) {
                const auto row = top + ky;
                if (row < 0 || row >= s.height) continue;
                for (int kx = 0; kx < s.kernelX; ++kx) {
                    const auto col = left + kx;
                    if (col < 0 || col >= s.width) continue;
                    sum += x[offset(batch * inChannels + c, row, col, s.height, s.width)] *
                           w[offset(static_cast<std::size_t>(oc) * inChannels + c, ky, kx, s.kernelY, s.kernelX)];
                }
            }
        }
        y[i] = sum;
    });
}

void convolutionBackward(const Buffer& input, const Buffer& weights, const Buffer& incoming,
                         Buffer* dx, Buffer* dw, Buffer* db, Spatial s, int inChannels, int outChannels) {
    const auto* x = input.data();
    const auto* w = weights.data();
    const auto* dy = incoming.data();
    if (dx) {
        auto* gradient = dx->data();
        launch(*dx, [=] __device__ (std::size_t i) {
            const auto p = pixel(i, s.height, s.width);
            const auto c = p.plane % inChannels;
            const auto batch = p.plane / inChannels;
            double sum = 0.0;
            for (int oc = 0; oc < outChannels; ++oc) {
                for (int ky = 0; ky < s.kernelY; ++ky) {
                    const auto row = static_cast<long long>(p.y) + s.padY - ky;
                    if (row < 0 || row % s.strideY || row / s.strideY >= s.outHeight) continue;
                    for (int kx = 0; kx < s.kernelX; ++kx) {
                        const auto col = static_cast<long long>(p.x) + s.padX - kx;
                        if (col < 0 || col % s.strideX || col / s.strideX >= s.outWidth) continue;
                        sum += dy[offset(batch * outChannels + oc, row / s.strideY, col / s.strideX, s.outHeight, s.outWidth)] *
                               w[offset(static_cast<std::size_t>(oc) * inChannels + c, ky, kx, s.kernelY, s.kernelX)];
                    }
                }
            }
            gradient[i] = sum;
        });
    }
    const auto planeSize = static_cast<std::size_t>(s.outHeight) * s.outWidth;
    const auto positions = incoming.size() / outChannels;
    if (dw) {
        auto* gradient = dw->data();
        launchGroups(dw->device(), dw->size(), [=] __device__ (std::size_t i) {
            const auto filter = pixel(i, s.kernelY, s.kernelX);
            const auto c = filter.plane % inChannels;
            const auto oc = filter.plane / inChannels;
            double sum = 0.0;
            for (std::size_t j = threadIdx.x; j < positions; j += blockDim.x) {
                const auto p = pixel(j, s.outHeight, s.outWidth);
                const auto row = static_cast<long long>(p.y) * s.strideY + filter.y - s.padY;
                const auto col = static_cast<long long>(p.x) * s.strideX + filter.x - s.padX;
                if (row >= 0 && row < s.height && col >= 0 && col < s.width) {
                    sum += x[offset(p.plane * inChannels + c, row, col, s.height, s.width)] *
                           dy[offset(p.plane * outChannels + oc, p.y, p.x, s.outHeight, s.outWidth)];
                }
            }
            sum = reduce(sum);
            if (threadIdx.x == 0) gradient[i] = sum;
        });
    }
    if (db) {
        auto* gradient = db->data();
        launchGroups(db->device(), db->size(), [=] __device__ (std::size_t channel) {
            double sum = 0.0;
            for (std::size_t j = threadIdx.x; j < positions; j += blockDim.x) {
                sum += dy[(j / planeSize * outChannels + channel) * planeSize + j % planeSize];
            }
            sum = reduce(sum);
            if (threadIdx.x == 0) gradient[channel] = sum;
        });
    }
}

void normalize(const Buffer& input, const Buffer* weight, const Buffer* bias, Buffer& output,
               Buffer& statistics, Buffer* runningMean, Buffer* runningVariance,
               Normalization layout, double epsilon, double momentum, bool training) {
    const auto* x = input.data();
    const auto* w = weight ? weight->data() : nullptr;
    const auto* b = bias ? bias->data() : nullptr;
    auto* y = output.data();
    auto* stats = statistics.data();
    auto* runningM = runningMean ? runningMean->data() : nullptr;
    auto* runningV = runningVariance ? runningVariance->data() : nullptr;
    launchGroups(output.device(), layout.groups, [=] __device__ (std::size_t group) {
        double mean, variance;
        if (layout.batch && !training) {
            mean = runningM[group];
            variance = runningV[group];
        } else {
            double total = 0.0;
            for (std::size_t i = threadIdx.x; i < layout.width; i += blockDim.x) {
                total += x[normIndex(layout, group, i)];
            }
            mean = reduce(total) / layout.width;
            double squares = 0.0;
            for (std::size_t i = threadIdx.x; i < layout.width; i += blockDim.x) {
                const double centered = x[normIndex(layout, group, i)] - mean;
                squares += centered * centered;
            }
            squares = reduce(squares);
            variance = squares / layout.width;
            if (layout.batch && momentum > 0.0 && threadIdx.x == 0) {
                const double unbiased = layout.width > 1 ? squares / (layout.width - 1) : variance;
                runningM[group] = (1.0 - momentum) * runningM[group] + momentum * mean;
                runningV[group] = (1.0 - momentum) * runningV[group] + momentum * unbiased;
            }
        }
        const double invStd = 1.0 / sqrt(variance + epsilon);
        if (stats && threadIdx.x == 0) {
            stats[2 * group] = mean;
            stats[2 * group + 1] = invStd;
        }
        for (std::size_t i = threadIdx.x; i < layout.width; i += blockDim.x) {
            const auto j = normIndex(layout, group, i);
            const auto p = normParameter(layout, j);
            const double value = (x[j] - mean) * invStd;
            y[j] = w ? value * w[p] + b[p] : value;
        }
    });
}

void normalizeBackward(const Buffer& input, const Buffer* weight, const Buffer& incoming,
                       const Buffer& statistics, Buffer* dx, Buffer* dw, Buffer* db,
                       Normalization layout, bool training) {
    const auto* x = input.data();
    const auto* w = weight ? weight->data() : nullptr;
    const auto* dy = incoming.data();
    const auto* stats = statistics.data();
    auto* dWeight = dw ? dw->data() : nullptr;
    auto* dBias = db ? db->data() : nullptr;
    if (dx || (layout.batch && (dw || db))) {
        auto* dInput = dx ? dx->data() : nullptr;
        launchGroups(incoming.device(), layout.groups, [=] __device__ (std::size_t group) {
            const double mean = stats[2 * group], invStd = stats[2 * group + 1];
            double sum = 0.0, dot = 0.0;
            if (training || dWeight || dBias) {
                for (std::size_t i = threadIdx.x; i < layout.width; i += blockDim.x) {
                    const auto j = normIndex(layout, group, i);
                    const double scaled = layout.batch || !w ? dy[j] : dy[j] * w[normParameter(layout, j)];
                    sum += scaled;
                    dot += scaled * ((x[j] - mean) * invStd);
                }
                sum = reduce(sum);
                dot = reduce(dot);
            }
            if (layout.batch && threadIdx.x == 0) {
                if (dWeight) dWeight[group] = dot;
                if (dBias) dBias[group] = sum;
            }
            if (!dInput) return;
            for (std::size_t i = threadIdx.x; i < layout.width; i += blockDim.x) {
                const auto j = normIndex(layout, group, i);
                const auto p = normParameter(layout, j);
                const double scaled = layout.batch || !w ? dy[j] : dy[j] * w[p];
                const double normalized = (x[j] - mean) * invStd;
                const double value = training ? scaled - (sum + normalized * dot) / layout.width : scaled;
                dInput[j] = value * invStd * (layout.batch ? w[p] : 1.0);
            }
        });
    }
    if (layout.batch || (!dw && !db)) return;
    const auto span = layout.parameters * layout.span;
    const auto perParameter = incoming.size() / layout.parameters;
    launchGroups(incoming.device(), layout.parameters, [=] __device__ (std::size_t p) {
        double sum = 0.0, dot = 0.0;
        for (std::size_t i = threadIdx.x; i < perParameter; i += blockDim.x) {
            const auto j = i / layout.span * span + p * layout.span + i % layout.span;
            const auto group = j / layout.width;
            if (dBias) sum += dy[j];
            if (dWeight) dot += dy[j] * ((x[j] - stats[2 * group]) * stats[2 * group + 1]);
        }
        if (dBias) sum = reduce(sum);
        if (dWeight) dot = reduce(dot);
        if (threadIdx.x == 0) {
            if (dBias) dBias[p] = sum;
            if (dWeight) dWeight[p] = dot;
        }
    });
}

void crossEntropy(const Buffer& logits, const Buffer& labels, Buffer& loss, Buffer* derivative,
                  int classes, bool validated) {
    const auto* scores = logits.data();
    const auto* targets = labels.data();
    auto* result = loss.data();
    auto* grad = derivative ? derivative->data() : nullptr;
    Buffer invalid = validated ? Buffer{} : Buffer(loss.device(), 1);
    fill(invalid, 0.0);
    fill(loss, 0.0);
    auto* error = invalid.data();
    const auto rows = labels.size();
    const auto columns = static_cast<std::size_t>(classes);
    const double inverseRows = 1.0 / rows;
    launchGroups(loss.device(), rows, [=] __device__ (std::size_t row) {
        const double label = targets[row];
        if (error && (!(label >= 0.0 && label < classes) || trunc(label) != label)) {
            if (threadIdx.x == 0) atomicAdd(error, 1.0);
            return;
        }
        const auto target = static_cast<std::size_t>(label);
        const auto base = row * columns;
        double maximum = -INFINITY;
        for (std::size_t i = threadIdx.x; i < columns; i += blockDim.x) maximum = fmax(maximum, scores[base + i]);
        maximum = reduce<true>(maximum);
        double sum = 0.0;
        for (std::size_t i = threadIdx.x; i < columns; i += blockDim.x) {
            const double exponential = exp(scores[base + i] - maximum);
            sum += exponential;
            if (grad) grad[base + i] = exponential;
        }
        sum = reduce(sum);
        if (threadIdx.x == 0) atomicAdd(result, ((maximum - scores[base + target]) + log(sum)) * inverseRows);
        if (grad) {
            for (std::size_t i = threadIdx.x; i < columns; i += blockDim.x) {
                grad[base + i] = (grad[base + i] / sum - (i == target)) * inverseRows;
            }
        }
    });
    if (!validated) {
        double flag;
        invalid.download(&flag);
        if (flag != 0.0) throw std::out_of_range("Cross-entropy requires integer class indices within the class axis");
    }
}

void dropout(const Buffer& input, Buffer& output, unsigned long long seed, double probability, double scale) {
    if (scale == 0.0) {
        fill(output, 0.0);
        return;
    }
    const auto* x = input.data();
    auto* y = output.data();
    launch(output, [=] __device__ (std::size_t i) {
        const double uniform = static_cast<double>(randomBits(seed, i) >> 11) * 0x1.0p-53;
        y[i] = uniform >= probability ? x[i] * scale : 0.0;
    });
}

void embedding(const Buffer& indices, const Buffer& weight, Buffer& output, int vocabulary, int width) {
    if (!output.size()) return;
    const auto* ids = indices.data();
    const auto* w = weight.data();
    auto* y = output.data();
    Buffer validation(output.device(), 1);
    fill(validation, 0.0);
    auto* invalid = validation.data();
    launch(output, [=] __device__ (std::size_t i) {
        const double index = ids[i / width];
        if (!(index >= 0.0 && index < vocabulary) || trunc(index) != index) {
            if (i % width == 0) atomicAdd(invalid, 1.0);
            return;
        }
        y[i] = w[static_cast<std::size_t>(index) * width + i % width];
    });
    double flag;
    validation.download(&flag);
    if (flag != 0.0) throw std::invalid_argument("Embedding requires integer token indices within its vocabulary");
}

void embeddingBackward(const Buffer& indices, const Buffer& incoming, Buffer& gradient, int width, int padding) {
    fill(gradient, 0.0);
    const auto* ids = indices.data();
    const auto* dy = incoming.data();
    auto* dw = gradient.data();
    launch(incoming, [=] __device__ (std::size_t i) {
        const int index = static_cast<int>(ids[i / width]);
        if (index != padding) atomicAdd(dw + static_cast<std::size_t>(index) * width + i % width, dy[i]);
    });
}

}  // namespace rash::detail::cuda
