#pragma once

#include "cuda.hpp"

namespace rash::detail::cuda {

enum class Activation { sigmoid, tanh, leakyRelu };
void activation(const Buffer& input, Buffer& output, Activation kind, double slope);
void activationBackward(const Buffer& input, const Buffer& output, const Buffer& incoming,
                        Buffer& gradient, Activation kind, double slope);
void softmax(const Buffer& input, Buffer& output, int width, std::size_t stride, bool causal = false);
void softmaxBackward(const Buffer& values, const Buffer& incoming, Buffer& gradient,
                     int width, std::size_t stride, bool causal = false);
void batchedMatmul(const Buffer& a, const Buffer& b, Buffer& output, int planes, int rows, int shared,
                   int columns, bool transposeA = false, bool transposeB = false, double scale = 1.0);
void reorderHeads(const Buffer& input, Buffer& output, int length, int heads, int width, bool split);
void sliceRows(const Buffer& input, Buffer& output, int rows, int first, int length, int inner,
               bool backward = false);

struct Spatial {
    int height, width, outHeight, outWidth;
    int kernelY, kernelX, strideY, strideX, padY, padX;
};
enum class SpatialTransform { maxPool, avgPool, adaptiveAvgPool, nearest, bilinear };
void spatialForward(const Buffer& input, Buffer& output, Buffer* winners, Spatial shape, SpatialTransform kind);
void spatialBackward(const Buffer& incoming, Buffer& gradient, const Buffer* winners,
                     Spatial shape, SpatialTransform kind);
void convolution(const Buffer& input, const Buffer& weights, const Buffer& bias, Buffer& output,
                 Spatial shape, int inChannels, int outChannels);
void convolutionBackward(const Buffer& input, const Buffer& weights, const Buffer& incoming,
                         Buffer* dx, Buffer* dw, Buffer* db, Spatial shape, int inChannels, int outChannels);

struct Normalization {
    std::size_t groups, width, span, parameters;
    bool batch;
};
void normalize(const Buffer& input, const Buffer* weight, const Buffer* bias, Buffer& output,
               Buffer& statistics, Buffer* runningMean, Buffer* runningVariance,
               Normalization layout, double epsilon, double momentum, bool training);
void normalizeBackward(const Buffer& input, const Buffer* weight, const Buffer& incoming,
                       const Buffer& statistics, Buffer* dx, Buffer* dw, Buffer* db, Normalization layout, bool training);

void crossEntropy(const Buffer& logits, const Buffer& labels, Buffer& loss, Buffer* derivative,
                  int classes, bool validated);

void dropout(const Buffer& input, Buffer& output, unsigned long long seed, double probability, double scale);
void embedding(const Buffer& indices, const Buffer& weight, Buffer& output, int vocabulary, int width);
void embeddingBackward(const Buffer& indices, const Buffer& incoming, Buffer& gradient, int width, int padding);

enum class Cell { rnn, lstm, gru };
struct Sequence {
    int batch, steps, outputSteps, input, hidden, projected;
    Cell kind;
};
void recurrent(const Buffer& input, const Buffer& inputWeight, const Buffer& hiddenWeight,
               const Buffer& inputBias, const Buffer& hiddenBias, const Buffer* initialHidden,
               const Buffer* initialCell, Buffer& output, Buffer* tape, Sequence layout);
void recurrentBackward(const Buffer& input, const Buffer& inputWeight, const Buffer& hiddenWeight,
                       const Buffer* initialHidden, const Buffer* initialCell, const Buffer& output,
                       const Buffer& incoming, const Buffer* tape, Buffer* dx, Buffer* dInputWeight,
                       Buffer* dHiddenWeight, Buffer* dInputBias, Buffer* dHiddenBias,
                       Buffer* dInitialHidden, Buffer* dInitialCell, Sequence layout);

}  // namespace rash::detail::cuda
