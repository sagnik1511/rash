#include "cuda_layers.hpp"
#include "cuda_internal.cuh"

#include <cmath>

namespace rash::detail::cuda {
namespace {

__device__ double sigmoid(double value) {
    const double scale = exp(-fabs(value));
    return (value >= 0.0 ? 1.0 : scale) / (1.0 + scale);
}

constexpr int savedPerUnit(Cell kind) {
    return kind == Cell::lstm ? 5 : kind == Cell::gru ? 4 : 0;
}

}  // namespace

void recurrent(const Buffer& input, const Buffer& inputWeight, const Buffer& hiddenWeight,
               const Buffer& inputBias, const Buffer& hiddenBias, const Buffer* initialHidden,
               const Buffer* initialCell, Buffer& output, Buffer* tape, Sequence s) {
    if (!s.batch) return;
    const int device = output.device();
    const int rows = s.batch * s.steps;
    const auto stateCount = static_cast<std::size_t>(s.batch) * s.hidden;
    Buffer x(device, static_cast<std::size_t>(rows) * s.projected);
    Buffer h(device, static_cast<std::size_t>(s.batch) * s.projected);
    Buffer state(device, stateCount);
    Buffer cell(device, s.kind == Cell::lstm ? stateCount : 0);
    matmul(input, inputWeight, x, rows, s.input, s.projected);
    addBias(inputBias, x, s.projected);
    if (s.kind == Cell::lstm) {
        if (initialCell) copy(*initialCell, cell);
        else fill(cell, 0.0);
    }

    const auto* inputProj = x.data();
    const auto* hiddenProj = h.data();
    const auto* bias = hiddenBias.data();
    auto* previous = state.data();
    auto* cells = cell.data();
    auto* y = output.data();
    auto* saved = tape ? tape->data() : nullptr;
    const int savedWidth = savedPerUnit(s.kind);
    for (int step = 0; step < s.steps; ++step) {
        const auto* prior = step > 0 ? previous : initialHidden ? initialHidden->data() : nullptr;
        if (prior) {
            gemm(device, prior, hiddenWeight.data(), h.data(), s.batch, s.hidden, s.projected);
        }
        const bool finalCell = step == s.steps - 1 && s.outputSteps != s.steps;
        launch(state, [=] __device__ (std::size_t i) {
            const auto batch = i / s.hidden;
            const auto unit = i % s.hidden;
            const auto inputRow = batch * s.steps + step;
            const auto outputRow = batch * s.outputSteps + step;
            const auto x0 = inputRow * s.projected + unit;
            const auto h0 = batch * s.projected + unit;
            const auto resultIndex = outputRow * s.hidden + unit;
            auto* cache = saved ? saved + inputRow * s.hidden * savedWidth + unit : nullptr;
            const auto at = [&](int gate) {
                const auto offset = static_cast<std::size_t>(gate) * s.hidden;
                return bias[offset + unit] + (prior ? hiddenProj[h0 + offset] : 0.0);
            };
            double value;
            if (s.kind == Cell::lstm) {
                const double inputGate = sigmoid(inputProj[x0] + at(0));
                const double forget = sigmoid(inputProj[x0 + s.hidden] + at(1));
                const double candidate = tanh(inputProj[x0 + 2 * s.hidden] + at(2));
                const double outputGate = sigmoid(inputProj[x0 + 3 * s.hidden] + at(3));
                const double next = forget * cells[i] + inputGate * candidate;
                cells[i] = next;
                value = outputGate * tanh(next);
                if (cache) {
                    cache[0] = inputGate;
                    cache[s.hidden] = forget;
                    cache[2 * s.hidden] = candidate;
                    cache[3 * s.hidden] = outputGate;
                    cache[4 * static_cast<std::size_t>(s.hidden)] = next;
                }
                if (finalCell) y[resultIndex + s.hidden] = next;
            } else if (s.kind == Cell::gru) {
                const double reset = sigmoid(inputProj[x0] + at(0));
                const double update = sigmoid(inputProj[x0 + s.hidden] + at(1));
                const double projectedCandidate = at(2);
                const double candidate = tanh(inputProj[x0 + 2 * s.hidden] + reset * projectedCandidate);
                value = (1.0 - update) * candidate + update * (prior ? prior[i] : 0.0);
                if (cache) {
                    cache[0] = reset;
                    cache[s.hidden] = update;
                    cache[2 * s.hidden] = candidate;
                    cache[3 * s.hidden] = projectedCandidate;
                }
            } else value = tanh(inputProj[x0] + at(0));
            previous[i] = value;
            y[resultIndex] = value;
        });
    }
}

void recurrentBackward(const Buffer& input, const Buffer& inputWeight, const Buffer& hiddenWeight,
                       const Buffer* initialHidden, const Buffer* initialCell, const Buffer& output,
                       const Buffer& incoming, const Buffer* tape, Buffer* dx, Buffer* dInputWeight,
                       Buffer* dHiddenWeight, Buffer* dInputBias, Buffer* dHiddenBias,
                       Buffer* dInitialHidden, Buffer* dInitialCell, Sequence s) {
    if (dHiddenWeight) fill(*dHiddenWeight, 0.0);
    if (dHiddenBias) fill(*dHiddenBias, 0.0);
    if (!s.batch) {
        if (dInputWeight) fill(*dInputWeight, 0.0);
        if (dInputBias) fill(*dInputBias, 0.0);
        return;
    }
    const int device = output.device();
    const int rows = s.batch * s.steps;
    const auto stateCount = static_cast<std::size_t>(s.batch) * s.hidden;
    const auto projCount = static_cast<std::size_t>(s.batch) * s.projected;
    const bool needInputProjection = dx || dInputWeight || dInputBias;
    Buffer inputProjection(device, needInputProjection ? static_cast<std::size_t>(rows) * s.projected : 0);
    Buffer hiddenProjection(device, projCount);
    Buffer hiddenScratch(device, dInitialHidden ? 0 : stateCount);
    Buffer cellScratch(device, s.kind == Cell::lstm && !dInitialCell ? stateCount : 0);
    auto& dh = dInitialHidden ? *dInitialHidden : hiddenScratch;
    auto& dc = dInitialCell ? *dInitialCell : cellScratch;
    Buffer previous(device, dHiddenWeight ? stateCount : 0);
    fill(dh, 0.0);
    if (dc.size()) {
        if (s.outputSteps != s.steps) sliceRows(incoming, dc, s.outputSteps, s.steps, 1, s.hidden);
        else fill(dc, 0.0);
    }

    const auto* y = output.data();
    const auto* dy = incoming.data();
    const auto* initialH = initialHidden ? initialHidden->data() : nullptr;
    const auto* initialC = initialCell ? initialCell->data() : nullptr;
    const auto* saved = tape ? tape->data() : nullptr;
    const auto savedWidth = static_cast<std::size_t>(savedPerUnit(s.kind)) * s.hidden;
    auto* hiddenGrad = dh.data();
    auto* cellGrad = dc.data();
    auto* xProj = inputProjection.data();
    auto* hProj = hiddenProjection.data();
    auto* prior = previous.data();
    for (int step = s.steps - 1; step >= 0; --step) {
        launch(dh, [=] __device__ (std::size_t i) {
            const auto batch = i / s.hidden;
            const auto unit = i % s.hidden;
            const auto row = batch * s.steps + step;
            const auto out = (batch * s.outputSteps + step) * s.hidden + unit;
            const double gradient = dy[out] + hiddenGrad[i];
            const double prev = step > 0 ? y[out - s.hidden] : initialH ? initialH[i] : 0.0;
            if (prior && step > 0) prior[i] = prev;
            const auto* cache = saved ? saved + row * savedWidth + unit : nullptr;
            const auto write = [&](int gate, double inputValue, double hiddenValue) {
                const auto offset = static_cast<std::size_t>(gate) * s.hidden + unit;
                if (xProj) xProj[row * s.projected + offset] = inputValue;
                hProj[batch * s.projected + offset] = hiddenValue;
            };
            hiddenGrad[i] = 0.0;
            if (s.kind == Cell::lstm) {
                const double inputGate = cache[0], forget = cache[s.hidden];
                const double candidate = cache[2 * s.hidden], outputGate = cache[3 * s.hidden];
                const auto cellIndex = 4 * static_cast<std::size_t>(s.hidden);
                const double prevCell = step > 0 ? (cache - savedWidth)[cellIndex] : initialC ? initialC[i] : 0.0;
                const double cellOut = tanh(cache[cellIndex]);
                const double next = cellGrad[i] + gradient * outputGate * (1.0 - cellOut * cellOut);
                const double inputGateGrad = next * candidate * inputGate * (1.0 - inputGate);
                const double forgetGrad = next * prevCell * forget * (1.0 - forget);
                const double candidateGrad = next * inputGate * (1.0 - candidate * candidate);
                const double outputGateGrad = gradient * cellOut * outputGate * (1.0 - outputGate);
                write(0, inputGateGrad, inputGateGrad);
                write(1, forgetGrad, forgetGrad);
                write(2, candidateGrad, candidateGrad);
                write(3, outputGateGrad, outputGateGrad);
                cellGrad[i] = next * forget;
            } else if (s.kind == Cell::gru) {
                const double reset = cache[0], update = cache[s.hidden], candidate = cache[2 * s.hidden];
                const double projected = cache[3 * s.hidden];
                const double candidateGrad = gradient * (1.0 - update) * (1.0 - candidate * candidate);
                const double resetGrad = candidateGrad * projected * reset * (1.0 - reset);
                const double updateGrad = gradient * (prev - candidate) * update * (1.0 - update);
                write(0, resetGrad, resetGrad);
                write(1, updateGrad, updateGrad);
                write(2, candidateGrad, candidateGrad * reset);
                hiddenGrad[i] = gradient * update;
            } else {
                const double value = gradient * (1.0 - y[out] * y[out]);
                write(0, value, value);
            }
        });
        if (step > 0 || dInitialHidden) {
            gemm(device, hProj, hiddenWeight.data(), dh.data(), s.batch, s.projected, s.hidden,
                 false, true, 1.0, 1.0);
        }
        if (dHiddenWeight && (step > 0 || initialH)) {
            gemm(device, step > 0 ? prior : initialH, hProj, dHiddenWeight->data(),
                 s.hidden, s.batch, s.projected, true, false, 1.0, 1.0);
        }
        if (dHiddenBias) {
            auto* bias = dHiddenBias->data();
            launch(*dHiddenBias, [=] __device__ (std::size_t col) {
                double sum = 0.0;
                for (int row = 0; row < s.batch; ++row) sum += hProj[static_cast<std::size_t>(row) * s.projected + col];
                bias[col] += sum;
            });
        }
    }
    if (dx) matmul(inputProjection, inputWeight, *dx, rows, s.projected, s.input, false, true);
    if (dInputWeight) matmul(input, inputProjection, *dInputWeight, s.input, rows, s.projected, true, false);
    if (dInputBias) sumRows(inputProjection, *dInputBias, rows, s.projected);
}

}  // namespace rash::detail::cuda
