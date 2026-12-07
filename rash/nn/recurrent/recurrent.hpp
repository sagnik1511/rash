#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include "../network.hpp"

namespace rash::nn::recurrent_detail {

enum class Cell { rnn, lstm, gru };

template <Cell Kind>
class Recurrent : public Network {
   public:
    Tensor inputWeight() const { return inputWeight_; }
    Tensor hiddenWeight() const { return hiddenWeight_; }
    Tensor inputBias() const { return inputBias_; }
    Tensor hiddenBias() const { return hiddenBias_; }

   protected:
    Recurrent(int inputSize, int hiddenSize)
        : inputSize_(positive(inputSize)), hiddenSize_(positive(hiddenSize)),
          gateWidth_(projectionWidth(hiddenSize_)),
          inputWeight_({inputSize_, gateWidth_}, true),
          hiddenWeight_({hiddenSize_, gateWidth_}, true),
          inputBias_({gateWidth_}, true), hiddenBias_({gateWidth_}, true) {
        const double limit = 1.0 / std::sqrt(static_cast<double>(hiddenSize_));
        auto& engine = detail::defaultRandomEngine();
        auto distribution = std::uniform_real_distribution<double>(-limit, limit);
        inputWeight_.impl->hostData().fillRandomData(engine, distribution);
        hiddenWeight_.impl->hostData().fillRandomData(engine, distribution);
        registerParameter("inputWeight", inputWeight_);
        registerParameter("hiddenWeight", hiddenWeight_);
        registerParameter("inputBias", inputBias_);
        registerParameter("hiddenBias", hiddenBias_);
    }

    Tensor runSequence(const Tensor& input, const Tensor* hidden, const Tensor* cell, bool returnCell) const {
        const auto& data = *input.impl;
        if (data.ndim() != 3 || data.size(2) != inputSize_ || data.size(1) == 0) {
            throw std::invalid_argument("Recurrent input must be [batch, positive steps, inputSize]");
        }
        const int batches = data.size(0);
        const int steps = data.size(1);
        if (returnCell && steps == std::numeric_limits<int>::max()) {
            throw std::length_error("Recurrent sequence and final state exceed the range of int indexing");
        }
        const Layout layout{batches, steps, steps + static_cast<int>(returnCell),
                            inputSize_, hiddenSize_, gateWidth_};
        validateState(hidden, layout);
        validateState(cell, layout);
#ifdef RASH_ENABLE_CUDA
        device_detail::requireDevice(input.device_idx(), {&inputWeight_, &hiddenWeight_, &inputBias_, &hiddenBias_,
                                                          hidden, cell});
        if (input.device_idx() >= 0) return deviceSequence(input, hidden, cell, layout);
#endif
        TensorMeta result({batches, layout.outputSteps, hiddenSize_});
        const bool track = detail::recordOperation(input.impl->requiresGrad ||
                           inputWeight_.impl->requiresGrad || hiddenWeight_.impl->requiresGrad ||
                           inputBias_.impl->requiresGrad || hiddenBias_.impl->requiresGrad ||
                           (hidden && hidden->impl->requiresGrad) || (cell && cell->impl->requiresGrad));
        Tape tape(layout, track);
        if (batches != 0) runSteps(data.hostData(), hidden, cell, layout, tape, result, track);

        Tensor output(std::move(result), track, tag());
        if (track) {
            output.impl->prev = {input.impl, inputWeight_.impl, hiddenWeight_.impl,
                                 inputBias_.impl, hiddenBias_.impl};
            if (hidden) output.impl->prev.push_back(hidden->impl);
            if (cell) output.impl->prev.push_back(cell->impl);
            output.impl->_backward = [layout, tape = std::move(tape)](
                                         const TensorImpl& node, const TensorMeta& incoming) {
                differentiate(node, incoming, layout, tape);
            };
        }
        return output;
    }

   private:
    static constexpr int gates = Kind == Cell::lstm ? 4 : (Kind == Cell::gru ? 3 : 1);
    static constexpr int savedGates = Kind == Cell::rnn ? 0 : 4;

    struct Layout {
        int batches;
        int steps;
        int outputSteps;
        int input;
        int hidden;
        int projected;

        std::size_t row(int batch, int step) const {
            return static_cast<std::size_t>(batch) * steps + step;
        }

        std::size_t outputOffset(int batch, int step) const {
            return (static_cast<std::size_t>(batch) * outputSteps + step) * hidden;
        }

        std::size_t stateOffset(int batch) const { return static_cast<std::size_t>(batch) * hidden; }
    };

    struct Tape {
        std::vector<double> gates;
        std::vector<double> cells;

        Tape(const Layout& layout, bool track)
            : gates(track ? (static_cast<std::size_t>(layout.batches) * layout.steps) * layout.hidden * savedGates : 0),
              cells(track && Kind == Cell::lstm ? (static_cast<std::size_t>(layout.batches) * layout.steps) * layout.hidden : 0) {}
    };

#ifdef RASH_ENABLE_CUDA
    Tensor deviceSequence(const Tensor& input, const Tensor* hidden, const Tensor* cell, const Layout& layout) const {
        namespace cuda = device_detail::cuda;
        constexpr auto kind = Kind == Cell::lstm ? cuda::Cell::lstm :
                              Kind == Cell::gru ? cuda::Cell::gru : cuda::Cell::rnn;
        const cuda::Sequence geometry{layout.batches, layout.steps, layout.outputSteps, layout.input,
                                      layout.hidden, layout.projected, kind};
        auto tape = std::make_shared<cuda::Buffer>();
        device_detail::Parents parents{input.impl, inputWeight_.impl, hiddenWeight_.impl, inputBias_.impl, hiddenBias_.impl};
        if (hidden) parents.push_back(hidden->impl);
        if (cell) parents.push_back(cell->impl);
        return device_detail::layer({layout.batches, layout.outputSteps, layout.hidden}, input.device_idx(),
                                    tag(), std::move(parents), [&](auto& output, bool track) {
            if (track && savedGates) {
                constexpr int saved = savedGates + (Kind == Cell::lstm ? 1 : 0);
                *tape = cuda::Buffer(output.device(), static_cast<std::size_t>(layout.batches) *
                                     layout.steps * layout.hidden * saved);
            }
            cuda::recurrent(input.impl->deviceData(), inputWeight_.impl->deviceData(), hiddenWeight_.impl->deviceData(),
                            inputBias_.impl->deviceData(), hiddenBias_.impl->deviceData(), device_detail::values(hidden),
                            device_detail::values(cell), output, tape.get(), geometry);
        }, [geometry, tape](const TensorImpl& node, const auto& incoming) {
            const auto& p = node.prev;
            device_detail::Gradients gradients(p);
            cuda::recurrentBackward(p[0]->deviceData(), p[1]->deviceData(), p[2]->deviceData(),
                p.size() > 5 ? &p[5]->deviceData() : nullptr, p.size() > 6 ? &p[6]->deviceData() : nullptr,
                node.deviceData(), incoming, tape.get(), gradients[0], gradients[1], gradients[2], gradients[3],
                gradients[4], gradients[5], gradients[6], geometry);
            gradients.accumulate();
        });
    }
#endif

    int inputSize_;
    int hiddenSize_;
    int gateWidth_;
    Tensor inputWeight_;
    Tensor hiddenWeight_;
    Tensor inputBias_;
    Tensor hiddenBias_;

    static int positive(int extent) {
        if (extent <= 0) throw std::invalid_argument("Recurrent feature sizes must be positive");
        return extent;
    }

    static int projectionWidth(int hiddenSize) {
        if (hiddenSize > std::numeric_limits<int>::max() / gates) {
            throw std::length_error("Recurrent projection is too wide");
        }
        return hiddenSize * gates;
    }

    static const char* tag() {
        if constexpr (Kind == Cell::lstm) return "lstm";
        if constexpr (Kind == Cell::gru) return "gru";
        return "rnn";
    }

    static void validateState(const Tensor* state, const Layout& layout) {
        if (!state) return;
        const auto& data = *state->impl;
        if (data.ndim() != 2 || data.size(0) != layout.batches || data.size(1) != layout.hidden) {
            throw std::invalid_argument("Recurrent state must be [batch, hiddenSize]");
        }
    }

    Tensor forwardImpl(const Tensor& input, bool) override {
        return runSequence(input, nullptr, nullptr, false);
    }

    Tensor forwardImpl(Inputs inputs, bool) override {
        if (inputs.size() < 2 || inputs.size() > (Kind == Cell::lstm ? 3u : 2u)) {
            throw std::invalid_argument("Recurrent forward expects a sequence, optional hidden state, and optional Lstm cell state");
        }
        const auto* first = inputs.begin();
        return runSequence(first[0], first + 1, inputs.size() == 3 ? first + 2 : nullptr, false);
    }

    static double sigmoid(double value) {
        const double scale = std::exp(-std::abs(value));
        return value >= 0.0 ? 1.0 / (1.0 + scale) : scale / (1.0 + scale);
    }

    static void advance(const Layout& layout, const double* x, const double* h, const double* previous,
                        double* cell, double* output, double* saved) {
        const auto width = static_cast<std::size_t>(layout.hidden);
        for (std::size_t i = 0; i < width; ++i) {
            if constexpr (Kind == Cell::rnn) {
                output[i] = std::tanh(x[i] + h[i]);
            } else if constexpr (Kind == Cell::lstm) {
                const double inputGate = sigmoid(x[i] + h[i]);
                const double forget = sigmoid(x[width + i] + h[width + i]);
                const double candidate = std::tanh(x[2 * width + i] + h[2 * width + i]);
                const double outputGate = sigmoid(x[3 * width + i] + h[3 * width + i]);
                cell[i] = forget * cell[i] + inputGate * candidate;
                output[i] = outputGate * std::tanh(cell[i]);
                if (saved) {
                    saved[i] = inputGate;
                    saved[width + i] = forget;
                    saved[2 * width + i] = candidate;
                    saved[3 * width + i] = outputGate;
                }
            } else {
                const double reset = sigmoid(x[i] + h[i]);
                const double update = sigmoid(x[width + i] + h[width + i]);
                const double projectedCandidate = h[2 * width + i];
                const double candidate = std::tanh(x[2 * width + i] + reset * projectedCandidate);
                output[i] = (1.0 - update) * candidate + update * (previous ? previous[i] : 0.0);
                if (saved) {
                    saved[i] = reset;
                    saved[width + i] = update;
                    saved[2 * width + i] = candidate;
                    saved[3 * width + i] = projectedCandidate;
                }
            }
        }
    }

    void runSteps(const TensorMeta& data, const Tensor* hidden, const Tensor* cell,
                  const Layout& layout, Tape& tape, TensorMeta& output, bool track) const {
        constexpr int inputTileRows = 16;
        constexpr int batchTileRows = 8;
        const auto tileHeight = std::min(inputTileRows, layout.steps);
        const int batchHeight = std::min(batchTileRows, layout.batches);
        const auto xTileSize = static_cast<std::size_t>(tileHeight) * layout.projected;
        std::vector<double> x(static_cast<std::size_t>(batchHeight) * xTileSize);
        std::vector<double> h(static_cast<std::size_t>(batchHeight) * layout.projected);
        std::vector<double> previousStates(static_cast<std::size_t>(batchHeight) * layout.hidden);
        std::vector<double> cells(Kind == Cell::lstm ? previousStates.size() : 0);
        const auto* inputWeights = inputWeight_.impl->hostData().rawData.data();
        const auto* inputBias = inputBias_.impl->hostData().rawData.data();
        const auto* hiddenWeights = hiddenWeight_.impl->hostData().rawData.data();
        const auto* hiddenBias = hiddenBias_.impl->hostData().rawData.data();

        for (int first = 0; first < layout.batches;) {
            const int count = std::min(batchHeight, layout.batches - first);
            if constexpr (Kind == Cell::lstm) {
                const auto stateCount = static_cast<std::size_t>(count) * layout.hidden;
                if (cell) std::copy_n(cell->impl->hostData().rawData.data() + layout.stateOffset(first), stateCount, cells.data());
                else std::fill_n(cells.data(), stateCount, 0.0);
            }
            for (int step = 0; step < layout.steps; ++step) {
                const int tileRow = step % inputTileRows;
                if (tileRow == 0) {
                    const int steps = std::min(inputTileRows, layout.steps - step);
                    for (int item = 0; item < count; ++item) {
                        auto* projection = x.data() + item * xTileSize;
                        for (int j = 0; j < steps; ++j) {
                            std::copy_n(inputBias, layout.projected, projection + static_cast<std::size_t>(j) * layout.projected);
                        }
                        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, steps, layout.projected,
                                    layout.input, 1.0, data.rawData.data() + layout.row(first + item, step) * layout.input,
                                    layout.input, inputWeights, layout.projected, 1.0, projection, layout.projected);
                    }
                }

                const bool hasPrevious = step > 0 || hidden;
                const auto previousAt = [&](int item) -> const double* {
                    if (step > 0) return output.rawData.data() + layout.outputOffset(first + item, step - 1);
                    return hidden ? hidden->impl->hostData().rawData.data() + layout.stateOffset(first + item) : nullptr;
                };
                if (count == 1) {
                    std::copy_n(hiddenBias, layout.projected, h.data());
                    if (const auto* previous = previousAt(0)) {
                        cblas_dgemv(CblasRowMajor, CblasTrans, layout.hidden, layout.projected, 1.0,
                                    hiddenWeights, layout.projected, previous, 1, 1.0, h.data(), 1);
                    }
                } else {
                    for (int item = 0; item < count; ++item) {
                        std::copy_n(hiddenBias, layout.projected, h.data() + static_cast<std::size_t>(item) * layout.projected);
                        if (const auto* previous = previousAt(item)) {
                            std::copy_n(previous, layout.hidden, previousStates.data() + static_cast<std::size_t>(item) * layout.hidden);
                        }
                    }
                    if (hasPrevious) {
                        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, count, layout.projected, layout.hidden,
                                    1.0, previousStates.data(), layout.hidden, hiddenWeights, layout.projected,
                                    1.0, h.data(), layout.projected);
                    }
                }

                for (int item = 0; item < count; ++item) {
                    const int batch = first + item;
                    const auto state = static_cast<std::size_t>(item) * layout.hidden;
                    const auto row = layout.row(batch, step);
                    auto* saved = track && savedGates ? tape.gates.data() + row * layout.hidden * savedGates : nullptr;
                    auto* cellState = Kind == Cell::lstm ? cells.data() + state : nullptr;
                    const auto* previous = count == 1 ? previousAt(item)
                        : (hasPrevious ? previousStates.data() + state : nullptr);
                    advance(layout, x.data() + item * xTileSize + static_cast<std::size_t>(tileRow) * layout.projected,
                            h.data() + static_cast<std::size_t>(item) * layout.projected,
                            previous, cellState,
                            output.rawData.data() + layout.outputOffset(batch, step), saved);
                    if constexpr (Kind == Cell::lstm) {
                        if (track) std::copy_n(cellState, layout.hidden, tape.cells.data() + row * layout.hidden);
                        if (step == layout.steps - 1 && layout.outputSteps != layout.steps) {
                            std::copy_n(cellState, layout.hidden,
                                        output.rawData.data() + layout.outputOffset(batch, layout.steps));
                        }
                    }
                }
            }
            first += count;
        }
    }

    static void cellGradients(const Layout& layout, const double* incoming, const double* value,
                              const double* previous, const double* cell, const double* previousCell,
                              const double* saved, double* dh, double* dc, double* dxProj, double* dhProj) {
        const auto width = static_cast<std::size_t>(layout.hidden);
        for (std::size_t i = 0; i < width; ++i) {
            const double grad = incoming[i] + dh[i];
            if constexpr (Kind == Cell::rnn) {
                dxProj[i] = grad * (1.0 - value[i] * value[i]);
                dh[i] = 0.0;
            } else if constexpr (Kind == Cell::lstm) {
                const double inputGate = saved[i];
                const double forget = saved[width + i];
                const double candidate = saved[2 * width + i];
                const double outputGate = saved[3 * width + i];
                const double cellOut = std::tanh(cell[i]);
                dc[i] += grad * outputGate * (1.0 - cellOut * cellOut);
                dxProj[i] = dc[i] * candidate * inputGate * (1.0 - inputGate);
                dxProj[width + i] = dc[i] * (previousCell ? previousCell[i] : 0.0) * forget * (1.0 - forget);
                dxProj[2 * width + i] = dc[i] * inputGate * (1.0 - candidate * candidate);
                dxProj[3 * width + i] = grad * cellOut * outputGate * (1.0 - outputGate);
                dc[i] *= forget;
                dh[i] = 0.0;
            } else {
                const double reset = saved[i];
                const double update = saved[width + i];
                const double candidate = saved[2 * width + i];
                const double projectedCandidate = saved[3 * width + i];
                const double candidateGrad = grad * (1.0 - update) * (1.0 - candidate * candidate);
                dxProj[i] = candidateGrad * projectedCandidate * reset * (1.0 - reset);
                dxProj[width + i] = grad * ((previous ? previous[i] : 0.0) - candidate) * update * (1.0 - update);
                dxProj[2 * width + i] = candidateGrad;
                dhProj[i] = dxProj[i];
                dhProj[width + i] = dxProj[width + i];
                dhProj[2 * width + i] = candidateGrad * reset;
                dh[i] = grad * update;
            }
        }
    }

    static void projectBackward(int features, int projected, const double* weights, const double* input,
                                const double* incoming, double* dInput, double* dWeights, double* dBias,
                                double inputScale) {
        if (dInput) {
            cblas_dgemv(CblasRowMajor, CblasNoTrans, features, projected, 1.0, weights,
                        projected, incoming, 1, inputScale, dInput, 1);
        }
        if (input && dWeights) {
            cblas_dger(CblasRowMajor, features, projected, 1.0, input, 1, incoming, 1, dWeights, projected);
        }
        if (dBias) {
            for (int i = 0; i < projected; ++i) dBias[i] += incoming[i];
        }
    }

    static void differentiate(const TensorImpl& node, const TensorMeta& incoming, const Layout& layout,
                              const Tape& tape) {
        const auto& parents = node.prev;
        const auto* initialHidden = parents.size() > 5 ? parents[5]->hostData().rawData.data() : nullptr;
        const auto* initialCell = parents.size() > 6 ? parents[6]->hostData().rawData.data() : nullptr;
        std::vector<TensorMeta> gradients(parents.size());
        for (std::size_t i = 0; i < parents.size(); ++i) {
            if (parents[i]->requiresGrad) gradients[i] = TensorMeta(parents[i]->hostData().shape());
        }
        if (layout.batches != 0) {
            std::vector<double> dh(layout.hidden), dc(Kind == Cell::lstm ? layout.hidden : 0);
            const bool directWeights = layout.batches == 1 || Kind == Cell::lstm;
            const int tileRows = directWeights ? 1 : std::min(16, layout.steps);
            const auto tileSize = static_cast<std::size_t>(tileRows) * layout.projected;
            std::vector<double> inputProjection(tileSize);
            std::vector<double> hiddenProjection(Kind == Cell::gru ? tileSize : 0);
            auto* hiddenTile = Kind == Cell::gru ? hiddenProjection.data() : inputProjection.data();
            const auto gradientData = [&](std::size_t i) {
                return parents[i]->requiresGrad ? gradients[i].rawData.data() : nullptr;
            };
            const auto& inputs = parents[0]->hostData().rawData;
            const auto& values = node.hostData().rawData;
            for (int batch = 0; batch < layout.batches; ++batch) {
                const auto stateOffset = layout.stateOffset(batch);
                std::fill(dh.begin(), dh.end(), 0.0);
                if constexpr (Kind == Cell::lstm) {
                    if (layout.outputSteps != layout.steps) {
                        std::copy_n(incoming.rawData.data() + layout.outputOffset(batch, layout.steps),
                                    layout.hidden, dc.data());
                    } else {
                        std::fill(dc.begin(), dc.end(), 0.0);
                    }
                }
                for (int step = layout.steps - 1; step >= 0; --step) {
                    const auto row = layout.row(batch, step);
                    const auto offset = layout.outputOffset(batch, step);
                    const auto* previous = step > 0 ? values.data() + offset - layout.hidden
                                                   : (initialHidden ? initialHidden + stateOffset : nullptr);
                    const auto* cell = Kind == Cell::lstm ? tape.cells.data() + row * layout.hidden : nullptr;
                    const auto* previousCell = step > 0 && cell ? cell - layout.hidden
                                                              : (initialCell ? initialCell + stateOffset : nullptr);
                    const auto* saved = savedGates ? tape.gates.data() + row * layout.hidden * savedGates : nullptr;
                    const auto projectionOffset = static_cast<std::size_t>(step % tileRows) * layout.projected;
                    auto* dxProj = inputProjection.data() + projectionOffset;
                    auto* dhProj = hiddenTile + projectionOffset;
                    cellGradients(layout, incoming.rawData.data() + offset, values.data() + offset, previous,
                                  cell, previousCell, saved, dh.data(), dc.data(), dxProj, dhProj);
                    auto* dx = parents[0]->requiresGrad ? gradients[0].rawData.data() + row * layout.input : nullptr;
                    projectBackward(layout.input, layout.projected, parents[1]->hostData().rawData.data(),
                                    directWeights ? inputs.data() + row * layout.input : nullptr, dxProj, dx,
                                    directWeights ? gradientData(1) : nullptr, gradientData(3), 0.0);
                    projectBackward(layout.hidden, layout.projected, parents[2]->hostData().rawData.data(),
                                    previous, dhProj, step > 0 || (parents.size() > 5 && parents[5]->requiresGrad)
                                                                ? dh.data() : nullptr,
                                    directWeights || step == 0 ? gradientData(2) : nullptr, gradientData(4), 1.0);

                    if (!directWeights && projectionOffset == 0) {
                        const int count = std::min(tileRows, layout.steps - step);
                        if (auto* dw = gradientData(1)) {
                            cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, layout.input, layout.projected, count,
                                        1.0, inputs.data() + row * layout.input, layout.input,
                                        inputProjection.data(), layout.projected, 1.0, dw, layout.projected);
                        }
                        // The first hidden state can come from a separate caller-supplied tensor.
                        const int skip = step == 0 ? 1 : 0;
                        if (auto* dw = gradientData(2); dw && count > skip) {
                            cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, layout.hidden, layout.projected, count - skip,
                                        1.0, values.data() + layout.outputOffset(batch, step + skip - 1), layout.hidden,
                                        hiddenTile + skip * layout.projected, layout.projected, 1.0, dw, layout.projected);
                        }
                    }
                }
                if (parents.size() > 5 && parents[5]->requiresGrad) {
                    std::copy_n(dh.data(), layout.hidden, gradients[5].rawData.data() + stateOffset);
                }
                if constexpr (Kind == Cell::lstm) {
                    if (parents.size() > 6 && parents[6]->requiresGrad) {
                        std::copy_n(dc.data(), layout.hidden, gradients[6].rawData.data() + stateOffset);
                    }
                }
            }
        }
        for (std::size_t i = 0; i < parents.size(); ++i) {
            if (parents[i]->requiresGrad) parents[i]->accumulateGrad(std::move(gradients[i]));
        }
    }
};

}  // namespace rash::nn::recurrent_detail
