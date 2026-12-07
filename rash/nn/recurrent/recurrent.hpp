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
        inputWeight_.impl->data_.fillRandomData(engine, distribution);
        hiddenWeight_.impl->data_.fillRandomData(engine, distribution);
        registerParameter("inputWeight", inputWeight_);
        registerParameter("hiddenWeight", hiddenWeight_);
        registerParameter("inputBias", inputBias_);
        registerParameter("hiddenBias", hiddenBias_);
    }

    Tensor runSequence(const Tensor& input, const Tensor* hidden, const Tensor* cell, bool returnCell) const {
        const auto& data = input.impl->data_;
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
        TensorMeta result({batches, layout.outputSteps, hiddenSize_});
        const bool track = detail::recordOperation(input.impl->requiresGrad ||
                           inputWeight_.impl->requiresGrad || hiddenWeight_.impl->requiresGrad ||
                           inputBias_.impl->requiresGrad || hiddenBias_.impl->requiresGrad ||
                           (hidden && hidden->impl->requiresGrad) || (cell && cell->impl->requiresGrad));
        Tape tape(layout, track);
        if (batches != 0) runSteps(data, hidden, cell, layout, tape, result, track);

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
        const auto& data = state->impl->data_;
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

    static void project(int width, int projected, const double* weights, const double* values,
                        const double* bias, double* output) {
        std::copy_n(bias, projected, output);
        if (values) {
            cblas_dgemv(CblasRowMajor, CblasTrans, width, projected, 1., weights,
                        projected, values, 1, 1., output, 1);
        }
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
        const auto tileHeight = std::min(inputTileRows, layout.steps);
        std::vector<double> x(static_cast<std::size_t>(tileHeight) * layout.projected), h(layout.projected);
        const auto* inputWeights = inputWeight_.impl->data_.rawData.data();
        const auto* inputBias = inputBias_.impl->data_.rawData.data();
        std::vector<double> cellState(Kind == Cell::lstm ? layout.hidden : 0);
        for (int batch = 0; batch < layout.batches; ++batch) {
            const auto stateOffset = layout.stateOffset(batch);
            const double* previous = hidden ? hidden->impl->data_.rawData.data() + stateOffset : nullptr;
            if constexpr (Kind == Cell::lstm) {
                if (cell) std::copy_n(cell->impl->data_.rawData.data() + stateOffset, layout.hidden, cellState.data());
                else std::fill(cellState.begin(), cellState.end(), 0.0);
            }
            for (int step = 0; step < layout.steps; ++step) {
                const auto row = layout.row(batch, step);
                const int tileRow = step % inputTileRows;
                if (tileRow == 0) {
                    const int count = std::min(inputTileRows, layout.steps - step);
                    for (int i = 0; i < count; ++i) {
                        std::copy_n(inputBias, layout.projected, x.data() + static_cast<std::size_t>(i) * layout.projected);
                    }
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, count, layout.projected,
                                layout.input, 1.0, data.rawData.data() + row * layout.input, layout.input,
                                inputWeights, layout.projected, 1.0, x.data(), layout.projected);
                }
                project(layout.hidden, layout.projected, hiddenWeight_.impl->data_.rawData.data(),
                        previous, hiddenBias_.impl->data_.rawData.data(), h.data());
                auto* value = output.rawData.data() + layout.outputOffset(batch, step);
                auto* saved = track && savedGates ? tape.gates.data() + row * layout.hidden * savedGates : nullptr;
                const auto* projectedInput = x.data() + static_cast<std::size_t>(tileRow) * layout.projected;
                advance(layout, projectedInput, h.data(), previous, cellState.data(), value, saved);
                if constexpr (Kind == Cell::lstm) {
                    if (track) std::copy_n(cellState.data(), layout.hidden, tape.cells.data() + row * layout.hidden);
                }
                previous = value;
            }
            if constexpr (Kind == Cell::lstm) {
                if (layout.outputSteps != layout.steps) {
                    std::copy_n(cellState.data(), layout.hidden,
                                output.rawData.data() + layout.outputOffset(batch, layout.steps));
                }
            }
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
        const auto* initialHidden = parents.size() > 5 ? parents[5]->data_.rawData.data() : nullptr;
        const auto* initialCell = parents.size() > 6 ? parents[6]->data_.rawData.data() : nullptr;
        std::vector<TensorMeta> gradients(parents.size());
        for (std::size_t i = 0; i < parents.size(); ++i) {
            if (parents[i]->requiresGrad) gradients[i] = TensorMeta(parents[i]->data_.shape());
        }
        if (layout.batches != 0) {
            std::vector<double> dh(layout.hidden), dc(Kind == Cell::lstm ? layout.hidden : 0);
            std::vector<double> dxProj(layout.projected);
            std::vector<double> gruHiddenProjection(Kind == Cell::gru ? layout.projected : 0);
            auto* dhProj = Kind == Cell::gru ? gruHiddenProjection.data() : dxProj.data();
            const auto gradientData = [&](std::size_t i) {
                return parents[i]->requiresGrad ? gradients[i].rawData.data() : nullptr;
            };
            const auto& inputs = parents[0]->data_.rawData;
            const auto& values = node.data_.rawData;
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
                    cellGradients(layout, incoming.rawData.data() + offset, values.data() + offset, previous,
                                  cell, previousCell, saved, dh.data(), dc.data(), dxProj.data(), dhProj);
                    auto* dx = parents[0]->requiresGrad ? gradients[0].rawData.data() + row * layout.input : nullptr;
                    projectBackward(layout.input, layout.projected, parents[1]->data_.rawData.data(),
                                    inputs.data() + row * layout.input, dxProj.data(), dx,
                                    gradientData(1), gradientData(3), 0.0);
                    projectBackward(layout.hidden, layout.projected, parents[2]->data_.rawData.data(),
                                    previous, dhProj, step > 0 || (parents.size() > 5 && parents[5]->requiresGrad)
                                                                ? dh.data() : nullptr,
                                    gradientData(2), gradientData(4), 1.0);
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
