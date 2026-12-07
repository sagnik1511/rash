#pragma once

#include <cmath>
#include <stdexcept>
#include <vector>

#include "../network.hpp"

namespace rash::nn::normalization_detail { struct BatchNormFold; }

namespace rash::nn {

/// Per-channel normalization over batch and spatial axes of [N, C, ...].
class BatchNorm final : public Network {
   public:
    explicit BatchNorm(int channels, double epsilon = 1e-5, double momentum = 0.1)
        : channels_(checkedChannels(channels)), epsilon_(checkedEpsilon(epsilon)),
          momentum_(checkedMomentum(momentum)), weight_({channels_}, true), bias_({channels_}, true),
          runningMean_({channels_}), runningVariance_({channels_}) {
        weight_.impl->hostData().updateAll(1.0);
        runningVariance_.impl->hostData().updateAll(1.0);
        registerParameter("weight", weight_);
        registerParameter("bias", bias_);
        registerBuffer("running_mean", runningMean_);
        registerBuffer("running_variance", runningVariance_);
    }

    Tensor weight() const { return weight_; }
    Tensor bias() const { return bias_; }
    TensorMeta runningMean() const { return runningMean_.fetchData(); }
    TensorMeta runningVariance() const { return runningVariance_.fetchData(); }

   private:
    friend struct normalization_detail::BatchNormFold;

    struct Layout {
        int batches;
        int channels;
        std::size_t spatial;

        template <class Visit>
        void forChannel(int channel, Visit visit) const {
            for (int batch = 0; batch < batches; ++batch) {
                const auto start = (static_cast<std::size_t>(batch) * channels + channel) * spatial;
                for (std::size_t i = 0; i < spatial; ++i) visit(start + i);
            }
        }
    };

    int channels_;
    double epsilon_;
    double momentum_;
    Tensor weight_;
    Tensor bias_;
    Tensor runningMean_;
    Tensor runningVariance_;

    static int checkedChannels(int channels) {
        if (channels <= 0) throw std::invalid_argument("BatchNorm channels must be positive");
        return channels;
    }

    static double checkedEpsilon(double epsilon) {
        if (!(epsilon > 0.0) || !std::isfinite(epsilon)) {
            throw std::invalid_argument("BatchNorm epsilon must be positive and finite");
        }
        return epsilon;
    }

    static double checkedMomentum(double momentum) {
        if (!(momentum >= 0.0 && momentum <= 1.0)) {
            throw std::invalid_argument("BatchNorm momentum must be in [0, 1]");
        }
        return momentum;
    }

    Tensor forwardImpl(const Tensor& batch, bool train) override {
        const auto& input = batch.impl;
        const auto& dimensions = *input;
        if (dimensions.ndim() < 2 || dimensions.size(1) != channels_ || dimensions.elements() == 0) {
            throw std::invalid_argument("BatchNorm expects nonempty [batch, channels, ...] data");
        }
        const auto count = dimensions.elements() / static_cast<std::size_t>(channels_);
        const Layout layout{dimensions.size(0), channels_, count / static_cast<std::size_t>(dimensions.size(0))};
#ifdef RASH_ENABLE_CUDA
        device_detail::requireDevice(batch.device_idx(), {&weight_, &bias_, &runningMean_, &runningVariance_});
        if (batch.device_idx() >= 0) {
            const auto channels = static_cast<std::size_t>(channels_);
            const device_detail::cuda::Normalization geometry{channels, count, layout.spatial, channels, true};
            auto statistics = std::make_shared<device_detail::cuda::Buffer>();
            return device_detail::layer(batch.shape(), batch.device_idx(), "batchnorm", {input, weight_.impl, bias_.impl},
                                        [&](auto& output, bool track) {
                if (track) *statistics = device_detail::cuda::Buffer(output.device(), 2 * channels);
                device_detail::cuda::normalize(input->deviceData(), &weight_.impl->deviceData(), &bias_.impl->deviceData(),
                    output, *statistics, &runningMean_.impl->deviceData(), &runningVariance_.impl->deviceData(),
                    geometry, epsilon_, momentum_, train);
            }, [geometry, train, statistics](const TensorImpl& node, const auto& incoming) {
                device_detail::Gradients gradients(node.prev);
                device_detail::cuda::normalizeBackward(node.prev[0]->deviceData(), &node.prev[1]->deviceData(),
                    incoming, *statistics, gradients[0], gradients[1], gradients[2], geometry, train);
                gradients.accumulate();
            });
        }
#endif
        const auto& data = input->hostData();
        const bool track = detail::recordOperation(input->requiresGrad || weight_.impl->requiresGrad ||
                                                   bias_.impl->requiresGrad);
        TensorMeta values(data.shape());
        std::vector<double> means(track ? channels_ : 0);
        std::vector<double> inverseStd(track ? channels_ : 0);
        auto& runningMeans = runningMean_.impl->hostData().rawData;
        auto& runningVariances = runningVariance_.impl->hostData().rawData;
        for (int channel = 0; channel < channels_; ++channel) {
            double mean = runningMeans[channel];
            double variance = runningVariances[channel];
            if (train) {
                double sum = 0.0;
                layout.forChannel(channel, [&](std::size_t i) { sum += data.rawData[i]; });
                mean = sum / count;
                double squared = 0.0;
                layout.forChannel(channel, [&](std::size_t i) {
                    const double centered = data.rawData[i] - mean;
                    squared += centered * centered;
                });
                variance = squared / count;
                if (momentum_ > 0.0) {
                    const double runningVariance = count > 1 ? squared / (count - 1) : variance;
                    runningMeans[channel] = (1.0 - momentum_) * runningMeans[channel] + momentum_ * mean;
                    runningVariances[channel] =
                        (1.0 - momentum_) * runningVariances[channel] + momentum_ * runningVariance;
                }
            }
            const double invStd = 1.0 / std::sqrt(variance + epsilon_);
            if (track) {
                means[channel] = mean;
                inverseStd[channel] = invStd;
            }
            const double scale = weight_.impl->hostData().rawData[channel];
            const double offset = bias_.impl->hostData().rawData[channel];
            layout.forChannel(channel, [&](std::size_t i) {
                values.rawData[i] = (data.rawData[i] - mean) * invStd * scale + offset;
            });
        }

        Tensor result(std::move(values), track, "batchnorm");
        if (track) {
            result.impl->prev = {input, weight_.impl, bias_.impl};
            result.impl->_backward = [layout, count, means = std::move(means), inverseStd = std::move(inverseStd)](
                                         const TensorImpl& node, const TensorMeta& incoming) {
                const auto& x = node.prev[0];
                const auto& w = node.prev[1];
                const auto& b = node.prev[2];
                TensorMeta dx, dw, db;
                if (x->requiresGrad) dx = TensorMeta(x->hostData().shape());
                if (w->requiresGrad) dw = TensorMeta(w->hostData().shape());
                if (b->requiresGrad) db = TensorMeta(b->hostData().shape());
                for (int channel = 0; channel < layout.channels; ++channel) {
                    const double mean = means[channel];
                    const double invStd = inverseStd[channel];
                    double sum = 0.0;
                    double weighted = 0.0;
                    layout.forChannel(channel, [&](std::size_t i) {
                        sum += incoming.rawData[i];
                        weighted += incoming.rawData[i] * ((x->hostData().rawData[i] - mean) * invStd);
                    });
                    if (b->requiresGrad) db.rawData[channel] = sum;
                    if (w->requiresGrad) dw.rawData[channel] = weighted;
                    if (x->requiresGrad) {
                        const double average = sum / count;
                        const double averageWeighted = weighted / count;
                        const double factor = w->hostData().rawData[channel] * invStd;
                        layout.forChannel(channel, [&](std::size_t i) {
                            const double normalized = (x->hostData().rawData[i] - mean) * invStd;
                            dx.rawData[i] = factor * (incoming.rawData[i] - average - normalized * averageWeighted);
                        });
                    }
                }
                if (x->requiresGrad) x->accumulateGrad(std::move(dx));
                if (w->requiresGrad) w->accumulateGrad(std::move(dw));
                if (b->requiresGrad) b->accumulateGrad(std::move(db));
            };
        }
        return result;
    }
};

}  // namespace rash::nn
