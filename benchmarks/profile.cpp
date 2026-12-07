#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <new>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#ifdef __APPLE__
#include <mach/mach.h>
#endif

#include "rash/rash.hpp"

#ifdef RASH_BENCH_ALLOCATIONS
static bool countAllocations = false;
static std::size_t allocationCount = 0;

void* operator new(std::size_t size) {
    if (countAllocations) ++allocationCount;
    if (void* address = std::malloc(size == 0 ? 1 : size)) return address;
    throw std::bad_alloc();
}
void operator delete(void* address) noexcept { std::free(address); }
void operator delete(void* address, std::size_t) noexcept { std::free(address); }
#endif

using Clock = std::chrono::steady_clock;
using rash::Tensor;
using rash::TensorMeta;

static void observe(const TensorMeta& value) {
#if defined(__clang__) || defined(__GNUC__)
    asm volatile("" : : "g"(value.rawData.data()) : "memory");
#else
    (void)value;
#endif
}

static TensorMeta filled(std::vector<int> shape, double scale = 1.0) {
    TensorMeta values(std::move(shape));
    for (std::size_t i = 0; i < values.rawData.size(); ++i) {
        values.rawData[i] = scale * (static_cast<double>(i % 251) / 250.0 - 0.5);
    }
    return values;
}

#if !defined(RASH_BENCH_GROUPED_SGD) && !defined(RASH_BENCH_NETWORK)
static void update(Tensor& parameter, double rate) {
#ifdef RASH_BENCH_BASELINE
    parameter.updateData(parameter.fetchData() - parameter.fetchGrad() * rate);
#else
    parameter.applyGradient(rate);
#endif
}
#endif

struct Result {
    double checksum = 0;
    std::array<double, 3> phaseMs{};
    std::array<double, 3> rssMiB{};
};

static constexpr std::array<int, 3> rssCheckpoints{1000, 10000, 20000};
static double residentMemoryMiB();

#ifdef RASH_BENCH_NETWORK
class ProfileNetwork final : public rash::Network {
   public:
    ProfileNetwork()
        : hidden_(addModule<rash::Linear>("hidden", 1, 15)),
          output_(addModule<rash::Linear>("output", 15, 1)) {
        hidden_.weight().updateData(filled({1, 15}, 0.5) + 0.4);
        hidden_.bias().updateData(filled({15}, 0.5) + 0.4);
        output_.weight().updateData(filled({15, 1}, 0.5) + 0.4);
        output_.bias().updateData(TensorMeta(0.1));
    }

   private:
    rash::Linear& hidden_;
    rash::Linear& output_;
    rash::ReLU activation_;

    Tensor forwardImpl(Inputs inputs, bool train) override {
        return output_(activation_(hidden_(*inputs.begin(), train)), train);
    }
};

static Result networkForward(int iterations, bool train) {
    ProfileNetwork model;
    Tensor input(filled({100, 1}) + 0.5, false, "input");
    Result result;
    for (int step = 1; step <= iterations; ++step) {
        auto output = model.forward({input}, train);
        observe(output.impl->hostData());
        if (step == iterations) result.checksum = static_cast<double>(output.fetchData().sum());
        for (std::size_t checkpoint = 0; checkpoint < rssCheckpoints.size(); ++checkpoint) {
            if (step == rssCheckpoints[checkpoint]) result.rssMiB[checkpoint] = residentMemoryMiB();
        }
    }
    return result;
}

static Result predictionTrain(int iterations) { return networkForward(iterations, true); }

static Result predictionEval(int iterations) { return networkForward(iterations, false); }
#endif

static Result training(int iterations, bool phases) {
    constexpr double rate = 1e-4;
    const auto shape = std::vector<int>{100, 1};
    TensorMeta samples(shape);
    TensorMeta targets(shape);
    for (int i = 0; i < 100; ++i) {
        samples.rawData[i] = i * 0.06;
        targets.rawData[i] = std::sin(samples.rawData[i]);
    }
    Tensor x(std::move(samples), false, "x");
    Tensor y(std::move(targets), false, "y");
#ifdef RASH_BENCH_NETWORK
    ProfileNetwork model;
    rash::SGD optimizer(model.parameters(), rate);
#else
#ifdef RASH_BENCH_BASELINE
    Tensor w1(filled({15, 1}, 0.5) + 0.4, true, "w1");
    Tensor w2(filled({1, 15}, 0.5) + 0.4, true, "w2");
#else
    Tensor w1(filled({1, 15}, 0.5) + 0.4, true, "w1");
    Tensor w2(filled({15, 1}, 0.5) + 0.4, true, "w2");
#endif
    Tensor b1(filled({15}, 0.5) + 0.4, true, "b1");
    Tensor b2(0.1, true, "b2");
    rash::ReLU relu;
#ifdef RASH_BENCH_GROUPED_SGD
    rash::SGD optimizer({w1, b1, w2, b2}, rate);
#endif
#endif
    Result result;

    for (int step = 0; step < iterations; ++step) {
#if defined(RASH_BENCH_GROUPED_SGD) || defined(RASH_BENCH_NETWORK)
        optimizer.zeroGrad();
#else
        w1.zeroGrad();
        w2.zeroGrad();
        b1.zeroGrad();
        b2.zeroGrad();
#endif

        const auto start = phases ? Clock::now() : Clock::time_point{};
#ifdef RASH_BENCH_NETWORK
        auto pred = model.forward({x}, true);
#elif defined(RASH_BENCH_BASELINE)
        auto hidden = relu(Tensor::matmul(x, w1.T()) + b1);
        auto pred = Tensor::matmul(hidden, w2.T()) + b2;
#else
        auto hidden = relu(Tensor::matmul(x, w1) + b1);
        auto pred = Tensor::matmul(hidden, w2) + b2;
#endif
        auto loss = (pred - y).pow(2);
        const auto forwardEnd = phases ? Clock::now() : Clock::time_point{};
        loss.backward();
        const auto backwardEnd = phases ? Clock::now() : Clock::time_point{};
#if defined(RASH_BENCH_GROUPED_SGD) || defined(RASH_BENCH_NETWORK)
        optimizer.step();
#else
        update(w1, rate);
        update(w2, rate);
        update(b1, rate);
        update(b2, rate);
#endif
        if (phases) {
            const auto end = Clock::now();
            using Milliseconds = std::chrono::duration<double, std::milli>;
            result.phaseMs[0] += Milliseconds(forwardEnd - start).count();
            result.phaseMs[1] += Milliseconds(backwardEnd - forwardEnd).count();
            result.phaseMs[2] += Milliseconds(end - backwardEnd).count();
        }
        for (std::size_t checkpoint = 0; checkpoint < rssCheckpoints.size(); ++checkpoint) {
            if (step + 1 == rssCheckpoints[checkpoint]) result.rssMiB[checkpoint] = residentMemoryMiB();
        }
        if (step + 1 == iterations) result.checksum = static_cast<double>(loss.fetchData().sum());
    }
    return result;
}

#ifdef RASH_BENCH_DATALOADER
using DatasetRow = std::array<double, 16>;
static constexpr int datasetBatchSize = 32;

static DatasetRow fetchDatasetRow(std::size_t index) {
    DatasetRow row{};
    for (std::size_t i = 0; i < row.size(); ++i) {
        row[i] = static_cast<double>((index + i) % 251);
    }
    return row;
}

static void observeDatasetBatch(Result& result, const DatasetRow* batch, std::size_t count, int step) {
    for (std::size_t row = 0; row < count; ++row) {
        for (double value : batch[row]) result.checksum += value;
    }
    for (std::size_t checkpoint = 0; checkpoint < rssCheckpoints.size(); ++checkpoint) {
        if (step == rssCheckpoints[checkpoint]) result.rssMiB[checkpoint] = residentMemoryMiB();
    }
}

static Result eagerDataset(int iterations) {
    const auto sampleCount = static_cast<std::size_t>(iterations) * datasetBatchSize;
    std::vector<DatasetRow> samples;
    samples.reserve(sampleCount);
    for (std::size_t i = 0; i < sampleCount; ++i) {
        samples.push_back(fetchDatasetRow(i));
    }

    Result result;
    for (int step = 1; step <= iterations; ++step) {
        observeDatasetBatch(result, samples.data() + (step - 1) * datasetBatchSize, datasetBatchSize, step);
    }
    return result;
}

class GeneratedDataLoader final : public rash::DataLoader<DatasetRow> {
   public:
    explicit GeneratedDataLoader(int sampleCount)
        : DataLoader(datasetBatchSize), sampleCount_(sampleCount) {}

   private:
    int sampleCount_;

    std::optional<DatasetRow> fetch_item(int index) override {
        if (index == sampleCount_) return std::nullopt;
        return fetchDatasetRow(static_cast<std::size_t>(index));
    }
};

static Result streamedDataset(int iterations) {
    GeneratedDataLoader loader(iterations * datasetBatchSize);
    Result result;
    int step = 0;
    while (auto batch = loader.next()) {
        observeDatasetBatch(result, batch->data(), batch->size(), ++step);
    }
    return result;
}
#endif

static Result broadcast(int iterations) {
    const auto input = filled({1024, 512});
    const auto bias = filled({512});
    Result result;
    for (int i = 0; i < iterations; ++i) {
        auto output = input + bias;
        observe(output);
        result.checksum += output.rawData[i];
    }
    return result;
}

static Result broadcastGradient(int iterations) {
    const auto incoming = filled({1024, 512});
    TensorMeta grad(std::vector<int>{512});
    Result result;
    for (int i = 0; i < iterations; ++i) {
        grad.updateAll(0.0);
        grad.addBroadcastGradient(incoming);
        observe(grad);
        result.checksum += grad.rawData[i];
    }
    return result;
}

static Result reduce(int iterations) {
    const auto input = filled({1024, 512});
    Result result;
    for (int i = 0; i < iterations; ++i) {
        auto output = TensorMeta::sum(input, {1});
        observe(output);
        result.checksum += output.rawData[i];
    }
    return result;
}

static Result matmul(int iterations) {
    const auto input = filled({384, 384});
    Result result;
    for (int i = 0; i < iterations; ++i) {
        auto output = TensorMeta::matmul(input, input);
        observe(output);
        result.checksum += output.rawData[i];
    }
    return result;
}

static Result batchedMatmul(int iterations, int width) {
    const auto left = filled({1, 4, width, width});
    const auto right = filled({2, 1, width, width});
    Result result;
    for (int i = 0; i < iterations; ++i) {
        const auto output = TensorMeta::matmul(left, right);
        observe(output);
        result.checksum += output.rawData[static_cast<std::size_t>(i) % output.rawData.size()];
    }
    return result;
}

static Result smallBatchedMatmul(int iterations) { return batchedMatmul(iterations, 2); }

static Result largeBatchedMatmul(int iterations) { return batchedMatmul(iterations, 32); }

static Result permuteLayout(int iterations, const std::vector<int>& order) {
    const auto input = filled({8, 1, 128, 128});
    Result result;
    for (int i = 0; i < iterations; ++i) {
        const auto output = input.permute(order);
        observe(output);
        result.checksum += output.rawData[i];
    }
    return result;
}

static Result permuteSingleton(int iterations) { return permuteLayout(iterations, {0, 2, 3, 1}); }

static Result permuteSpatial(int iterations) { return permuteLayout(iterations, {0, 1, 3, 2}); }

static Result reshapeBackward(int iterations) {
    Tensor input(filled({8, 32, 16, 16}), true, "input");
    input.reshape({8, 8192}).backward();
    Result result;
    for (int i = 0; i < iterations; ++i) {
        input.zeroGrad();
        auto output = input.reshape({8, 8192});
        output.backward();
        observe(input.impl->grad);
        result.checksum += input.impl->grad.rawData[i];
    }
    return result;
}

static Result initialization(int iterations, const std::vector<int>& shape) {
    Result result;
#ifdef RASH_BENCH_REINIT
    Tensor tensor(shape);
#endif
    for (int step = 1; step <= iterations; ++step) {
#ifdef RASH_BENCH_REINIT
        tensor.init("uniform");
#else
        auto tensor = Tensor::rand(shape);
#endif
        observe(tensor.impl->hostData());
        result.checksum += static_cast<double>(tensor.impl->hostData().rawData.size());
        for (std::size_t checkpoint = 0; checkpoint < rssCheckpoints.size(); ++checkpoint) {
            if (step == rssCheckpoints[checkpoint]) result.rssMiB[checkpoint] = residentMemoryMiB();
        }
    }
    return result;
}

static Result smallInitialization(int iterations) { return initialization(iterations, {16, 16}); }

static Result largeInitialization(int iterations) { return initialization(iterations, {256, 256}); }

static Result arithmetic(int iterations) {
    Tensor x(filled({64, 64}) + 0.7, true, "x");
    Tensor y(filled({64, 64}) + 1.3, true, "y");
    Tensor bias(filled({64}) + 0.5, true, "bias");
    Result result;
    for (int step = 1; step <= iterations; ++step) {
        x.zeroGrad();
        y.zeroGrad();
        bias.zeroGrad();
        auto loss = ((x * y + bias) / y - x).pow(2);
        loss.backward();
        for (std::size_t checkpoint = 0; checkpoint < rssCheckpoints.size(); ++checkpoint) {
            if (step == rssCheckpoints[checkpoint]) result.rssMiB[checkpoint] = residentMemoryMiB();
        }
    }
    result.checksum = static_cast<double>(x.fetchGrad().sum()) + static_cast<double>(y.fetchGrad().sum())
                      + static_cast<double>(bias.fetchGrad().sum());
    return result;
}

static Result matmulBackward(int iterations) {
    Tensor left(filled({32, 32}) + 0.1, true, "left");
    Tensor right(filled({32, 32}) + 0.2, true, "right");
    for (int step = 0; step < iterations; ++step) {
        left.zeroGrad();
        right.zeroGrad();
        Tensor::matmul(left, right).backward();
    }
    Result result;
    result.checksum = static_cast<double>(left.fetchGrad().sum()) + static_cast<double>(right.fetchGrad().sum());
    return result;
}

static Result power(int iterations) {
    Tensor input(filled({4096}), true, "power input");
    for (int i = 0; i < iterations; ++i) {
        input.zeroGrad();
        auto result = input.pow(3);
        result.backward();
        observe(input.impl->grad);
    }
    Result result;
    result.checksum = static_cast<double>(input.fetchGrad().sum());
    return result;
}

#ifdef RASH_BENCH_EXP2
static Result exp2Backward(int iterations) {
    Tensor input(filled({1024}, 10.0), true, "exponents");
    Result result;
    for (int step = 1; step <= iterations; ++step) {
        input.zeroGrad();
        auto output = input.exp2();
        output.backward();
        for (std::size_t checkpoint = 0; checkpoint < rssCheckpoints.size(); ++checkpoint) {
            if (step == rssCheckpoints[checkpoint]) result.rssMiB[checkpoint] = residentMemoryMiB();
        }
    }
    result.checksum = static_cast<double>(input.fetchGrad().sum());
    return result;
}
#endif

#ifdef RASH_BENCH_ATAN2
static Result atan2Broadcast(int iterations) {
    Tensor y(filled({64, 1}) + 0.4, true, "y");
    Tensor x(filled({1, 64}) + 0.7, true, "x");
    Result result;
    for (int step = 1; step <= iterations; ++step) {
        y.zeroGrad();
        x.zeroGrad();
        auto angle = Tensor::atan2(y, x);
        angle.backward();
        for (std::size_t checkpoint = 0; checkpoint < rssCheckpoints.size(); ++checkpoint) {
            if (step == rssCheckpoints[checkpoint]) result.rssMiB[checkpoint] = residentMemoryMiB();
        }
    }
    result.checksum = static_cast<double>(y.fetchGrad().sum()) + static_cast<double>(x.fetchGrad().sum());
    return result;
}

#endif

static Result softmax(int iterations) {
    Tensor logits(filled({256, 128}), true, "logits");
    Tensor weights(filled({128}), false, "weights");
    rash::Softmax activation;
    Result result;
    for (int i = 0; i < iterations; ++i) {
        logits.zeroGrad();
        auto probabilities = activation(logits);
        auto scores = probabilities * weights;
        scores.backward();
        observe(logits.impl->grad);
        result.checksum += logits.impl->grad.rawData[i];
    }
    return result;
}

static double residentMemoryMiB() {
#ifdef __APPLE__
    mach_task_basic_info_data_t info{};
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                  reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS) {
        return info.resident_size / (1024.0 * 1024.0);
    }
#endif
    return 0.0;
}

static Result retention(int iterations) {
    Tensor parameter(filled({256}), true, "parameter");
    Result result;
    for (int i = 1; i <= iterations; ++i) {
        parameter.zeroGrad();
        auto shared = parameter + parameter;
        auto unused = shared.exp();
        auto loss = shared * shared;
        loss.backward();
        for (std::size_t checkpoint = 0; checkpoint < rssCheckpoints.size(); ++checkpoint) {
            if (i == rssCheckpoints[checkpoint]) result.rssMiB[checkpoint] = residentMemoryMiB();
        }
    }
    result.checksum = parameter.fetchGrad().rawData.front();
    return result;
}

int main(int argc, char** argv) {
    if (argc < 2 || argc > 3) {
        std::cerr << "Usage: profile WORKLOAD [--phases]\n";
        return 1;
    }
    const std::string_view workload = argv[1];
    const bool phases = argc == 3 && std::string_view(argv[2]) == "--phases" && workload == "training";
    if (argc == 3 && !phases) {
        std::cerr << "--phases is available for training\n";
        return 1;
    }

    struct Workload {
        std::string_view name;
        int iterations;
        Result (*run)(int);
    };
    const Workload workloads[]{{"training", 30000, nullptr}, {"broadcast", 240, broadcast},
                               {"broadcast-gradient", 240, broadcastGradient}, {"reduce", 240, reduce},
                               {"matmul", 100, matmul}, {"matmul-backward", 20000, matmulBackward},
                               {"batched-matmul-small", 400000, smallBatchedMatmul},
                               {"batched-matmul-large", 2000, largeBatchedMatmul},
                               {"permute-singleton", 600, permuteSingleton},
                               {"permute-spatial", 600, permuteSpatial},
                               {"reshape-backward", 1500, reshapeBackward},
                               {"initialize-small", 20000, smallInitialization},
                               {"initialize-large", 300, largeInitialization}, {"arithmetic", 20000, arithmetic}, {"power", 2000, power}, {"softmax", 500, softmax},
                               {"retention", 20000, retention},
#ifdef RASH_BENCH_DATALOADER
                               {"dataset-eager", 20000, eagerDataset},
                               {"dataset-stream", 20000, streamedDataset},
#endif
#ifdef RASH_BENCH_NETWORK
                               {"network-forward-train", 30000, predictionTrain},
                               {"network-forward-eval", 30000, predictionEval},
#endif
#ifdef RASH_BENCH_EXP2
                               {"exp2", 20000, exp2Backward},
#endif
#ifdef RASH_BENCH_ATAN2
                               {"atan2", 20000, atan2Broadcast},
#endif
    };
    const auto entry = std::find_if(std::begin(workloads), std::end(workloads),
                                    [&](const Workload& item) { return item.name == workload; });
    if (entry == std::end(workloads)) {
        std::cerr << "Unknown workload " << workload << '\n';
        return 1;
    }
    const auto run = [&](int iterations) { return entry->run ? entry->run(iterations) : training(iterations, phases); };
    run(entry->iterations / 20);
#ifdef RASH_BENCH_ALLOCATIONS
    countAllocations = true;
#endif
    const auto start = Clock::now();
    const auto result = run(entry->iterations);
    const auto elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
#ifdef RASH_BENCH_ALLOCATIONS
    countAllocations = false;
#endif

    std::cout << std::setprecision(16) << "ms=" << elapsed << " checksum=" << result.checksum;
    if (phases) {
        std::cout << " forward_ms=" << result.phaseMs[0] << " backward_ms=" << result.phaseMs[1]
                  << " update_ms=" << result.phaseMs[2];
    }
    if (result.rssMiB[0] != 0.0) {
        std::cout << " rss_mib_1000=" << result.rssMiB[0] << " rss_mib_10000=" << result.rssMiB[1]
                  << " rss_mib_20000=" << result.rssMiB[2];
    }
#ifdef RASH_BENCH_ALLOCATIONS
    std::cout << " new_calls=" << allocationCount;
#endif
    std::cout << '\n';
}
