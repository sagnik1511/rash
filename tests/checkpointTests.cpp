#include "rash/nn.hpp"
#include "testSupport.hpp"

#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
using rash::Tensor;
using rash::TensorMeta;
using rash::nn::Network;
using rash_test::expect;
using rash_test::expectError;
using rash_test::require;

class CheckpointModel final : public Network {
   public:
    CheckpointModel()
        : linear_(addModule<rash::nn::Linear>("linear layer", 2, 2)),
          norm_(addModule<rash::nn::BatchNorm>("norm", 2, 1e-5, 1.0)) {
        registerParameter("shared weight", linear_.weight());
    }

    rash::nn::Linear& linear() { return linear_; }
    rash::nn::BatchNorm& normalization() { return norm_; }

   private:
    rash::nn::Linear& linear_;
    rash::nn::BatchNorm& norm_;

    Tensor forwardImpl(Inputs inputs, bool train) override {
        return norm_(linear_(*inputs.begin(), train), train);
    }
};

class StateShape final : public Network {
   public:
    explicit StateShape(std::vector<int> shape, bool buffer = false)
        : value_(std::move(shape), !buffer) {
        if (buffer) registerBuffer("value", value_);
        else registerParameter("value", value_);
    }

   private:
    Tensor value_;

    Tensor forwardImpl(Inputs, bool) override { return value_; }
};

class TwoStates final : public Network {
   public:
    explicit TwoStates(bool reverse) : first_(4.0, true, "first"), second_(8.0, true, "second") {
        if (reverse) {
            registerParameter("second", second_);
            registerParameter("first", first_);
        } else {
            registerParameter("first", first_);
            registerParameter("second", second_);
        }
    }

   private:
    Tensor first_;
    Tensor second_;

    Tensor forwardImpl(Inputs, bool) override { return first_ - second_; }
};

class Fixture {
   public:
    ~Fixture() {
        std::error_code ignored;
        fs::remove(path, ignored);
    }

    const fs::path path = "rash-checkpoint-test.rash";
};

std::string bytes(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    require(static_cast<bool>(in), "Cannot open fixture checkpoint");
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

void write(const fs::path& path, const std::string& data) {
    std::ofstream out(path, std::ios::binary);
    out.write(data.data(), static_cast<std::streamsize>(data.size()));
    out.close();
    require(static_cast<bool>(out), "Cannot write fixture checkpoint");
}

void roundTripPreservesInferenceAndBuffers() {
    Fixture file;
    CheckpointModel source, restored;
    source.linear().weight().updateData(TensorMeta({1, -2, 3, 0.25}, {2, 2}));
    source.linear().bias().updateData(TensorMeta({2, -1}, {2}));
    const Tensor inputs({1, 3, 4, -2, -3, 5}, {3, 2}, false, "inputs");
    source(inputs, true);
    auto aliases = restored.parameters();
    require(aliases.size() == 4 && restored.namedState().size() == 6,
            "Buffers became parameters or shared weight was stored twice");

    rash::nn::saveModel(restored, file.path);
    rash::nn::saveModel(source, file.path);
    aliases.front().updateGrad(TensorMeta({1, 2, 3, 4}, {2, 2}));
    rash::nn::loadModel(restored, file.path);

    const auto expected = source(inputs, false).fetchData().rawData;
    require(restored(inputs, false).fetchData().rawData == expected, "Checkpoint changed inference values");
    expect(aliases.front().fetchData(), {2, 2}, {1, -2, 3, 0.25});
    expect(aliases.front().fetchGrad(), {2, 2}, {0, 0, 0, 0});
    expect(restored.normalization().runningMean(), {2}, source.normalization().runningMean().rawData);
    expect(restored.normalization().runningVariance(), {2}, source.normalization().runningVariance().rawData);
}

void checkpointMatchesNamesAcrossRegistrationOrder() {
    Fixture file;
    TwoStates source(false), restored(true);
    auto params = source.parameters();
    params[0].updateData(TensorMeta(6.0));
    params[1].updateData(TensorMeta(-3.0));
    rash::nn::saveModel(source, file.path);
    rash::nn::loadModel(restored, file.path);
    expect(restored.forward({}, false).fetchData(), {1}, {9});
}

void rejectsMalformedCheckpointWithoutUpdatingModel() {
    Fixture file;
    CheckpointModel source, restored;
    source.linear().weight().updateData(TensorMeta({2, 3, 5, 7}, {2, 2}));
    rash::nn::saveModel(source, file.path);
    const auto good = bytes(file.path);
    const auto before = restored.linear().weight().fetchData();

    for (const auto& damaged : {good.substr(0, good.size() - 1), good + "x", "BAD" + good.substr(3)}) {
        write(file.path, damaged);
        expectError<std::runtime_error>([&] { rash::nn::loadModel(restored, file.path); },
                                        "Invalid checkpoint was accepted");
        expect(restored.linear().weight().fetchData(), before.shape(), before.rawData);
    }
}

void rejectsShapeAndRoleMismatch() {
    Fixture file;
    StateShape source({2, 3}), wrongShape({3, 2}), wrongRole({2, 3}, true);
    rash::nn::saveModel(source, file.path);
    expectError<std::runtime_error>([&] { rash::nn::loadModel(wrongShape, file.path); },
                                    "Accepted the wrong shape with the same element count");
    expectError<std::runtime_error>([&] { rash::nn::loadModel(wrongRole, file.path); },
                                    "Accepted a parameter checkpoint for a buffer");
}

}  // namespace

int main() {
    return rash_test::runCases({
        {"checkpoint prediction round trip and persistent buffers", roundTripPreservesInferenceAndBuffers},
        {"checkpoint matches names across registration order", checkpointMatchesNamesAcrossRegistrationOrder},
        {"malformed checkpoint preserves destination state", rejectsMalformedCheckpointWithoutUpdatingModel},
        {"checkpoint rejects shape and role mismatches", rejectsShapeAndRoleMismatch},
    });
}
