#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <utility>
#include <vector>

#include "network.hpp"

namespace rash::nn {
namespace checkpoint_detail {

inline constexpr std::string_view magic = "RASHNN01";

static_assert(sizeof(double) == sizeof(std::uint64_t) && std::numeric_limits<double>::is_iec559,
              "RASH checkpoints require IEEE 754 binary64 doubles");

inline void writeBytes(std::ostream& output, const void* data, std::size_t size) {
    if (size == 0) return;
    if (size > static_cast<std::size_t>(std::numeric_limits<std::streamsize>::max()) ||
        !output.write(static_cast<const char*>(data), static_cast<std::streamsize>(size))) {
        throw std::runtime_error("Could not write RASH checkpoint");
    }
}

inline void readBytes(std::istream& input, void* data, std::size_t size) {
    if (size == 0) return;
    if (size > static_cast<std::size_t>(std::numeric_limits<std::streamsize>::max()) ||
        !input.read(static_cast<char*>(data), static_cast<std::streamsize>(size))) {
        throw std::runtime_error("Could not read RASH checkpoint");
    }
}

template <typename UInt>
void writeInteger(std::ostream& output, UInt value) {
    std::array<unsigned char, sizeof(UInt)> bytes{};
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        bytes[i] = static_cast<unsigned char>(value >> (8 * i));
    }
    writeBytes(output, bytes.data(), bytes.size());
}

template <typename UInt>
UInt readInteger(std::istream& input) {
    std::array<unsigned char, sizeof(UInt)> bytes{};
    readBytes(input, bytes.data(), bytes.size());
    UInt value = 0;
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        value |= static_cast<UInt>(bytes[i]) << (8 * i);
    }
    return value;
}

inline std::uint32_t fieldSize(std::size_t size) {
    if (size > std::numeric_limits<std::uint32_t>::max()) {
        throw std::length_error("RASH checkpoint field exceeds format limit");
    }
    return static_cast<std::uint32_t>(size);
}

inline bool littleEndian() {
    const std::uint16_t value = 1;
    return *reinterpret_cast<const unsigned char*>(&value) == 1;
}

inline void writeValues(std::ostream& output, const std::vector<double>& values) {
    if (littleEndian()) {
        writeBytes(output, values.data(), values.size() * sizeof(double));
        return;
    }
    for (const double& value : values) {
        std::uint64_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        writeInteger(output, bits);
    }
}

inline void readValues(std::istream& input, std::vector<double>& values) {
    if (littleEndian()) {
        readBytes(input, values.data(), values.size() * sizeof(double));
        return;
    }
    for (double& value : values) {
        const auto bits = readInteger<std::uint64_t>(input);
        std::memcpy(&value, &bits, sizeof(value));
    }
}

class TemporaryCheckpoint {
   public:
    explicit TemporaryCheckpoint(const std::filesystem::path& parent) {
        static std::atomic<std::uint64_t> sequence{0};
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        for (int attempt = 0; attempt < 32; ++attempt) {
            auto candidate = parent / (".rash-checkpoint-" + std::to_string(stamp) + "-" +
                                       std::to_string(sequence.fetch_add(1, std::memory_order_relaxed)));
            auto file = candidate / "model";
            if (std::filesystem::create_directory(candidate)) {
                directory_ = std::move(candidate);
                file_ = std::move(file);
                return;
            }
        }
        throw std::runtime_error("Could not reserve a temporary RASH checkpoint path");
    }

    TemporaryCheckpoint(const TemporaryCheckpoint&) = delete;
    TemporaryCheckpoint& operator=(const TemporaryCheckpoint&) = delete;

    ~TemporaryCheckpoint() {
        std::error_code ignored;
        std::filesystem::remove(file_, ignored);
        std::filesystem::remove(directory_, ignored);
    }

    const std::filesystem::path& file() const noexcept { return file_; }

   private:
    std::filesystem::path directory_;
    std::filesystem::path file_;
};

}  // namespace checkpoint_detail

/// Save named parameters and registered buffers for a constructed model.
inline void saveModel(const Network& model, const std::filesystem::path& path) {
    using namespace checkpoint_detail;
    const auto state = model.namedState();
    const TemporaryCheckpoint temporary(path.parent_path());
    const auto file = temporary.file();
    std::ofstream output(file, std::ios::binary);
    writeBytes(output, magic.data(), magic.size());
    writeInteger(output, fieldSize(state.size()));
    for (const auto& entry : state) {
        const auto& data = entry.tensor.impl->hostData();
        const auto shape = data.shape();
        writeInteger(output, fieldSize(entry.name.size()));
        writeBytes(output, entry.name.data(), entry.name.size());
        writeInteger(output, static_cast<std::uint32_t>(entry.buffer));
        writeInteger(output, fieldSize(shape.size()));
        for (const int axis : shape) writeInteger(output, static_cast<std::uint32_t>(axis));
        writeInteger(output, static_cast<std::uint64_t>(data.rawData.size()));
        writeValues(output, data.rawData);
    }
    output.close();
    if (!output) throw std::runtime_error("Could not finish writing RASH checkpoint");
    std::filesystem::rename(file, path);
}

/// Validate the entire checkpoint before replacing registered values and clearing their gradients.
inline void loadModel(Network& model, const std::filesystem::path& path) {
    using namespace checkpoint_detail;
    auto state = model.namedState();
    std::ifstream input(path, std::ios::binary);
    std::array<char, magic.size()> signature{};
    readBytes(input, signature.data(), signature.size());
    if (std::string_view(signature.data(), signature.size()) != magic) {
        throw std::runtime_error("Unrecognized RASH checkpoint format");
    }
    if (readInteger<std::uint32_t>(input) != state.size()) {
        throw std::runtime_error("RASH checkpoint state count does not match the model");
    }

    std::unordered_map<std::string_view, std::size_t> names;
    names.reserve(state.size());
    std::size_t maxName = 0;
    for (std::size_t i = 0; i < state.size(); ++i) {
        names.emplace(state[i].name, i);
        maxName = std::max(maxName, state[i].name.size());
    }
    std::vector<std::optional<std::vector<double>>> pending(state.size());
    std::string name;
    for (std::size_t i = 0; i < state.size(); ++i) {
        const auto length = readInteger<std::uint32_t>(input);
        if (length == 0 || length > maxName) throw std::runtime_error("Invalid RASH checkpoint state name");
        name.resize(length);
        readBytes(input, name.data(), name.size());
        const auto entry = names.find(name);
        if (entry == names.end() || pending[entry->second]) {
            throw std::runtime_error("Unknown or duplicate RASH checkpoint state: " + name);
        }
        const auto& expected = state[entry->second];
        const auto& data = expected.tensor.impl->hostData();
        const auto shape = data.shape();
        if (readInteger<std::uint32_t>(input) != static_cast<std::uint32_t>(expected.buffer) ||
            readInteger<std::uint32_t>(input) != shape.size()) {
            throw std::runtime_error("RASH checkpoint state kind or rank does not match: " + name);
        }
        for (const int axis : shape) {
            if (readInteger<std::uint32_t>(input) != static_cast<std::uint32_t>(axis)) {
                throw std::runtime_error("RASH checkpoint shape does not match: " + name);
            }
        }
        if (readInteger<std::uint64_t>(input) != data.rawData.size()) {
            throw std::runtime_error("RASH checkpoint element count does not match: " + name);
        }
        auto& values = pending[entry->second].emplace(data.rawData.size());
        readValues(input, values);
    }
    if (input.peek() != std::char_traits<char>::eof() || input.bad()) {
        throw std::runtime_error("Unexpected trailing data in RASH checkpoint");
    }

    for (std::size_t i = 0; i < state.size(); ++i) {
        state[i].tensor.impl->hostData().rawData.swap(*pending[i]);
        state[i].tensor.zeroGrad();
    }
}

}  // namespace rash::nn
