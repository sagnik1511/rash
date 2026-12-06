#ifndef RASH_DATA_AUDIO_HPP
#define RASH_DATA_AUDIO_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace rash::data {

struct Audio {
    std::uint32_t sampleRate;
    std::size_t frames;
    std::size_t channels;
    // Frame-major interleaved channels, normalized to [-1, 1).
    std::vector<double> samples;
};

namespace detail {

inline std::uint32_t wavLittleEndian(const unsigned char* bytes, std::size_t count) {
    std::uint32_t value = 0;
    for (std::size_t i = 0; i < count; ++i) {
        value |= static_cast<std::uint32_t>(bytes[i]) << (8 * i);
    }
    return value;
}

} // namespace detail

// Read one little-endian RIFF/WAVE file containing uncompressed integer PCM.
inline Audio readWav(const std::filesystem::path& path) {
    const auto error = [&](const char* message) {
        return std::runtime_error("WAV file " + path.string() + ": " + message);
    };
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) throw error("could not open");
    const std::streamoff fileSize = input.tellg();
    if (fileSize < 12) throw error("incomplete RIFF header");
    const auto seek = [&](std::uint64_t position) {
        if (!input.seekg(static_cast<std::streamoff>(position))) throw error("could not seek");
    };
    const auto read = [&](unsigned char* buffer, std::size_t size) {
        if (!input.read(reinterpret_cast<char*>(buffer), static_cast<std::streamsize>(size))) {
            throw error("unexpected end of file or read error");
        }
    };
    const auto littleEndian = detail::wavLittleEndian;

    seek(0);
    std::array<unsigned char, 12> riff;
    read(riff.data(), riff.size());
    if (std::memcmp(riff.data(), "RIFF", 4) != 0 ||
        std::memcmp(riff.data() + 8, "WAVE", 4) != 0) {
        throw error("expected a little-endian RIFF/WAVE file");
    }
    const std::uint64_t riffEnd = 8ULL + littleEndian(riff.data() + 4, 4);
    if (riffEnd < riff.size() || riffEnd > static_cast<std::uint64_t>(fileSize)) {
        throw error("invalid RIFF size");
    }

    std::uint32_t sampleRate = 0;
    std::size_t channels = 0;
    std::size_t bytesPerSample = 0;
    std::uint64_t dataOffset = 0;
    std::uint32_t dataSize = 0;
    for (std::uint64_t position = riff.size(); position < riffEnd;) {
        std::array<unsigned char, 8> chunk;
        if (riffEnd - position < chunk.size()) throw error("incomplete chunk header");
        read(chunk.data(), chunk.size());
        const std::uint32_t size = littleEndian(chunk.data() + 4, 4);
        const std::uint64_t payload = position + chunk.size();
        const auto payloadEnd = payload + size;
        const bool isData = std::memcmp(chunk.data(), "data", 4) == 0;
        // Some WAV exporters omit the pad byte for the final data chunk.
        const auto nextChunk = isData && payloadEnd == riffEnd ? payloadEnd
                                                             : payloadEnd + (size % 2U);
        if (nextChunk > riffEnd) throw error("chunk extends past the RIFF boundary");

        if (std::memcmp(chunk.data(), "fmt ", 4) == 0) {
            std::array<unsigned char, 16> format;
            if (bytesPerSample || size < format.size()) throw error("invalid format chunk");
            read(format.data(), format.size());
            const auto encoding = littleEndian(format.data(), 2);
            if (encoding != 1) throw error("expected integer PCM encoding");

            channels = littleEndian(format.data() + 2, 2);
            sampleRate = littleEndian(format.data() + 4, 4);
            const auto byteRate = littleEndian(format.data() + 8, 4);
            const auto blockAlign = littleEndian(format.data() + 12, 2);
            const auto bits = littleEndian(format.data() + 14, 2);
            if (bits != 8 && bits != 16 && bits != 24 && bits != 32) {
                throw error("expected 8-, 16-, 24-, or 32-bit samples");
            }
            bytesPerSample = bits / 8;
            if (!channels || !sampleRate || blockAlign != channels * bytesPerSample ||
                byteRate != static_cast<std::uint64_t>(sampleRate) * blockAlign) {
                throw error("inconsistent sample rate or frame size");
            }
        } else if (isData) {
            if (!bytesPerSample || dataOffset) throw error("invalid data chunk");
            dataOffset = payload;
            dataSize = size;
        }

        position = nextChunk;
        if (position < riffEnd) seek(position);
    }
    if (!dataOffset) throw error("missing data chunk");
    const std::size_t frameSize = channels * bytesPerSample;
    if (dataSize % frameSize != 0) throw error("data ends in a partial frame");

    Audio audio{sampleRate, dataSize / frameSize, channels, {}};
    const std::size_t sampleCount = dataSize / bytesPerSample;
    if (sampleCount > audio.samples.max_size()) throw error("sample count exceeds storage limit");
    audio.samples.reserve(sampleCount);
    seek(dataOffset);

    // Work in whole samples, using bounded scratch space even for long clips.
    std::array<unsigned char, 16 * 1024> buffer;
    const std::size_t samplesPerRead = buffer.size() / bytesPerSample;
    const auto halfRange = std::int64_t{1} << (8 * bytesPerSample - 1);
    const double scale = 1.0 / static_cast<double>(halfRange);
    for (std::size_t remaining = sampleCount; remaining;) {
        const auto count = std::min(remaining, samplesPerRead);
        const auto byteCount = count * bytesPerSample;
        read(buffer.data(), byteCount);
        for (std::size_t offset = 0; offset < byteCount; offset += bytesPerSample) {
            const std::int64_t raw = littleEndian(buffer.data() + offset, bytesPerSample);
            const std::int64_t value = bytesPerSample == 1 ? raw - halfRange
                                      : raw < halfRange   ? raw
                                                          : raw - 2 * halfRange;
            audio.samples.push_back(static_cast<double>(value) * scale);
        }
        remaining -= count;
    }
    return audio;
}

} // namespace rash::data

#endif
