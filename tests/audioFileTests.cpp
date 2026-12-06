#include "rash/data/audio.hpp"
#include "testSupport.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

using rash_test::expectError;
using rash_test::require;

using Bytes = std::vector<unsigned char>;

void appendNumber(Bytes& bytes, std::uint32_t value, unsigned width) {
    for (unsigned i = 0; i < width; ++i) {
        bytes.push_back(static_cast<unsigned char>(value >> (8 * i)));
    }
}

void appendChunk(Bytes& dest, const char* name, const Bytes& data, bool pad = true) {
    dest.insert(dest.end(), name, name + 4);
    appendNumber(dest, static_cast<std::uint32_t>(data.size()), 4);
    dest.insert(dest.end(), data.begin(), data.end());
    if (pad && data.size() % 2 != 0) dest.push_back(0);
}

Bytes waveFile(unsigned bits, unsigned channels, const Bytes& samples,
               unsigned encoding = 1, bool padData = true) {
    constexpr unsigned sampleRate = 16000;
    const unsigned frameSize = channels * bits / 8;
    Bytes format;
    appendNumber(format, encoding, 2);
    appendNumber(format, channels, 2);
    appendNumber(format, sampleRate, 4);
    appendNumber(format, sampleRate * frameSize, 4);
    appendNumber(format, frameSize, 2);
    appendNumber(format, bits, 2);
    Bytes wav{'W', 'A', 'V', 'E'};
    appendChunk(wav, "JUNK", {1, 2, 3});
    appendChunk(wav, "fmt ", format);
    appendChunk(wav, "data", samples, padData);
    Bytes riff;
    appendChunk(riff, "RIFF", wav, false);
    return riff;
}

struct Fixture {
    std::filesystem::path path;

    Fixture(const std::string& name, const Bytes& bytes) : path(name + ".wav") {
        std::ofstream output(path, std::ios::binary);
        output.write(reinterpret_cast<const char*>(bytes.data()),
                     static_cast<std::streamsize>(bytes.size()));
        require(static_cast<bool>(output), "Could not write WAV fixture");
    }
    ~Fixture() {
        std::error_code error;
        std::filesystem::remove(path, error);
    }
};

void readsStereo() {
    const Fixture fixture("stereo16", waveFile(16, 2, {0, 128, 0, 64, 0, 0, 0, 192}));
    const auto audio = rash::data::readWav(fixture.path);
    require(audio.sampleRate == 16000 && audio.frames == 2 && audio.channels == 2,
            "Incorrect WAV rate or shape");
    require(audio.samples == std::vector<double>{-1.0, 0.5, 0.0, -0.5},
            "Incorrect PCM samples or channel order");
}

void readsUnsigned8AndSigned32() {
    const Fixture unsignedFixture("mono8", waveFile(8, 1, {0, 128, 255}, 1, false));
    const auto unsignedAudio = rash::data::readWav(unsignedFixture.path);
    require(unsignedAudio.frames == 3 && unsignedAudio.channels == 1 &&
            unsignedAudio.samples == std::vector<double>{-1.0, 0.0, 127.0 / 128.0},
            "Incorrect unsigned PCM decoding");

    const Fixture signedFixture("mono32", waveFile(32, 1, {0, 0, 0, 128, 255, 255, 255, 127}));
    const auto signedAudio = rash::data::readWav(signedFixture.path);
    require(signedAudio.samples == std::vector<double>{-1.0, 2147483647.0 / 2147483648.0},
            "Incorrect signed 32-bit PCM decoding");
}

void reads24AcrossBufferBoundaries() {
    constexpr std::size_t frames = 6000;
    Bytes samples;
    for (std::size_t i = 0; i < frames; ++i) {
        appendNumber(samples, i % 2 ? 0x00400000U : 0x00c00000U, 3);
    }
    const Fixture fixture("mono24", waveFile(24, 1, samples));
    const auto audio = rash::data::readWav(fixture.path);
    require(audio.frames == frames && audio.samples.size() == frames, "24-bit WAV lost samples");
    for (std::size_t i = 0; i < frames; ++i) {
        require(audio.samples[i] == (i % 2 ? 0.5 : -0.5), "24-bit WAV decoded an incorrect sample");
    }
}

void readsEmptyAudio() {
    const Fixture fixture("empty16", waveFile(16, 2, {}));
    const auto audio = rash::data::readWav(fixture.path);
    require(audio.frames == 0 && audio.channels == 2 && audio.samples.empty(), "Incorrect empty PCM clip");
}

void rejectsInvalidFiles() {
    const Fixture compressed("nonpcm", waveFile(32, 1, {0, 0, 0, 0}, 3));
    const Fixture partial("partial", waveFile(16, 2, {0, 0}));
    const Fixture wrongTag("wrongTag", {'R', 'I', 'F', 'X', 4, 0, 0, 0, 'W', 'A', 'V', 'E'});
    auto outOfBoundsChunk = waveFile(16, 1, {0, 0});
    outOfBoundsChunk.at(16) = 255; // First JUNK payload exceeds the declared RIFF size.
    const Fixture outOfBounds("largeChunk", outOfBoundsChunk);
    auto missingBytes = waveFile(16, 1, {0, 0});
    missingBytes.pop_back();
    const Fixture truncated("truncated", missingBytes);
    for (const auto& path : {compressed.path, partial.path, wrongTag.path, outOfBounds.path,
                             truncated.path, std::filesystem::path("nonexistent-audio.wav")}) {
        expectError<std::runtime_error>([&] { rash::data::readWav(path); }, "Accepted invalid WAV input");
    }
}

void transformAudio() {
    using namespace rash::data;
    const Audio clip{4, 4, 2, {0, 10, 2, 12, 4, 14, 6, 16}};
    const auto crop = cropAudio(clip, 1, 2);
    require(crop.frames == 2 && crop.sampleRate == 4 && crop.channels == 2 &&
                crop.samples == std::vector<double>{2, 12, 4, 14}, "Crop should use frame offsets");
    require(cropAudio(clip, 4, 0).samples.empty(), "An empty crop should stay empty");
    require(padAudio(crop, 3, -1).samples == std::vector<double>{2, 12, 4, 14, -1, -1},
            "Padding should append complete frames");
    require(shiftAudio(crop, 1).samples == std::vector<double>{0, 0, 2, 12}, "Wrong positive shift");
    require(shiftAudio(crop, -1).samples == std::vector<double>{4, 14, 0, 0}, "Wrong negative shift");
    require(shiftAudio(crop, (std::numeric_limits<std::ptrdiff_t>::min)(), 5).samples ==
                std::vector<double>(4, 5), "Large negative shift should fill every frame");
    require(gainAudio(crop, 0.5).samples == std::vector<double>{1, 6, 2, 7}, "Incorrect gain");

    const auto lower = resampleAudio(clip, 2);
    require(lower.frames == 2 && lower.sampleRate == 2 && lower.channels == 2 &&
                lower.samples == std::vector<double>{1, 11, 5, 15}, "Downsampling mixed channels or skipped averaging");
    const auto fractional = resampleAudio(Audio{3, 3, 1, {1, 2, 3}}, 2);
    require(fractional.frames == 2 && std::abs(fractional.samples[0] - 4.0 / 3) < 1e-12 &&
                std::abs(fractional.samples[1] - 8.0 / 3) < 1e-12,
            "Nonintegral downsampling should use partial input frames");
    const auto higher = resampleAudio(crop, 8);
    require(higher.frames == 4 && higher.sampleRate == 8 &&
                higher.samples == std::vector<double>{2, 12, 3, 13, 4, 14, 4, 14},
            "Upsampling should interpolate within each channel");
    const auto lowest = resampleAudio(clip, 1);
    require(lowest.frames == 1 && lowest.samples == std::vector<double>{3, 13}, "Wrong full-window average");
    require(resampleAudio(Audio{4, 0, 2, {}}, 8).frames == 0, "Empty audio should stay empty when resampled");
    std::mt19937 first(17), second(17);
    const auto unchangedEngine = first;
    require(addAudioNoise(crop, 0, first).samples == crop.samples && first == unchangedEngine,
            "Zero noise should leave the engine state alone");
    const auto noisy = addAudioNoise(crop, 0.1, first);
    require(noisy.samples != crop.samples && noisy.samples == addAudioNoise(crop, 0.1, second).samples,
            "Seeded noise should be reproducible");
    expectError<std::out_of_range>([&] { cropAudio(crop, 1, 2); }, "Accepted an invalid crop");
    expectError<std::invalid_argument>([&] { padAudio(crop, 1); }, "Padding shortened the clip");
    expectError<std::invalid_argument>([&] { resampleAudio(crop, 0); }, "Accepted a zero sample rate");
    expectError<std::invalid_argument>([&] { gainAudio(crop, -1.0); }, "Accepted negative gain");
    expectError<std::invalid_argument>([&] { addAudioNoise(crop, -1.0, first); }, "Accepted negative deviation");
}

} // namespace

int main() {
    return rash_test::runCases({
        {"Stereo PCM16", readsStereo},
        {"Unsigned PCM8 and signed PCM32", readsUnsigned8AndSigned32},
        {"Buffered PCM24", reads24AcrossBufferBoundaries},
        {"Empty PCM", readsEmptyAudio},
        {"Invalid WAV", rejectsInvalidFiles},
        {"Audio preprocessing and augmentation", transformAudio},
    });
}
