#include "rash/data/audio.hpp"
#include "testSupport.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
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

} // namespace

int main() {
    return rash_test::runCases({
        {"Stereo PCM16", readsStereo},
        {"Unsigned PCM8 and signed PCM32", readsUnsigned8AndSigned32},
        {"Buffered PCM24", reads24AcrossBufferBoundaries},
        {"Empty PCM", readsEmptyAudio},
        {"Invalid WAV", rejectsInvalidFiles},
    });
}
