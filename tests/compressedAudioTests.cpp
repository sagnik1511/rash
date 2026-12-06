#include "rash/data/ffmpegAudio.hpp"
#include "testSupport.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>

namespace {

using rash_test::expectError;
using rash_test::require;

void checkLossy(const rash::data::Audio& decoded, const rash::data::Audio& source) {
    require(decoded.sampleRate == source.sampleRate, "Sample rate changed");
    require(decoded.channels == 2, "Stereo channels were lost");
    require(decoded.frames >= 12000 && decoded.frames <= 12300, "Unexpected frame count");
    require(decoded.samples.size() == decoded.frames * decoded.channels, "Invalid sample storage");

    // Compare the interior of the clip so encoder delay and padding at the ends do not dominate.
    for (std::size_t channel = 0; channel < decoded.channels; ++channel) {
        double error = 0;
        for (std::size_t index = 1500; index < 10500; ++index) {
            const auto value = decoded.samples[index * decoded.channels + channel];
            require(std::isfinite(value), "Non-finite decoded sample");
            const auto difference = value - source.samples[index * source.channels + channel];
            error += difference * difference;
        }
        require(std::sqrt(error / 9000.0) < 0.025, "Unexpected amplitude or channel ordering");
    }
}

}  // namespace

int main() {
    try {
        const auto source = rash::data::readAudio("source.wav");
        require(source.frames == 12000 && source.channels == 2 && source.sampleRate == 48000,
                "Unexpected fixture shape");

        checkLossy(rash::data::readAudio("stereo.MP3"), source);
        checkLossy(rash::data::readAudio("stereo track.m4a"), source);

        const auto mono = rash::data::readAudio("mono.mp3");
        require(mono.channels == 1 && mono.sampleRate == 24000 && mono.frames == 6000 &&
                    mono.samples.size() == mono.frames,
                "Mono MP3 metadata or shape changed");

        const auto lossless = rash::data::readAudio("lossless.m4a");
        require(lossless.frames == source.frames && lossless.channels == source.channels &&
                    lossless.sampleRate == source.sampleRate && lossless.samples == source.samples,
                "ALAC decode should exactly match its PCM source");

        std::ofstream("invalid.m4a", std::ios::binary) << "not an M4A file";
        expectError<std::runtime_error>([] { rash::data::readAudio("invalid.m4a"); },
                                        "Invalid M4A should fail");
        expectError<std::runtime_error>([] { rash::data::readAudio("missing.mp3"); },
                                        "Missing MP3 should fail");
        expectError<std::invalid_argument>([] { rash::data::readAudio("unknown.flac"); },
                                           "Unsupported extension should fail");
        std::filesystem::remove("invalid.m4a");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
