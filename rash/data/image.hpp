#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef RASH_ENABLE_STB_IMAGE
#include <cstdio>
#include <memory>

#include <stb_image.h>
#endif

namespace rash::data {

struct Image {
    int height;
    int width;
    int channels;
    // Contiguous C x H x W with one row-major plane per channel.
    std::vector<std::uint8_t> pixels;
};

namespace image_detail {

inline std::size_t sampleCount(int height, int width, int channels)
{
    if (height <= 0 || width <= 0 || channels <= 0) {
        throw std::runtime_error("Invalid image dimensions");
    }

    const auto rows = static_cast<std::size_t>(height);
    const auto columns = static_cast<std::size_t>(width);
    const auto stride = static_cast<std::size_t>(channels);
    const auto limit = std::vector<std::uint8_t>().max_size();
    if (columns > limit / stride || rows > limit / (columns * stride)) {
        throw std::runtime_error("Image dimensions exceed the pixel buffer limit");
    }
    return rows * columns * stride;
}

// Store a block of complete input pixels into their output channel planes.
template <typename ReadSample>
inline void writeChannelPlanes(Image& image, std::size_t firstPixel, std::size_t pixelCount,
                               ReadSample readSample)
{
    const auto channels = static_cast<std::size_t>(image.channels);
    const auto planeSize = image.pixels.size() / channels;
    for (std::size_t channel = 0; channel < channels; ++channel) {
        auto* destination = image.pixels.data() + channel * planeSize + firstPixel;
        for (std::size_t pixel = 0, sample = channel; pixel < pixelCount; ++pixel, sample += channels) {
            destination[pixel] = readSample(sample);
        }
    }
}

inline bool isWhitespace(int byte)
{
    return byte == ' ' || byte == '\t' || byte == '\n' || byte == '\r' ||
           byte == '\f' || byte == '\v';
}

inline void discardComment(std::istream& input)
{
    int byte = input.peek();
    while (byte >= 0 && byte != '\n' && byte != '\r') {
        input.get();
        byte = input.peek();
    }
}

inline int readHeaderNumber(std::istream& input, int limit)
{
    while (true) {
        const int byte = input.peek();
        if (isWhitespace(byte)) {
            input.get();
        } else if (byte == '#') {
            discardComment(input);
        } else {
            break;
        }
    }

    int value = 0;
    int byte = input.peek();
    while (byte >= '0' && byte <= '9') {
        const int digit = byte - '0';
        if (value > (limit - digit) / 10) {
            throw std::runtime_error("PNM header number is out of range");
        }
        value = value * 10 + digit;
        input.get();
        byte = input.peek();
    }
    if (value == 0 || (!isWhitespace(byte) && byte != '#')) {
        throw std::runtime_error("Invalid PNM header number");
    }
    return value;
}

inline void readRaster(std::istream& input, char* destination, std::size_t size)
{
    if (!input.read(destination, static_cast<std::streamsize>(size))) {
        throw std::runtime_error("Truncated PNM raster");
    }
}

inline std::uint8_t scaleSample(unsigned sample, unsigned maxValue)
{
    if (sample > maxValue) {
        throw std::runtime_error("PNM sample exceeds the declared maximum");
    }
    return static_cast<std::uint8_t>((sample * 255U + maxValue / 2U) / maxValue);
}

} // namespace image_detail

// Read the first image of a binary PGM (P5) or PPM (P6) file.
// Samples are stored as bytes scaled to 0..255, including 16-bit PNM input.
inline Image readImage(const std::filesystem::path& path)
{
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("Could not open image file: " + path.string());
    }
    const int prefix = input.get();
    const int kind = input.get();
    if (prefix != 'P' || (kind != '5' && kind != '6') ||
        (!image_detail::isWhitespace(input.peek()) && input.peek() != '#')) {
        throw std::runtime_error("Expected a binary PGM (P5) or PPM (P6) file");
    }

    const int width = image_detail::readHeaderNumber(input, std::numeric_limits<int>::max());
    const int height = image_detail::readHeaderNumber(input, std::numeric_limits<int>::max());
    const auto maxValue = static_cast<unsigned>(image_detail::readHeaderNumber(input, 65535));
    if (input.peek() == '#') {
        image_detail::discardComment(input);
    }
    // Consume precisely the separator so the first binary sample may be whitespace.
    if (!image_detail::isWhitespace(input.get())) {
        throw std::runtime_error("Expected a whitespace separator before the PNM raster");
    }

    const int channels = kind == '5' ? 1 : 3;
    const auto count = image_detail::sampleCount(height, width, channels);
    const auto rasterStart = input.tellg();
    input.seekg(0, std::ios::end);
    const auto end = input.tellg();
    const unsigned bytesPerSample = maxValue < 256 ? 1 : 2;
    if (rasterStart < 0 || end < rasterStart ||
        static_cast<std::uintmax_t>(end - rasterStart) / bytesPerSample < count) {
        throw std::runtime_error("Truncated PNM raster");
    }
    input.seekg(rasterStart);

    Image image{height, width, channels, std::vector<std::uint8_t>(count)};
    if (channels == 1 && bytesPerSample == 1) {
        image_detail::readRaster(input, reinterpret_cast<char*>(image.pixels.data()), count);
        if (maxValue != 255) {
            for (auto& sample : image.pixels) {
                sample = image_detail::scaleSample(sample, maxValue);
            }
        }
        return image;
    }

    // Read whole pixels so each block can be written into the output planes directly.
    std::array<std::uint8_t, 16 * 1024> buffer;
    const auto bytesPerPixel = static_cast<std::size_t>(channels) * bytesPerSample;
    const auto pixelsPerRead = buffer.size() / bytesPerPixel;
    const auto pixelCount = count / static_cast<std::size_t>(channels);
    const auto readPlanes = [&](auto readSample) {
        for (std::size_t offset = 0; offset < pixelCount;) {
            const auto block = std::min(pixelCount - offset, pixelsPerRead);
            image_detail::readRaster(input, reinterpret_cast<char*>(buffer.data()), block * bytesPerPixel);
            image_detail::writeChannelPlanes(image, offset, block, readSample);
            offset += block;
        }
    };
    if (maxValue == 255) {
        readPlanes([&](std::size_t index) { return buffer[index]; });
    } else if (bytesPerSample == 1) {
        readPlanes([&](std::size_t index) { return image_detail::scaleSample(buffer[index], maxValue); });
    } else {
        readPlanes([&](std::size_t index) {
            const unsigned sample = (static_cast<unsigned>(buffer[index * 2]) << 8) | buffer[index * 2 + 1];
            return image_detail::scaleSample(sample, maxValue);
        });
    }
    return image;
}

#ifdef RASH_ENABLE_STB_IMAGE
// Link one translation unit that defines STB_IMAGE_IMPLEMENTATION before
// including stb_image.h. A requested channel count of zero preserves the source.
inline Image readStbImage(const std::filesystem::path& path, int requestedChannels = 0)
{
    if (requestedChannels < 0 || requestedChannels > 4) {
        throw std::invalid_argument("Requested image channel count must be between 0 and 4");
    }

#ifdef _WIN32
    std::unique_ptr<std::FILE, decltype(&std::fclose)> input(
        ::_wfopen(path.c_str(), L"rb"), &std::fclose);
#else
    std::unique_ptr<std::FILE, decltype(&std::fclose)> input(
        std::fopen(path.c_str(), "rb"), &std::fclose);
#endif
    if (!input) {
        throw std::runtime_error("Could not open image file: " + path.string());
    }

    int width = 0;
    int height = 0;
    int channelsInFile = 0;
    std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> pixels(
        stbi_load_from_file(input.get(), &width, &height, &channelsInFile, requestedChannels),
        &stbi_image_free);
    if (!pixels) {
        throw std::runtime_error("Could not decode image file: " + path.string());
    }

    const int channels = requestedChannels == 0 ? channelsInFile : requestedChannels;
    const auto count = image_detail::sampleCount(height, width, channels);
    if (channels == 1) {
        return Image{height, width, channels, std::vector<std::uint8_t>(pixels.get(), pixels.get() + count)};
    }

    Image image{height, width, channels, std::vector<std::uint8_t>(count)};
    const auto* source = pixels.get();
    image_detail::writeChannelPlanes(image, 0, count / static_cast<std::size_t>(channels),
                                    [source](std::size_t index) { return source[index]; });
    return image;
}
#endif

} // namespace rash::data
