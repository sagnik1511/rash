#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace rash::data {

struct Image {
    int height;
    int width;
    int channels;
    // Row-major H x W x C with adjacent channels within each pixel.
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
    if (bytesPerSample == 1) {
        image_detail::readRaster(input, reinterpret_cast<char*>(image.pixels.data()), count);
        if (maxValue != 255) {
            for (auto& sample : image.pixels) {
                sample = image_detail::scaleSample(sample, maxValue);
            }
        }
    } else {
        std::array<unsigned char, 8192> buffer;
        for (std::size_t offset = 0; offset < count;) {
            const auto remaining = count - offset;
            const auto samples = remaining < buffer.size() / 2 ? remaining : buffer.size() / 2;
            image_detail::readRaster(input, reinterpret_cast<char*>(buffer.data()), samples * 2);
            for (std::size_t i = 0; i < samples; ++i) {
                const unsigned sample = (static_cast<unsigned>(buffer[i * 2]) << 8) |
                                        buffer[i * 2 + 1];
                image.pixels[offset + i] = image_detail::scaleSample(sample, maxValue);
            }
            offset += samples;
        }
    }
    return image;
}

} // namespace rash::data
