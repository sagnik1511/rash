#pragma once

#include <algorithm>
#include <array>
#include <cmath>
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

/// Sampling methods for geometric transforms.
enum class ImageInterpolation { Nearest, Bilinear, Area };

namespace image_detail {

inline void validate(const Image& image) {
    if (image.pixels.size() != sampleCount(image.height, image.width, image.channels)) {
        throw std::invalid_argument("Image pixel count does not match its CHW shape");
    }
}

inline Image allocate(int height, int width, int channels) {
    return {height, width, channels, std::vector<std::uint8_t>(sampleCount(height, width, channels))};
}

inline std::uint8_t toByte(double value) {
    return static_cast<std::uint8_t>(std::lround(std::clamp(value, 0.0, 255.0)));
}

struct SampleAxis {
    std::int64_t first;
    std::int64_t second;
    double fraction;
};

inline SampleAxis samplingAxis(double coordinate, ImageInterpolation method) {
    if (method == ImageInterpolation::Nearest) {
        const auto index = static_cast<std::int64_t>(std::floor(coordinate + 0.5));
        return {index, index, 0};
    }
    const auto first = static_cast<std::int64_t>(std::floor(coordinate));
    return {first, first + 1, coordinate - static_cast<double>(first)};
}

inline std::vector<SampleAxis> resizeCoordinates(int source, int destination,
                                                  ImageInterpolation method) {
    const double scale = static_cast<double>(source) / destination;
    std::vector<SampleAxis> coordinates;
    coordinates.reserve(destination);
    for (int index = 0; index < destination; ++index) {
        const auto point = std::clamp((index + 0.5) * scale - 0.5, 0.0, source - 1.0);
        auto axis = samplingAxis(point, method);
        axis.second = std::min(axis.second, static_cast<std::int64_t>(source - 1));
        coordinates.push_back(axis);
    }
    return coordinates;
}

template <class Read>
inline std::uint8_t sample(const SampleAxis& y, const SampleAxis& x, Read read) {
    const auto first = read(y.first, x.first);
    if (x.fraction == 0 && y.fraction == 0) return first;
    const double top = first + x.fraction * (read(y.first, x.second) - first);
    const double lowerLeft = read(y.second, x.first);
    const double bottom = lowerLeft + x.fraction * (read(y.second, x.second) - lowerLeft);
    return toByte(top + y.fraction * (bottom - top));
}

// Coordinates are scaled by the output size, so every overlap has integer endpoints.
struct AreaSpan {
    std::int64_t begin;
    std::int64_t end;
    int first;
    int stop;
    int unit;

    std::int64_t overlap(int pixel) const {
        const auto left = static_cast<std::int64_t>(pixel) * unit;
        return std::min(end, left + unit) - std::max(begin, left);
    }
};

inline AreaSpan areaSpan(int index, int source, int destination) {
    const auto first = static_cast<std::int64_t>(index) * source;
    const auto end = first + source;
    return {first, end, static_cast<int>(first / destination),
            static_cast<int>((end + destination - 1) / destination), destination};
}

inline Image resizeArea(const Image& image, int height, int width) {
    auto result = allocate(height, width, image.channels);
    const auto sourceArea = image.pixels.size() / image.channels;
    const auto targetArea = result.pixels.size() / image.channels;
    const int rows = image.height / height;
    const int columns = image.width / width;
    const auto blockArea = static_cast<std::uint64_t>(rows) * columns;
    const bool wholePixels = image.height % height == 0 && image.width % width == 0 &&
                             blockArea <= std::numeric_limits<std::uint64_t>::max() / 256;
    for (int c = 0; c < image.channels; ++c) {
        const auto* input = image.pixels.data() + c * sourceArea;
        auto* output = result.pixels.data() + c * targetArea;
        if (wholePixels) {
            for (int y = 0; y < height; ++y) {
                for (int x = 0; x < width; ++x) {
                    std::uint64_t sum = 0;
                    for (int row = 0; row < rows; ++row) {
                        const auto* start = input + static_cast<std::size_t>(y * rows + row) * image.width + x * columns;
                        for (int col = 0; col < columns; ++col) sum += start[col];
                    }
                    *output++ = static_cast<std::uint8_t>((sum + blockArea / 2) / blockArea);
                }
            }
            continue;
        }
        for (int y = 0; y < height; ++y) {
            const auto vertical = areaSpan(y, image.height, height);
            for (int x = 0; x < width; ++x) {
                const auto horizontal = areaSpan(x, image.width, width);
                double sum = 0;
                for (int row = vertical.first; row < vertical.stop; ++row) {
                    const auto* start = input + static_cast<std::size_t>(row) * image.width;
                    const auto rowWeight = static_cast<double>(vertical.overlap(row));
                    for (int col = horizontal.first; col < horizontal.stop; ++col) {
                        sum += start[col] * rowWeight * static_cast<double>(horizontal.overlap(col));
                    }
                }
                *output++ = toByte(sum / static_cast<double>(sourceArea));
            }
        }
    }
    return result;
}

}  // namespace image_detail

/// Resize using pixel-center coordinates and edge replication.
inline Image resizeImage(const Image& image, int height, int width,
                         ImageInterpolation method = ImageInterpolation::Bilinear) {
    image_detail::validate(image);
    if (height <= 0 || width <= 0) throw std::invalid_argument("Resized image dimensions must be positive");
    if (image.height == height && image.width == width) return image;
    if (method == ImageInterpolation::Area) return image_detail::resizeArea(image, height, width);
    auto result = image_detail::allocate(height, width, image.channels);
    const auto rows = image_detail::resizeCoordinates(image.height, height, method);
    const auto columns = image_detail::resizeCoordinates(image.width, width, method);
    const auto sourceArea = image.pixels.size() / image.channels;
    const auto targetArea = result.pixels.size() / image.channels;
    for (int channel = 0; channel < image.channels; ++channel) {
        const auto* source = image.pixels.data() + channel * sourceArea;
        auto* output = result.pixels.data() + channel * targetArea;
        for (const auto& y : rows) {
            const auto* top = source + static_cast<std::size_t>(y.first) * image.width;
            if (method == ImageInterpolation::Nearest) {
                for (const auto& x : columns) *output++ = top[x.first];
                continue;
            }
            const auto* bottom = source + static_cast<std::size_t>(y.second) * image.width;
            for (const auto& x : columns) {
                const double first = top[x.first];
                const double upper = first + x.fraction * (top[x.second] - first);
                const double lower = bottom[x.first] + x.fraction * (bottom[x.second] - bottom[x.first]);
                *output++ = image_detail::toByte(upper + y.fraction * (lower - upper));
            }
        }
    }
    return result;
}

/// Crop an in-bounds rectangle using zero-based row and column offsets.
inline Image cropImage(const Image& image, int top, int left, int height, int width) {
    image_detail::validate(image);
    if (top < 0 || left < 0 || height <= 0 || width <= 0 ||
        top > image.height - height || left > image.width - width) {
        throw std::out_of_range("Image crop must be a nonempty rectangle inside the image");
    }

    auto result = image_detail::allocate(height, width, image.channels);
    const auto sourceArea = image.pixels.size() / image.channels;
    const auto targetArea = result.pixels.size() / image.channels;
    for (int channel = 0; channel < image.channels; ++channel) {
        const auto* source = image.pixels.data() + channel * sourceArea;
        auto* output = result.pixels.data() + channel * targetArea;
        for (int row = 0; row < height; ++row) {
            const auto offset = static_cast<std::size_t>(top + row) * image.width + left;
            std::copy_n(source + offset, width, output + static_cast<std::size_t>(row) * width);
        }
    }
    return result;
}

/// Mirror columns, rows, or both.
inline Image flipImage(Image image, bool horizontal = true, bool vertical = false) {
    image_detail::validate(image);
    const auto area = image.pixels.size() / image.channels;
    for (int channel = 0; channel < image.channels; ++channel) {
        auto* plane = image.pixels.data() + channel * area;
        if (horizontal) {
            for (int row = 0; row < image.height; ++row) {
                auto* begin = plane + static_cast<std::size_t>(row) * image.width;
                std::reverse(begin, begin + image.width);
            }
        }
        if (vertical) {
            for (int row = 0; row < image.height / 2; ++row) {
                auto* first = plane + static_cast<std::size_t>(row) * image.width;
                auto* last = plane + static_cast<std::size_t>(image.height - 1 - row) * image.width;
                std::swap_ranges(first, first + image.width, last);
            }
        }
    }
    return image;
}

/// Rotate counterclockwise about the center. Expanded output keeps the entire image.
inline Image rotateImage(const Image& image, double degrees, bool expand = true,
                         std::uint8_t fill = 0,
                         ImageInterpolation method = ImageInterpolation::Bilinear) {
    if (method == ImageInterpolation::Area) throw std::invalid_argument("Area interpolation is only supported for resizing");
    image_detail::validate(image);
    if (!std::isfinite(degrees)) throw std::invalid_argument("Image rotation must be finite");
    const auto angle = std::remainder(degrees, 360.0);
    if (angle == 0) return image;
    constexpr double radiansPerDegree = 0.01745329251994329577;
    double sine = std::sin(angle * radiansPerDegree);
    double cosine = std::cos(angle * radiansPerDegree);
    // Exact right angles keep the computed bounds and pixel centers integral.
    if (std::abs(angle) == 90) {
        sine = std::copysign(1.0, angle);
        cosine = 0;
    } else if (std::abs(angle) == 180) {
        sine = 0;
        cosine = -1;
    }

    const double height = expand ? std::ceil(image.height * std::abs(cosine) + image.width * std::abs(sine))
                                 : image.height;
    const double width = expand ? std::ceil(image.width * std::abs(cosine) + image.height * std::abs(sine))
                                : image.width;
    if (height > (std::numeric_limits<int>::max)() || width > (std::numeric_limits<int>::max)()) {
        throw std::length_error("Expanded image dimensions exceed the index range");
    }
    auto output = image_detail::allocate(static_cast<int>(height), static_cast<int>(width), image.channels);
    const auto inputArea = image.pixels.size() / image.channels;
    const auto outputArea = output.pixels.size() / image.channels;
    const double inputX = (image.width - 1) * 0.5;
    const double inputY = (image.height - 1) * 0.5;
    const double outputX = (output.width - 1) * 0.5;
    const double outputY = (output.height - 1) * 0.5;

    for (int row = 0; row < output.height; ++row) {
        const double dy = row - outputY;
        for (int col = 0; col < output.width; ++col) {
            const double dx = col - outputX;
            const auto sx = image_detail::samplingAxis(cosine * dx - sine * dy + inputX, method);
            const auto sy = image_detail::samplingAxis(sine * dx + cosine * dy + inputY, method);
            const auto index = static_cast<std::size_t>(row) * output.width + col;
            for (int channel = 0; channel < image.channels; ++channel) {
                const auto* plane = image.pixels.data() + channel * inputArea;
                const auto read = [&](std::int64_t y, std::int64_t x) {
                    if (y < 0 || y >= image.height || x < 0 || x >= image.width) return fill;
                    return plane[static_cast<std::size_t>(y) * image.width + x];
                };
                output.pixels[channel * outputArea + index] = image_detail::sample(sy, sx, read);
            }
        }
    }
    return output;
}

/// Add brightness in byte units and scale contrast about the midpoint of the byte range.
inline Image adjustImage(Image image, double brightness, double contrast = 1.0) {
    image_detail::validate(image);
    if (!std::isfinite(brightness) || !std::isfinite(contrast) || contrast < 0) {
        throw std::invalid_argument("Image brightness and nonnegative contrast must be finite");
    }
    for (auto& pixel : image.pixels) {
        pixel = image_detail::toByte((pixel - 127.5) * contrast + 127.5 + brightness);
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
