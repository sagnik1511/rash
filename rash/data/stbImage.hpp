#pragma once

#include "image.hpp"

#include <cstdio>
#include <memory>

#include <stb_image.h>

namespace rash::data {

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

} // namespace rash::data
