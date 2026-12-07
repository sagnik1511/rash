// make tests/imageFileTests.cpp
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

#ifdef RASH_ENABLE_STB_IMAGE
#define STB_IMAGE_IMPLEMENTATION
#endif

#include "rash/data/image.hpp"
#include "testSupport.hpp"

namespace {

using rash_test::expectError;
using rash_test::require;

class Fixtures {
   public:
    ~Fixtures() {
        for (const auto& file : files_) {
            std::error_code error;
            std::filesystem::remove(file, error);
        }
    }

    std::filesystem::path write(const std::filesystem::path& path,
                                std::string_view header,
                                const std::vector<std::uint8_t>& bytes = {}) {
        files_.push_back(path);
        std::ofstream output(path, std::ios::binary);
        output.write(header.data(), static_cast<std::streamsize>(header.size()));
        if (!bytes.empty()) {
            output.write(reinterpret_cast<const char*>(bytes.data()),
                         static_cast<std::streamsize>(bytes.size()));
        }
        output.close();
        require(static_cast<bool>(output), "Could not create image test fixture");
        return path;
    }

   private:
    std::vector<std::filesystem::path> files_;
};

void planarRgb(Fixtures& fixtures) {
    const auto path = fixtures.write("rash-rgb-test.ppm", "P6\n# comment\r3 2\n255\n",
                                     {10, 35, 32, 4, 5, 6, 7, 8, 9,
                                      11, 12, 13, 14, 15, 16, 17, 18, 19});
    const auto image = rash::data::readImage(path);
    require(image.height == 2 && image.width == 3 && image.channels == 3, "Incorrect PPM CHW shape");
    require(image.pixels == std::vector<std::uint8_t>{10, 4, 7, 11, 14, 17,
                                                      35, 5, 8, 12, 15, 18,
                                                      32, 6, 9, 13, 16, 19},
            "PPM pixels changed order or lost a whitespace-valued first sample");
}

void scaledGrayscale(Fixtures& fixtures) {
    const auto eightBit = fixtures.write("rash-eight-bit-test.pgm", "P5\n1 3\n100# comment\n",
                                         {0, 50, 100});
    const auto image = rash::data::readImage(eightBit);
    require(image.height == 3 && image.width == 1 && image.channels == 1, "Incorrect PGM CHW shape");
    require(image.pixels == std::vector<std::uint8_t>{0, 128, 255}, "8-bit PGM scale is incorrect");

    const auto sixteenBit = fixtures.write("rash-sixteen-bit-test.pgm", "P5\n3 1\n65535\n",
                                           {0, 0, 128, 0, 255, 255});
    require(rash::data::readImage(sixteenBit).pixels == std::vector<std::uint8_t>{0, 128, 255},
            "16-bit PGM samples did not decode and scale in big-endian order");
}

void scaledRgb(Fixtures& fixtures) {
    const auto eightBit = fixtures.write("rash-rgb-scaled-test.ppm", "P6\n2 1\n100\n",
                                         {0, 25, 50, 75, 100, 10});
    require(rash::data::readImage(eightBit).pixels == std::vector<std::uint8_t>{0, 191, 64, 255, 128, 26},
            "Scaled 8-bit RGB planes are incorrect");

    const auto sixteenBit = fixtures.write("rash-rgb-sixteen-bit-test.ppm", "P6\n2 1\n65535\n",
                                           {0, 0, 128, 0, 255, 255, 255, 255, 0, 0, 64, 0});
    require(rash::data::readImage(sixteenBit).pixels == std::vector<std::uint8_t>{0, 255, 128, 0, 255, 64},
            "Scaled 16-bit RGB planes are incorrect");
}

void rgbAcrossBlocks(Fixtures& fixtures) {
    constexpr std::size_t pixelCount = 2001 * 3;
    std::vector<std::uint8_t> interleaved;
    interleaved.reserve(pixelCount * 3);
    for (std::size_t pixel = 0; pixel < pixelCount; ++pixel) {
        for (std::size_t channel = 0; channel < 3; ++channel) {
            interleaved.push_back(static_cast<std::uint8_t>(pixel + 71 * channel));
        }
    }
    const auto path = fixtures.write("rash-rgb-blocks-test.ppm", "P6\n2001 3\n255\n", interleaved);
    const auto image = rash::data::readImage(path);
    require(image.pixels.size() == interleaved.size(), "Wrong RGB plane size");
    for (std::size_t channel = 0; channel < 3; ++channel) {
        for (std::size_t pixel = 0; pixel < pixelCount; ++pixel) {
            require(image.pixels[channel * pixelCount + pixel] == interleaved[pixel * 3 + channel],
                    "An RGB plane is discontinuous across read blocks");
        }
    }
}

void transformImages() {
    using namespace rash::data;
    const Image planes{2, 2, 2, {0, 40, 80, 120, 100, 140, 180, 220}};
    const auto center = resizeImage(planes, 1, 1);
    require(center.height == 1 && center.width == 1 && center.channels == 2 &&
                center.pixels == std::vector<std::uint8_t>{60, 160},
            "Bilinear resizing should average in each plane");
    require(resizeImage(planes, 1, 1, ImageInterpolation::Nearest).pixels ==
                std::vector<std::uint8_t>{120, 220}, "Nearest sampling chose the wrong pixels");
    const auto scaled = resizeImage(Image{1, 2, 1, {0, 100}}, 1, 4);
    require(scaled.pixels == std::vector<std::uint8_t>{0, 25, 75, 100},
            "Resizing should sample pixel centers and replicate edges");
    require(flipImage(planes).pixels == std::vector<std::uint8_t>{40, 0, 120, 80, 140, 100, 220, 180},
            "Wrong horizontal flip");
    require(flipImage(planes, false, true).pixels ==
                std::vector<std::uint8_t>{80, 120, 0, 40, 180, 220, 100, 140},
            "Wrong vertical flip");
    require(cropImage(planes, 1, 0, 1, 2).pixels == std::vector<std::uint8_t>{80, 120, 180, 220},
            "Crop should keep the channel planes separate");

    const Image rectangle{2, 3, 1, {1, 2, 3, 4, 5, 6}};
    const auto rotated = rotateImage(rectangle, 90.0);
    require(rotated.width == 2 && rotated.height == 3 &&
                rotated.pixels == std::vector<std::uint8_t>{3, 6, 2, 5, 1, 4},
            "A quarter turn should rotate counterclockwise and swap dimensions");
    require(rotateImage(rectangle, -90.0).pixels == std::vector<std::uint8_t>{4, 1, 5, 2, 6, 3},
            "A negative rotation should turn clockwise");
    const Image uniform{3, 3, 1, std::vector<std::uint8_t>(9, 200)};
    const auto angled = rotateImage(uniform, 45.0, true, 8, ImageInterpolation::Nearest);
    require(angled.width == 5 && angled.height == 5 && angled.pixels.front() == 8 &&
                angled.pixels[12] == 200, "Expanded rotation should preserve the center and fill corners");
    const auto fixed = rotateImage(rectangle, 45.0, false);
    require(fixed.height == 2 && fixed.width == 3, "Fixed rotation canvas changed size");
    require(adjustImage(planes, 100).pixels.back() == 255, "Brightness should clamp at 255");
    require(adjustImage(planes, 0, 0).pixels == std::vector<std::uint8_t>(8, 128),
            "Zero contrast should produce midpoint pixels");
    expectError<std::invalid_argument>([&] { resizeImage(planes, 0, 1); }, "Accepted zero resize dimension");
    expectError<std::out_of_range>([&] { cropImage(planes, 1, 1, 2, 2); }, "Accepted crop outside canvas");
    expectError<std::invalid_argument>(
        [&] { rotateImage(planes, std::numeric_limits<double>::infinity()); }, "Accepted infinite angle");
}

void invalidFiles(Fixtures& fixtures) {
    const auto empty = fixtures.write("rash-empty-test.pgm", "");
    const auto ascii = fixtures.write("rash-ascii-test.pgm", "P2\n1 1\n255\n0");
    const auto zero = fixtures.write("rash-zero-size-test.pgm", "P5\n0 1\n255\n");
    const auto truncated = fixtures.write("rash-truncated-test.ppm", "P6\n20000 20000\n255\n", {0, 1});
    const auto outOfRange = fixtures.write("rash-out-of-range-test.pgm", "P5\n1 1\n20\n", {21});
    for (const auto& path : {empty, ascii, zero, truncated, outOfRange}) {
        expectError<std::runtime_error>([&] { rash::data::readImage(path); }, "Invalid image was accepted");
    }
    expectError<std::runtime_error>([] { rash::data::readImage("rash-file-that-does-not-exist.pgm"); },
                                    "Missing image was accepted");
}

#ifdef RASH_ENABLE_STB_IMAGE
void pngFile(Fixtures& fixtures) {
    const auto path = fixtures.write("rash-solid-rgb-test.png", "",
        {// PNG with RGB pixels (10, 30, 50) and (20, 40, 60).
          137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82,
          0, 0, 0, 2, 0, 0, 0, 1, 8, 2, 0, 0, 0, 123, 64, 232,
          221, 0, 0, 0, 15, 73, 68, 65, 84, 120, 156, 99, 224, 146, 51, 18,
          209, 176, 1, 0, 2, 105, 0, 211, 144, 97, 158, 204, 0, 0, 0, 0,
          73, 69, 78, 68, 174, 66, 96, 130});
    const auto image = rash::data::readStbImage(path);
    require(image.height == 1 && image.width == 2 && image.channels == 3, "Incorrect PNG CHW shape");
    require(image.pixels == std::vector<std::uint8_t>{10, 20, 30, 40, 50, 60}, "Incorrect PNG plane order");

    const auto rgba = rash::data::readStbImage(path, 4);
    require(rgba.channels == 4 && rgba.pixels == std::vector<std::uint8_t>{10, 20, 30, 40, 50, 60, 255, 255},
            "PNG channel conversion did not append an opaque alpha plane");
    const auto gray = rash::data::readStbImage(path, 1);
    const auto grayAlpha = rash::data::readStbImage(path, 2);
    require(gray.channels == 1 && gray.pixels.size() == 2 && grayAlpha.channels == 2,
            "Wrong PNG grayscale channel count");
    require(grayAlpha.pixels == std::vector<std::uint8_t>{gray.pixels[0], gray.pixels[1], 255, 255},
            "PNG grayscale and alpha planes are incorrect");
    expectError<std::invalid_argument>([&] { rash::data::readStbImage(path, 5); },
                                      "Invalid requested channel count was accepted");
    const auto corrupt = fixtures.write("rash-corrupt-image-test.png", "not an image");
    expectError<std::runtime_error>([&] { rash::data::readStbImage(corrupt); }, "Corrupt PNG was accepted");
}
#endif

} // namespace

namespace {

void areaResize() {
    using rash::data::Image;
    using rash::data::ImageInterpolation;
    using rash::data::resizeImage;
    const auto area = ImageInterpolation::Area;
    const Image blocks{4, 4, 2, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
                                30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45}};
    const auto reduced = resizeImage(blocks, 2, 2, area);
    require(reduced.height == 2 && reduced.width == 2 && reduced.channels == 2 &&
                reduced.pixels == std::vector<std::uint8_t>{3, 5, 11, 13, 33, 35, 41, 43},
            "Area resize changed plane order or rounded block means incorrectly");
    require(resizeImage(Image{1, 3, 1, {0, 90, 180}}, 1, 2, area).pixels ==
                std::vector<std::uint8_t>{30, 150}, "Area resize missed fractional pixel coverage");
    require(resizeImage(Image{1, 2, 1, {0, 90}}, 1, 3, area).pixels ==
                std::vector<std::uint8_t>{0, 45, 90}, "Area upsampling missed fractional pixel coverage");
    require(resizeImage(Image{2, 3, 1, {0, 90, 180, 60, 150, 240}}, 1, 2, area).pixels ==
                std::vector<std::uint8_t>{60, 180}, "Area resize weights did not combine across both axes");
    expectError<std::invalid_argument>([&] { rash::data::rotateImage(blocks, 45.0, true, 0, area); },
                                       "Rotation accepted resize-only area interpolation");
}

}  // namespace

int main() {
    try {
        areaResize();
        Fixtures fixtures;
        planarRgb(fixtures);
        scaledGrayscale(fixtures);
        scaledRgb(fixtures);
        rgbAcrossBlocks(fixtures);
        invalidFiles(fixtures);
        transformImages();
#ifdef RASH_ENABLE_STB_IMAGE
        pngFile(fixtures);
#endif
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
