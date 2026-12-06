#include "rash/data/audio.hpp"
#include "rash/data/image.hpp"
#include "rash/data/text.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <ostream>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace rash::data;

std::ofstream openFile(const std::filesystem::path& path) {
    std::ofstream file(path);
    if (!file) throw std::runtime_error("Could not open " + path.string());
    return file;
}

std::string escape(std::string_view input) {
    std::string result;
    for (char ch : input) {
        if (ch == '&') result += "&amp;";
        else if (ch == '<') result += "&lt;";
        else if (ch == '>') result += "&gt;";
        else result.push_back(ch);
    }
    return result;
}

void beginSvg(std::ostream& out, int width, int height, std::string_view title) {
    out << "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"" << width
        << "\" height=\"" << height << "\" viewBox=\"0 0 " << width << ' ' << height << "\">\n"
        << "<title>" << escape(title) << "</title>\n"
        << "<style>text{font-family:system-ui,sans-serif;fill:#182437}"
        << ".heading{font-size:18px;font-weight:650}.detail{font-size:14px;fill:#465771}"
        << ".token{font-size:17px}</style>\n"
        << "<rect width=\"100%\" height=\"100%\" fill=\"#f1f5fb\"/>\n";
}

void rect(std::ostream& out, int x, int y, int width, int height, std::string_view fill, int radius = 0) {
    out << "<rect x=\"" << x << "\" y=\"" << y << "\" width=\"" << width
        << "\" height=\"" << height << "\" rx=\"" << radius << "\" fill=\"" << fill << "\"/>\n";
}

void label(std::ostream& out, int x, int y, std::string_view style, std::string_view value) {
    out << "<text x=\"" << x << "\" y=\"" << y << "\" class=\"" << style
        << "\" text-anchor=\"middle\">" << escape(value) << "</text>\n";
}

Image arrowImage() {
    Image image{9, 12, 3, std::vector<std::uint8_t>(9 * 12 * 3)};
    const auto area = static_cast<std::size_t>(image.height) * image.width;
    for (int row = 0; row < image.height; ++row) {
        for (int col = 0; col < image.width; ++col) {
            const auto offset = static_cast<std::size_t>(row) * image.width + col;
            std::array<int, 3> rgb{32 + 4 * col, 53 + 4 * row, 85 + 2 * col};
            if ((col >= 2 && col <= 7 && row >= 3 && row <= 5) ||
                (col >= 7 && col <= 10 && std::abs(row - 4) <= 10 - col)) {
                rgb = {245, 135 + 8 * row, 65 + 3 * col};
            }
            if (col >= 1 && col <= 2 && row >= 1 && row <= 2) rgb = {81, 205, 217};
            for (std::size_t channel = 0; channel < rgb.size(); ++channel) {
                image.pixels[channel * area + offset] = static_cast<std::uint8_t>(rgb[channel]);
            }
        }
    }
    return image;
}

void imagePanel(std::ostream& out, int index, std::string_view title, std::string_view details,
                const Image& image) {
    constexpr int width = 233;
    const int x = 14 + (index % 3) * 247;
    const int y = 14 + (index / 3) * 194;
    const int scale = std::min(188 / image.width, 111 / image.height);
    const int left = x + (width - scale * image.width) / 2;
    const int top = y + 44 + (111 - scale * image.height) / 2;
    const auto area = static_cast<std::size_t>(image.height) * image.width;
    rect(out, x, y, width, 180, "#ffffff", 12);
    label(out, x + width / 2, y + 28, "heading", title);
    rect(out, left, top, image.width * scale, image.height * scale, "#252d3c", 1);
    for (int row = 0; row < image.height; ++row) {
        for (int col = 0; col < image.width; ++col) {
            const auto i = static_cast<std::size_t>(row) * image.width + col;
            const auto rgb = "rgb(" + std::to_string(image.pixels[i]) + "," +
                             std::to_string(image.pixels[area + i]) + "," +
                             std::to_string(image.pixels[2 * area + i]) + ")";
            rect(out, left + col * scale, top + row * scale, scale, scale, rgb);
        }
    }
    label(out, x + width / 2, y + 169, "detail", details);
}

void imageFigure() {
    auto out = openFile("docs/diagrams/augment-image.svg");
    const auto image = arrowImage();
    beginSvg(out, 755, 596, "Image transformations applied to a channel-first RGB arrow");
    imagePanel(out, 0, "Original", "9 × 12 pixels", image);
    imagePanel(out, 1, "Nearest resize", "5 × 7 pixels", resizeImage(image, 5, 7, ImageInterpolation::Nearest));
    imagePanel(out, 2, "Bilinear resize", "5 × 7 pixels", resizeImage(image, 5, 7));
    imagePanel(out, 3, "Crop", "Top 2, left 4, size 5 × 6", cropImage(image, 2, 4, 5, 6));
    imagePanel(out, 4, "Horizontal flip", "Mirror columns", flipImage(image));
    imagePanel(out, 5, "Vertical flip", "Mirror rows", flipImage(image, false, true));
    const auto expanded = rotateImage(image, 28, true, 18);
    const auto bounds = "Expand to " + std::to_string(expanded.height) + " × " + std::to_string(expanded.width);
    imagePanel(out, 6, "Rotate +28°", bounds + ", fill 18", expanded);
    imagePanel(out, 7, "Rotate +28°", "Keep 9 × 12, fill 18", rotateImage(image, 28, false, 18));
    imagePanel(out, 8, "Brightness and contrast", "+28 brightness, 0.7 contrast", adjustImage(image, 28, 0.7));
    out << "</svg>\n";
}

void tokenPanel(std::ostream& out, int x, int y, std::string_view title, std::string_view details,
                const std::vector<std::string>& words, bool highlightPadding = false) {
    constexpr int width = 351;
    constexpr int tokenWidth = 59;
    constexpr int step = 65;
    rect(out, x, y, width, 110, "#ffffff", 12);
    label(out, x + width / 2, y + 27, "heading", title);
    const int start = x + (width - static_cast<int>(words.size()) * step + step - tokenWidth) / 2;
    for (std::size_t index = 0; index < words.size(); ++index) {
        const int left = start + static_cast<int>(index) * step;
        const bool padded = highlightPadding && words[index] == "<pad>";
        rect(out, left, y + 39, tokenWidth, 32, padded ? "#ffe8ba" : "#e1edff", 6);
        label(out, left + tokenWidth / 2, y + 61, "token", words[index]);
    }
    label(out, x + width / 2, y + 93, "detail", details);
}

void textFigure() {
    auto out = openFile("docs/diagrams/augment-text.svg");
    const auto words = splitWords(normalizeText("  SMALL\t bright   orange ARROW  ", true));
    std::mt19937 dropEngine(17), swapEngine(42);
    beginSvg(out, 740, 429, "Text cleanup, random token changes, truncation, and padding");
    rect(out, 14, 14, 351, 110, "#ffffff", 12);
    label(out, 189, 41, "heading", "Raw text");
    label(out, 189, 75, "token", "SMALL ⇥ bright ··· orange ARROW");
    label(out, 189, 107, "detail", "Tabs, repeated spaces, and mixed case");
    tokenPanel(out, 375, 14, "Normalize and split", "Collapse whitespace and lowercase ASCII", words);
    label(out, 370, 155, "detail", "Each operation below starts from the four normalized tokens.");
    tokenPanel(out, 14, 171, "Drop words", "One outcome · p = 0.35 per token", dropWords(words, 0.35, dropEngine));
    tokenPanel(out, 375, 171, "Swap adjacent words", "One randomly selected pair", swapAdjacentWords(words, swapEngine));
    tokenPanel(out, 14, 295, "Truncate to 3", "Keep the first three tokens", resizeWords(words, 3));
    tokenPanel(out, 375, 295, "Pad to 5", "Append a padding token", resizeWords(words, 5), true);
    out << "</svg>\n";
}

void writeMonoWaveform(const std::filesystem::path& path, const Audio& audio) {
    auto file = openFile(path);
    for (std::size_t frame = 0; frame < audio.frames; ++frame) {
        file << 1000.0 * frame / audio.sampleRate << ' ' << audio.samples[frame] << '\n';
    }
}

void audioData() {
    const std::filesystem::path directory = "build/augmentation";
    std::filesystem::create_directories(directory);
    Audio clip{8000, 3200, 1, std::vector<double>(3200)};
    constexpr double pi = 3.14159265358979323846;
    for (std::size_t frame = 0; frame < clip.frames; ++frame) {
        const double time = static_cast<double>(frame) / clip.sampleRate;
        if (time < 0.04 || time >= 0.30) continue;
        const auto envelope = std::sin(pi * (time - 0.04) / 0.26);
        clip.samples[frame] = 0.8 * envelope * std::sin(2 * pi * 16 * time);
    }
    std::mt19937 noiseEngine(42);
    writeMonoWaveform(directory / "original.dat", clip);
    writeMonoWaveform(directory / "crop-pad.dat", padAudio(cropAudio(clip, 640, 1440), clip.frames));
    writeMonoWaveform(directory / "shift.dat", shiftAudio(clip, 480));
    writeMonoWaveform(directory / "resample.dat", resampleAudio(clip, 4000));
    writeMonoWaveform(directory / "gain.dat", gainAudio(clip, 0.5));
    writeMonoWaveform(directory / "noise.dat", addAudioNoise(clip, 0.08, noiseEngine));
}

}  // namespace

int main() {
    imageFigure();
    textFigure();
    audioData();
}
