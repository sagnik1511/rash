#pragma once

#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rash::data {

/// Read a text file one line at a time, keeping its original bytes and accepting LF or CRLF.
class TextReader {
   public:
    explicit TextReader(const std::filesystem::path& path)
        : path_(path), stream_(path, std::ios::binary) {
        if (!stream_) throw std::runtime_error("Cannot open text file: " + path_.string());
    }

    std::optional<std::string> next() {
        std::string line;
        if (!readLine(line)) return std::nullopt;
        if (!stream_.eof() && !line.empty() && line.back() == '\r') line.pop_back();
        return line;
    }

    /// Read a zero-based line. An earlier index rewinds and scans the file again.
    std::optional<std::string> read(int index) {
        if (index < 0) throw std::out_of_range("TextReader index must be nonnegative");
        const auto target = static_cast<std::size_t>(index);
        if (target < nextIndex_) reset();
        if (nextIndex_ < target) {
            std::string skipped;
            while (nextIndex_ < target) {
                if (!readLine(skipped)) return std::nullopt;
            }
        }
        return next();
    }

    void reset() {
        stream_.clear();
        stream_.seekg(0);
        if (!stream_) throw std::runtime_error("Cannot rewind text file: " + path_.string());
        nextIndex_ = 0;
    }

   private:
    bool readLine(std::string& line) {
        if (std::getline(stream_, line)) {
            ++nextIndex_;
            return true;
        }
        if (stream_.bad() || !stream_.eof()) {
            throw std::runtime_error("Cannot read text file: " + path_.string());
        }
        return false;
    }

    std::filesystem::path path_;
    std::ifstream stream_;
    std::size_t nextIndex_ = 0;
};

namespace detail {

inline bool textWhitespace(char ch) {
    return ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r' || ch == '\v' || ch == '\f';
}

}  // namespace detail

/// Collapse ASCII whitespace to single spaces and optionally lowercase ASCII letters.
inline std::string normalizeText(std::string_view input, bool lowercase = false) {
    std::string output;
    output.reserve(input.size());
    bool space = false;
    for (char ch : input) {
        if (detail::textWhitespace(ch)) {
            space = !output.empty();
        } else {
            if (space) output.push_back(' ');
            space = false;
            if (lowercase && ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch + ('a' - 'A'));
            output.push_back(ch);
        }
    }
    return output;
}

/// Split on ASCII whitespace while preserving the contents of each token.
inline std::vector<std::string> splitWords(std::string_view input) {
    std::vector<std::string> words;
    std::size_t pos = 0;
    while (pos < input.size()) {
        while (pos < input.size() && detail::textWhitespace(input[pos])) ++pos;
        const auto begin = pos;
        while (pos < input.size() && !detail::textWhitespace(input[pos])) ++pos;
        if (begin != pos) words.emplace_back(input.substr(begin, pos - begin));
    }
    return words;
}

/// Join tokens with single spaces.
inline std::string joinWords(const std::vector<std::string>& words) {
    std::string output;
    for (std::size_t index = 0; index < words.size(); ++index) {
        if (index != 0) output.push_back(' ');
        output.append(words[index]);
    }
    return output;
}

/// Truncate or pad a token sequence at its end.
inline std::vector<std::string> resizeWords(std::vector<std::string> words, std::size_t size,
                                            const std::string& padding = "<pad>") {
    words.resize(size, padding);
    return words;
}

/// Drop each token independently with the given probability.
template <class Engine>
std::vector<std::string> dropWords(std::vector<std::string> words, double probability, Engine& engine) {
    if (!(probability >= 0 && probability <= 1)) {
        throw std::invalid_argument("Word drop probability must be between 0 and 1");
    }
    if (probability == 0) return words;
    if (probability == 1) return {};
    std::bernoulli_distribution drop(probability);
    words.erase(std::remove_if(words.begin(), words.end(), [&](const std::string&) { return drop(engine); }),
                words.end());
    return words;
}

/// Swap one randomly selected adjacent token pair.
template <class Engine>
std::vector<std::string> swapAdjacentWords(std::vector<std::string> words, Engine& engine) {
    if (words.size() < 2) return words;
    std::uniform_int_distribution<std::size_t> position(0, words.size() - 2);
    const auto index = position(engine);
    std::swap(words[index], words[index + 1]);
    return words;
}

}  // namespace rash::data
