#pragma once

#include <cstddef>
#include <filesystem>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>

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
        if (!std::getline(stream_, line)) {
            if (stream_.bad() || !stream_.eof()) {
                throw std::runtime_error("Cannot read text file: " + path_.string());
            }
            return std::nullopt;
        }
        if (!stream_.eof() && !line.empty() && line.back() == '\r') line.pop_back();
        ++nextIndex_;
        return line;
    }

    /// Read a zero-based line. An earlier index rewinds and scans the file again.
    std::optional<std::string> read(int index) {
        if (index < 0) throw std::out_of_range("TextReader index must be nonnegative");
        const auto target = static_cast<std::size_t>(index);
        if (target < nextIndex_) reset();
        while (nextIndex_ < target) {
            if (!next()) return std::nullopt;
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
    std::filesystem::path path_;
    std::ifstream stream_;
    std::size_t nextIndex_ = 0;
};

}  // namespace rash::data
