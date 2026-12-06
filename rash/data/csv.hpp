#pragma once

#include <cstddef>
#include <filesystem>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rash::data {

class CsvReader {
   public:
    using Row = std::vector<std::string>;

    explicit CsvReader(const std::filesystem::path& path, char delimiter = ',', bool hasHeader = false)
        : path_(path), delimiter_(checkedDelimiter(delimiter)), stream_(path_, std::ios::binary) {
        if (!stream_) fail("Could not open CSV file");

        char prefix[3]{};
        stream_.read(prefix, sizeof(prefix));
        if (stream_.bad()) fail("Could not read CSV file");
        if (stream_.gcount() != 3 || std::string_view(prefix, sizeof(prefix)) != "\xEF\xBB\xBF") {
            seek(0);
        }

        if (hasHeader) header_ = parseRecord();
        if (stream_.eof()) stream_.clear();
        dataStart_ = stream_.tellg();
        if (dataStart_ == std::streampos(-1)) fail("Could not locate CSV data");
    }

    const std::optional<Row>& header() const noexcept { return header_; }

    std::optional<Row> next() { return readAt(nextIndex_); }

    /// Read a zero-based data record. Backward access rewinds and scans the file.
    std::optional<Row> read(int index) {
        if (index < 0) throw std::invalid_argument("CSV row index must be nonnegative");
        return readAt(static_cast<std::size_t>(index));
    }

    void reset() {
        seek(dataStart_);
        nextIndex_ = 0;
        atEnd_ = false;
        needsRewind_ = false;
    }

   private:
    enum class FieldState { start, plain, quoted, afterQuote };

    static char checkedDelimiter(char delimiter) {
        if (delimiter == '"' || delimiter == '\n' || delimiter == '\r' || delimiter == '\0') {
            throw std::invalid_argument("Invalid CSV delimiter");
        }
        return delimiter;
    }

    [[noreturn]] void fail(const char* reason) const {
        throw std::runtime_error(std::string(reason) + ": " + path_.string());
    }

    void seek(std::streampos position) {
        stream_.clear();
        stream_.seekg(position);
        if (!stream_) fail("Could not seek in CSV file");
    }

    std::optional<Row> readAt(std::size_t index) {
        if (needsRewind_ || index < nextIndex_) reset();
        while (nextIndex_ < index) {
            if (!advance()) return std::nullopt;
        }
        return advance();
    }

    std::optional<Row> advance() {
        if (atEnd_) return std::nullopt;
        try {
            auto row = parseRecord();
            if (row) {
                ++nextIndex_;
            } else {
                atEnd_ = true;
            }
            return row;
        } catch (...) {
            // A partial parse may have consumed input at the unchanged logical index.
            needsRewind_ = true;
            throw;
        }
    }

    std::optional<Row> parseRecord() {
        Row row;
        std::string field;
        auto state = FieldState::start;
        while (std::getline(stream_, line_)) {
            const bool hasLineBreak = !stream_.eof();
            std::string_view line(line_);
            const bool hasCarriageReturn = hasLineBreak && !line.empty() && line.back() == '\r';
            if (hasCarriageReturn) line.remove_suffix(1);

            for (const char byte : line) {
                if (state == FieldState::quoted) {
                    if (byte == '"') {
                        state = FieldState::afterQuote;
                    } else {
                        field.push_back(byte);
                    }
                } else if (state == FieldState::afterQuote && byte == '"') {
                    field.push_back('"');
                    state = FieldState::quoted;
                } else if (byte == delimiter_) {
                    row.emplace_back(std::move(field));
                    field.clear();
                    state = FieldState::start;
                } else if (state == FieldState::afterQuote) {
                    fail("Unexpected character after quoted CSV field");
                } else if (byte == '"') {
                    if (state != FieldState::start) fail("Unexpected quote in unquoted CSV field");
                    state = FieldState::quoted;
                } else {
                    field.push_back(byte);
                    state = FieldState::plain;
                }
            }

            if (state != FieldState::quoted) {
                row.emplace_back(std::move(field));
                return row;
            }
            if (hasLineBreak) {
                if (hasCarriageReturn) field.push_back('\r');
                field.push_back('\n');
            }
        }

        if (stream_.bad() || !stream_.eof()) fail("Could not read CSV file");
        if (state == FieldState::quoted) fail("Unclosed quoted CSV field");
        return std::nullopt;
    }

    std::filesystem::path path_;
    char delimiter_;
    std::ifstream stream_;
    std::optional<Row> header_;
    std::streampos dataStart_;
    std::string line_;
    std::size_t nextIndex_ = 0;
    bool atEnd_ = false;
    bool needsRewind_ = false;
};

}  // namespace rash::data
