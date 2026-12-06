#pragma once

#include <algorithm>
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
    using Columns = std::vector<std::size_t>;

    /// Optional zero-based columns select fields from the header and each returned record.
    explicit CsvReader(const std::filesystem::path& path, char delimiter = ',', bool hasHeader = false,
                       std::optional<Columns> columns = std::nullopt)
        : path_(path), delimiter_(checkedDelimiter(delimiter)), stream_(path_, std::ios::binary) {
        if (!stream_) fail("Could not open CSV file");
        if (columns) {
            auto& selection = selection_.emplace();
            selection.reserve(columns->size());
            for (std::size_t i = 0; i < columns->size(); ++i) {
                selection.emplace_back((*columns)[i], i);
            }
            std::sort(selection.begin(), selection.end());
        }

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
        if (atEnd_) return std::nullopt;
        try {
            while (nextIndex_ < index) {
                if (!scanRecord([](auto) {}, [] {})) {
                    atEnd_ = true;
                    return std::nullopt;
                }
                ++nextIndex_;
            }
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
        if (selection_) return parseSelectedRecord();
        Row row;
        row.reserve(previousColumnCount_);
        std::string field;
        if (!scanRecord(
                [&](auto bytes) { field += bytes; },
                [&] {
                    row.emplace_back(std::move(field));
                    field.clear();
                })) return std::nullopt;
        // Reuse the previous width as a hint without reserving a large ragged row's capacity.
        previousColumnCount_ = std::min(row.size(), std::size_t{256});
        return row;
    }

    std::optional<Row> parseSelectedRecord() {
        const auto& selection = *selection_;
        Row row(selection.size());
        std::size_t column = 0;
        std::size_t selected = 0;
        const auto selectedField = [&]() -> std::string* {
            if (selected == selection.size() || selection[selected].first != column) return nullptr;
            return &row[selection[selected].second];
        };
        auto* field = selectedField();
        if (!scanRecord(
                [&](auto bytes) {
                    if (field) *field += bytes;
                },
                [&] {
                    if (field) {
                        while (++selected < selection.size() && selection[selected].first == column) {
                            row[selection[selected].second] = *field;
                        }
                    }
                    ++column;
                    field = selectedField();
                })) return std::nullopt;
        if (selected < selection.size()) fail("Selected CSV column is missing");
        return row;
    }

    // Run the same quote and delimiter state machine whether or not a caller needs the fields.
    template <class Append, class FinishField>
    bool scanRecord(Append append, FinishField finishField) {
        auto state = FieldState::start;
        while (std::getline(stream_, line_)) {
            const bool hasLineBreak = !stream_.eof();
            std::string_view line(line_);
            const bool hasCarriageReturn = hasLineBreak && !line.empty() && line.back() == '\r';
            if (hasCarriageReturn) line.remove_suffix(1);

            std::size_t offset = 0;
            while (offset < line.size()) {
                const char byte = line[offset];
                if (state == FieldState::quoted) {
                    const auto quote = line.find('"', offset);
                    append(line.substr(offset, quote == std::string_view::npos ? quote : quote - offset));
                    if (quote == std::string_view::npos) break;
                    offset = quote + 1;
                    state = FieldState::afterQuote;
                } else if (state == FieldState::afterQuote && byte == '"') {
                    append('"');
                    ++offset;
                    state = FieldState::quoted;
                } else if (byte == delimiter_) {
                    finishField();
                    ++offset;
                    state = FieldState::start;
                } else if (state == FieldState::afterQuote) {
                    fail("Unexpected character after quoted CSV field");
                } else if (byte == '"') {
                    if (state != FieldState::start) fail("Unexpected quote in unquoted CSV field");
                    ++offset;
                    state = FieldState::quoted;
                } else {
                    const auto start = offset++;
                    while (offset < line.size() && line[offset] != delimiter_ && line[offset] != '"') {
                        ++offset;
                    }
                    if (offset == start + 1) {
                        append(byte);
                    } else {
                        append(line.substr(start, offset - start));
                    }
                    state = FieldState::plain;
                }
            }

            if (state != FieldState::quoted) {
                finishField();
                return true;
            }
            if (hasLineBreak) append(std::string_view(hasCarriageReturn ? "\r\n" : "\n"));
        }

        if (stream_.bad() || !stream_.eof()) fail("Could not read CSV file");
        if (state == FieldState::quoted) fail("Unclosed quoted CSV field");
        return false;
    }

    std::filesystem::path path_;
    char delimiter_;
    std::ifstream stream_;
    std::optional<std::vector<std::pair<std::size_t, std::size_t>>> selection_;
    std::optional<Row> header_;
    std::streampos dataStart_;
    std::string line_;
    std::size_t nextIndex_ = 0;
    std::size_t previousColumnCount_ = 0;
    bool atEnd_ = false;
    bool needsRewind_ = false;
};

}  // namespace rash::data
