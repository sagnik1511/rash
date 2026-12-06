#include "rash/data/text.hpp"
#include "rash/dataLoader.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

class Fixture {
   public:
    explicit Fixture(std::filesystem::path path, const std::string& contents = "first\r\n\nUTF-8 \xc3\xa9\nlast\r")
        : path(path) {
        std::ofstream output(path, std::ios::binary);
        output << contents;
        output.close();
        check(static_cast<bool>(output), "Could not write text fixture");
    }

    ~Fixture() {
        std::error_code error;
        std::filesystem::remove(path, error);
    }

    std::filesystem::path path;
};

class Lines final : public rash::DataLoader<std::string> {
   public:
    explicit Lines(const std::filesystem::path& path) : DataLoader(3), reader_(path) {}

   protected:
    std::optional<std::string> fetch_item(int index) override { return reader_.read(index); }

   private:
    rash::data::TextReader reader_;
};

void sparseTextReads() {
    const auto longLine = std::string(128 * 1024, 'x');
    const Fixture file("rash-text-sparse-test.txt", longLine + "\r\n\nsecond\r\n" + longLine + "\nlast\r");
    rash::data::TextReader reader(file.path);
    check(reader.read(2) == "second", "Indexed skip lost a blank line following a long CRLF line");
    check(reader.read(4) == "last\r", "Sparse read changed an unterminated line");
    check(!reader.read(8) && !reader.next(), "Sparse read did not stay exhausted");
    check(reader.read(1) == "", "Rewind and skip lost a blank line");
    check(reader.next() == "second", "Sequential read did not follow sparse access");
    check(reader.read(0) == longLine, "Rewind changed the original bytes");
}

void transformText() {
    using namespace rash::data;
    const std::string raw = " \tUTF-8\r\n\xc3\xa9   SAMPLE  ";
    const auto normalized = normalizeText(raw, true);
    check(normalized == "utf-8 \xc3\xa9 sample", "Normalize ASCII spaces and case without changing UTF-8");
    const auto words = splitWords(raw);
    check(words == std::vector<std::string>{"UTF-8", "\xc3\xa9", "SAMPLE"}, "Incorrect word splitting");
    check(splitWords(" \t").empty() && normalizeText(" \t").empty(), "Whitespace-only text should be empty");
    check(joinWords(words) == "UTF-8 \xc3\xa9 SAMPLE", "Wrong joined text");
    check(resizeWords(words, 2) == std::vector<std::string>{"UTF-8", "\xc3\xa9"}, "Wrong truncated tokens");
    check(resizeWords(words, 4, "0").back() == "0", "Wrong padding token");
    std::mt19937 first(77), second(77);
    check(dropWords(words, 0, first) == words && first == second, "Zero probability should preserve text and RNG");
    check(dropWords(words, 1, first).empty(), "All tokens should be dropped");
    check(dropWords(words, 0.5, first) == dropWords(words, 0.5, second), "Seeded word dropping differed");
    check(swapAdjacentWords({"one", "two"}, first) == std::vector<std::string>{"two", "one"}, "Wrong adjacent swap");
    bool rejected = false;
    try {
        dropWords(words, std::numeric_limits<double>::quiet_NaN(), first);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "Invalid word drop probability accepted");
}

}  // namespace

int main() {
    try {
        transformText();
        sparseTextReads();
        const Fixture file("rash-text-reader-test.txt");
        rash::data::TextReader reader(file.path);
        check(reader.next() == "first", "CRLF line");
        check(reader.next() == "", "Blank line");
        check(reader.read(3) == "last\r", "Unterminated line with trailing CR");
        check(!reader.read(900) && !reader.next(), "EOF");
        check(reader.read(2) == "UTF-8 \xc3\xa9", "Earlier index and UTF-8 bytes");
        reader.reset();
        check(reader.next() == "first", "Explicit rewind");
        bool threw = false;
        try {
            reader.read(-1);
        } catch (const std::out_of_range&) {
            threw = true;
        }
        check(threw, "Negative index");

        Lines loader(file.path);
        const auto first = loader.next();
        check(first && *first == std::vector<std::string>{"first", "", "UTF-8 \xc3\xa9"}, "First text batch");
        const auto tail = loader.next();
        check(tail && *tail == std::vector<std::string>{"last\r"}, "Final partial batch");
        check(!loader.next(), "Loader EOF");
        loader.reset();
        loader.setBatchSize(1);
        check(loader.next() == std::vector<std::string>{"first"}, "Loader epoch rewind");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
