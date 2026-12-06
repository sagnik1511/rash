#include "rash/data/text.hpp"
#include "rash/dataLoader.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

class Fixture {
   public:
    explicit Fixture(std::filesystem::path path) : path(path) {
        std::ofstream output(path, std::ios::binary);
        output << "first\r\n\nUTF-8 \xc3\xa9\nlast\r";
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

}  // namespace

int main() {
    try {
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
