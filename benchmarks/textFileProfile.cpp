#include "rash/data/text.hpp"
#include "rash/dataLoader.hpp"

#include <cstddef>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

class Lines final : public rash::DataLoader<std::string> {
   public:
    explicit Lines(const char* path) : DataLoader(32), reader_(path) {}

   private:
    std::optional<std::string> fetch_item(int index) override { return reader_.read(index); }
    rash::data::TextReader reader_;
};

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    const std::string_view mode = argv[1];
    std::size_t count = 0;
    std::size_t bytes = 0;
    const auto consume = [&](const std::string& line) {
        ++count;
        bytes += line.size();
    };
    if (mode == "eager") {
        std::ifstream input(argv[2], std::ios::binary);
        if (!input) throw std::runtime_error("Cannot open benchmark input");
        std::vector<std::string> lines;
        std::string line;
        while (std::getline(input, line)) lines.push_back(line);
        if (input.bad() || !input.eof()) throw std::runtime_error("Cannot read benchmark input");
        for (const auto& item : lines) consume(item);
    } else if (mode == "stream") {
        Lines input(argv[2]);
        while (auto batch = input.next()) {
            for (const auto& item : *batch) consume(item);
        }
    } else {
        return 2;
    }
    std::cout << count << " lines, " << bytes << " payload bytes\n";
}
