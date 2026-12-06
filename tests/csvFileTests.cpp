// make tests/csvFileTests.cpp
#include <filesystem>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <vector>

#include "../rash/data/csv.hpp"
#include "../rash/dataLoader.hpp"
#include "testSupport.hpp"

namespace {

using rash::data::CsvReader;
using Row = CsvReader::Row;
using rash_test::expectError;
using rash_test::require;

class Fixture {
   public:
    explicit Fixture(std::string_view contents) {
        std::ofstream file(path, std::ios::binary);
        file.write(contents.data(), static_cast<std::streamsize>(contents.size()));
        file.close();
        require(static_cast<bool>(file), "Could not write CSV fixture");
    }

    ~Fixture() {
        std::error_code error;
        std::filesystem::remove(path, error);
    }

    const std::filesystem::path path = "rash-csv-fixture.csv";
};

void parsesQuotedRecords() {
    const Fixture file("\xEF\xBB\xBFid,note,value\r\n"
                       "1,\"first, item\",\r\n"
                       "2,\"said \"\"hi\"\"\r\nagain\nnow\",7\r\n"
                       "\r\n"
                       "3,\"\",4");
    CsvReader csv(file.path, ',', true);
    require(csv.header() == Row{"id", "note", "value"}, "Incorrect CSV header or UTF-8 BOM");
    require(csv.next() == Row{"1", "first, item", ""}, "Incorrect quoted comma or trailing empty field");
    require(csv.next() == Row{"2", "said \"hi\"\r\nagain\nnow", "7"}, "Incorrect quote or multiline field");
    require(csv.next() == Row{""}, "Blank line was not a single empty field");
    require(csv.next() == Row{"3", "", "4"}, "Incorrect quoted empty field or unterminated final line");
    require(!csv.next() && !csv.next(), "Reader did not stay exhausted");
    csv.reset();
    require(csv.next() == Row{"1", "first, item", ""}, "Reset failed to skip the header");
}

void indexedReads() {
    const Fixture file("3\tcat\n4\tdog\n5\tbird\n");
    CsvReader csv(file.path, '\t');
    require(!csv.header(), "Reader interpreted data as a header");
    require(csv.read(1) == Row{"4", "dog"}, "Forward indexed access returned the wrong record");
    require(csv.next() == Row{"5", "bird"}, "Sequential access did not follow indexed access");
    require(!csv.read(22), "Out-of-range index returned a record");
    require(csv.read(0) == Row{"3", "cat"}, "Backward indexed access returned the wrong record");
    expectError<std::invalid_argument>([&] { csv.read(-1); }, "Reader accepted a negative index");
}

void emptyAndHeaderOnly() {
    {
        const Fixture file("");
        CsvReader empty(file.path, ',', true);
        require(!empty.header() && !empty.next(), "Empty CSV produced a row");
        empty.reset();
        require(!empty.next(), "Reset added a record to empty CSV");
    }
    const Fixture file("a,b");
    CsvReader headerOnly(file.path, ',', true);
    require(headerOnly.header() == Row{"a", "b"} && !headerOnly.next(), "Wrong behavior for header-only CSV");
    headerOnly.reset();
    require(!headerOnly.next(), "Reset returned the header as data");
}

void rejectsMalformedInput() {
    for (const auto invalid : {"\"unclosed", "\"closed\"tail,2", "mid\"quote,2"}) {
        const Fixture file(invalid);
        CsvReader csv(file.path);
        expectError<std::runtime_error>([&] { csv.next(); }, "Malformed CSV was treated as data or EOF");
        expectError<std::runtime_error>([&] { csv.next(); }, "Retry silently skipped a malformed record");
    }
    expectError<std::runtime_error>([] { CsvReader missing("rash-csv-missing.csv"); }, "Missing CSV was accepted");
    const Fixture file("");
    expectError<std::invalid_argument>([&] { CsvReader csv(file.path, '\n'); }, "Reader accepted a newline delimiter");
}

class CsvLoader : public rash::DataLoader<Row> {
   public:
    explicit CsvLoader(const std::filesystem::path& path) : DataLoader(2), csv_(path, ',', true) {}

    bool simulateFailure = true;

   private:
    std::optional<Row> fetch_item(int index) override {
        auto row = csv_.read(index);
        if (simulateFailure && index == 1) throw std::runtime_error("Could not transform sample");
        return row;
    }

    CsvReader csv_;
};

void batchesFromFile() {
    const Fixture file("name,count\ncat,12\ndog,9\nbird,8\n");
    CsvLoader loader(file.path);
    expectError<std::runtime_error>([&] { loader.next(); }, "Transform failure was treated as EOF");
    loader.simulateFailure = false;
    const std::vector<Row> firstBatch{{"cat", "12"}, {"dog", "9"}};
    require(loader.next() == firstBatch, "Retried batch missed rows or included the header");
    require(loader.next() == std::vector<Row>{{"bird", "8"}}, "Lost the final partial batch");
    require(!loader.next(), "Reader did not stop at EOF");
    loader.reset();
    require(loader.next() == firstBatch, "Loader did not rewind the CSV reader by index");
}

}  // namespace

int main() {
    return rash_test::runCases({
        {"parse quoted CSV records", parsesQuotedRecords},
        {"indexed CSV reads", indexedReads},
        {"empty and header-only CSV", emptyAndHeaderOnly},
        {"malformed CSV", rejectsMalformedInput},
        {"CSV DataLoader batches", batchesFromFile},
    });
}
