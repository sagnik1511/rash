#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <arrow/api.h>
#include <arrow/io/file.h>
#include <parquet/arrow/writer.h>

#include "rash/rash.hpp"
#include "testSupport.hpp"

namespace {

using rash::data::ParquetReader;
using rash_test::expectError;
using rash_test::require;
using Row = ParquetReader::Row;
using Columns = ParquetReader::Columns;

void check(const arrow::Status& status) {
    if (!status.ok()) throw std::runtime_error(status.ToString());
}

template <class T>
T unwrap(arrow::Result<T> result) {
    check(result.status());
    return std::move(result).ValueOrDie();
}

class Fixture {
   public:
    explicit Fixture(std::filesystem::path name, const std::shared_ptr<arrow::Table>& table)
        : path(std::move(name)) {
        auto out = unwrap(arrow::io::FileOutputStream::Open(path.string()));
        parquet::WriterProperties::Builder writer;
        if (parquet::IsCodecSupported(parquet::Compression::SNAPPY)) writer.compression(parquet::Compression::SNAPPY);
        parquet::ArrowWriterProperties::Builder arrowWriter;
        arrowWriter.store_schema();
        check(parquet::arrow::WriteTable(*table, arrow::default_memory_pool(), out, 3, writer.build(),
                                         arrowWriter.build()));
        check(out->Close());
    }

    ~Fixture() {
        std::error_code error;
        std::filesystem::remove(path, error);
    }

    const std::filesystem::path path;
};

std::shared_ptr<arrow::Table> sampleTable() {
    arrow::DoubleBuilder values, nullable;
    arrow::StringBuilder text;
    arrow::BooleanBuilder flags;
    arrow::UInt64Builder identifiers;
    for (int i = 0; i < 7; ++i) {
        check(values.Append(i + 0.25));
        check(flags.Append(i % 2 == 0));
        check(identifiers.Append((std::uint64_t{1} << 60) + i));
        if (i == 2) {
            check(nullable.AppendNull());
            check(text.AppendNull());
        } else {
            check(nullable.Append(i * 2.0));
            check(text.Append(i == 1 ? "hello\nworld" : "row " + std::to_string(i)));
        }
    }
    return arrow::Table::Make(
        arrow::schema({arrow::field("value", arrow::float64()), arrow::field("text", arrow::utf8()),
                       arrow::field("flag", arrow::boolean()), arrow::field("id", arrow::uint64()),
                       arrow::field("nullable", arrow::float64())}),
        {unwrap(values.Finish()), unwrap(text.Finish()), unwrap(flags.Finish()), unwrap(identifiers.Finish()),
         unwrap(nullable.Finish())});
}

void typedRowsAndSeeking() {
    const Fixture file("typed.parquet", sampleTable());
    ParquetReader reader(file.path, std::nullopt, 2);
    require(reader.columns() == Columns{"value", "text", "flag", "id", "nullable"}, "Incorrect schema names");
    require(reader.rowCount() == 7, "Incorrect row count");
    require(reader.next() == Row{0.25, std::string("row 0"), true, std::uint64_t{1} << 60, 0.0}, "Incorrect row types");
    require(std::get<std::string>(reader.next()->at(1)) == "hello\nworld", "Multiline text was modified");
    const auto nulls = reader.next();
    require(std::holds_alternative<std::monostate>(nulls->at(1)) &&
            std::holds_alternative<std::monostate>(nulls->at(4)), "Null values lost their type");
    require(std::get<double>(reader.next()->at(0)) == 3.25, "Could not continue into the next row group");
    require(std::get<double>(reader.read(6)->at(0)) == 6.25, "Could not seek forward across row groups");
    require(!reader.next() && !reader.read(100) && !reader.next(), "Incorrect EOF behavior");
    require(std::get<double>(reader.read(5)->at(0)) == 5.25, "Could not seek backward");
    require(std::get<double>(reader.read(3)->at(0)) == 3.25, "Could not rewind within a row group");
    require(std::get<double>(reader.next()->at(0)) == 4.25, "Next did not follow indexed access");
    reader.reset();
    require(std::get<double>(reader.next()->at(0)) == 0.25, "Reset did not rewind");
    expectError<std::invalid_argument>([&] { (void)reader.read(-1); }, "Negative index was accepted");
    expectError<std::invalid_argument>([&] { (void)reader.readTensor(1); }, "String was converted into a tensor value");
}

void projectedBatches() {
    const Fixture file("projection.parquet", sampleTable());
    ParquetReader reader(file.path, Columns{"flag", "value"}, 1);
    require(reader.columns() == Columns{"flag", "value"}, "Projection order was lost");
    require(reader.next() == Row{true, 0.25}, "Incorrect projected order");
    const auto row = reader.nextTensor();
    require(row->shape() == std::vector<int>{2} && row->rawData == std::vector<double>{0.0, 1.25},
            "Tensor values or shape differ");
    class Loader final : public rash::TensorDataLoader {
       public:
        explicit Loader(ParquetReader& reader) : TensorDataLoader(4), reader_(reader) {}

       private:
        std::optional<Sample> fetch_item(int index) override { return reader_.readTensor(index); }
        ParquetReader& reader_;
    };
    Loader loader(reader);
    const auto first = loader.next().detach();
    require(first.shape() == std::vector<int>{4, 2}, "Incorrect full batch shape");
    require(first.rawData == std::vector<double>{1, 0.25, 0, 1.25, 1, 2.25, 0, 3.25}, "Incorrect batch values");
    const auto tail = loader.next().detach();
    require(tail.shape() == std::vector<int>{3, 2} && tail.rawData.back() == 6.25, "Incorrect partial batch");
    require(loader.next().shape() == std::vector<int>{0}, "Batch loader did not reach EOF");
    loader.reset();
    require(loader.next().detach().rawData == first.rawData, "Batch loader could not reset");

    ParquetReader nullable(file.path, Columns{"nullable"}, 1);
    require(nullable.readTensor(1)->rawData[0] == 2.0, "Incorrect nullable numeric data");
    expectError<std::runtime_error>([&] { (void)nullable.nextTensor(); }, "Null numeric value was silently converted");
    require(nullable.next() == Row{std::monostate{}}, "Failed tensor read consumed a row");
}

void dictionaryText() {
    arrow::StringDictionaryBuilder entries;
    check(entries.Append("blue"));
    check(entries.Append("red"));
    check(entries.AppendNull());
    check(entries.Append("blue"));
    auto labels = unwrap(entries.Finish());
    const Fixture file("dictionary.parquet",
                       arrow::Table::Make(arrow::schema({arrow::field("labels", labels->type())}), {labels}));
    ParquetReader reader(file.path);
    require(reader.next() == Row{std::string("blue")} && reader.next() == Row{std::string("red")} &&
            reader.next() == Row{std::monostate{}} && reader.next() == Row{std::string("blue")},
            "Dictionary labels were not decoded to owning strings");
}

void nestedAndInvalidFiles() {
    const auto table = sampleTable();
    auto nested = unwrap(arrow::StructArray::Make({table->column(1)->chunk(0), table->column(2)->chunk(0)},
                                                std::vector<std::string>{"label", "valid"}));
    const auto mixed = arrow::Table::Make(
        arrow::schema({arrow::field("nested", nested->type()), arrow::field("value", arrow::float64())}),
        {nested, table->column(0)->chunk(0)});
    const Fixture file("nested.parquet", mixed);
    ParquetReader projection(file.path, Columns{"value"});
    require(projection.next() == Row{0.25}, "A nested field changed the projected physical column index");
    expectError<std::invalid_argument>([&] { ParquetReader reader(file.path); }, "Nested column was accepted");
    expectError<std::invalid_argument>([&] { ParquetReader reader(file.path, Columns{"missing"}); }, "Unknown field was accepted");
    expectError<std::invalid_argument>([&] { ParquetReader reader(file.path, Columns{"value", "value"}); }, "Repeated field was accepted");
    expectError<std::invalid_argument>([&] { ParquetReader reader(file.path, Columns{}); }, "Empty projection was accepted");
    expectError<std::invalid_argument>([&] { ParquetReader reader(file.path, std::nullopt, 0); }, "Zero chunk size was accepted");

    const Fixture empty("empty.parquet", table->Slice(0, 0));
    ParquetReader emptyReader(empty.path);
    require(emptyReader.rowCount() == 0 && !emptyReader.next(), "Empty Parquet file returned rows");
    const auto invalid = std::filesystem::path("invalid.parquet");
    std::ofstream(invalid, std::ios::binary) << "This file has no Parquet footer.";
    expectError<std::runtime_error>([&] { ParquetReader reader(invalid); }, "Corrupted file was accepted");
    std::filesystem::remove(invalid);
    expectError<std::runtime_error>([&] { ParquetReader reader(invalid); }, "Missing file was accepted");
}

}  // namespace

int main() {
    return rash_test::runCases({
        {"Typed Parquet rows and indexed reads", typedRowsAndSeeking},
        {"Column projection and tensor batches", projectedBatches},
        {"Dictionary-encoded labels", dictionaryText},
        {"Nested columns, empty files, and errors", nestedAndInvalidFiles},
    });
}
