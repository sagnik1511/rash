#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <arrow/api.h>
#include <arrow/io/file.h>
#include <parquet/arrow/writer.h>

#include "rash/data/parquet.hpp"

#if defined(__APPLE__) || defined(__linux__)
#include <sys/resource.h>
#endif

namespace {

void check(const arrow::Status& status) {
    if (!status.ok()) throw std::runtime_error(status.ToString());
}

template <class T>
T unwrap(arrow::Result<T> result) {
    check(result.status());
    return std::move(result).ValueOrDie();
}

void makeFixture(const char* path) {
    std::vector<std::shared_ptr<arrow::Field>> fields;
    for (int column = 0; column < 24; ++column) {
        fields.push_back(arrow::field("c" + std::to_string(column), arrow::float64()));
    }
    auto schema = arrow::schema(std::move(fields));
    const auto out = unwrap(arrow::io::FileOutputStream::Open(path));
    auto writer = unwrap(parquet::arrow::FileWriter::Open(*schema, arrow::default_memory_pool(), out));
    constexpr int groupSize = 8192;
    for (int start = 0; start < 300000; start += groupSize) {
        const int count = std::min(groupSize, 300000 - start);
        arrow::DoubleBuilder builder;
        check(builder.Reserve(count));
        for (int i = 0; i < count; ++i) builder.UnsafeAppend((start + i) * 0.25);
        std::vector<std::shared_ptr<arrow::Array>> columns(24, unwrap(builder.Finish()));
        check(writer->WriteTable(*arrow::Table::Make(schema, std::move(columns)), groupSize));
    }
    check(writer->Close());
    check(out->Close());
}

double eagerSum(const char* path) {
    auto file = unwrap(arrow::io::ReadableFile::Open(path));
    auto reader = unwrap(parquet::arrow::OpenFile(file, arrow::default_memory_pool()));
    std::shared_ptr<arrow::Table> table;
    check(reader->ReadTable(&table));
    double sum = 0.0;
    for (int column : {0, 23}) {
        for (const auto& values : table->column(column)->chunks()) {
            const auto& data = static_cast<const arrow::DoubleArray&>(*values);
            for (std::int64_t row = 0; row < data.length(); ++row) sum += data.Value(row);
        }
    }
    return sum;
}

double streamedSum(const char* path) {
    using rash::data::ParquetReader;
    ParquetReader reader(path, ParquetReader::Columns{"c0", "c23"});
    double sum = 0.0;
    while (auto row = reader.nextTensor()) sum += row->rawData[0] + row->rawData[1];
    return sum;
}

}  // namespace

int main(int argc, char** argv) try {
    if (argc != 3) throw std::invalid_argument("Usage: rashParquetBench make|eager|stream FILE");
    const std::string_view mode(argv[1]);
    if (mode == "make") {
        makeFixture(argv[2]);
        return 0;
    }
    if (mode != "eager" && mode != "stream") throw std::invalid_argument("Expected make, eager, or stream");
    const auto start = std::chrono::steady_clock::now();
    const auto sum = mode == "eager" ? eagerSum(argv[2]) : streamedSum(argv[2]);
    const auto elapsed = std::chrono::steady_clock::now() - start;
    std::cout.precision(17);
    std::cout << "ms=" << std::chrono::duration<double, std::milli>(elapsed).count() << " sum=" << sum;
#if defined(__APPLE__) || defined(__linux__)
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) == 0) {
#ifdef __APPLE__
        std::cout << " peak_rss_bytes=" << usage.ru_maxrss;
#else
        std::cout << " peak_rss_bytes=" << static_cast<long long>(usage.ru_maxrss) * 1024;
#endif
    }
#endif
    std::cout << '\n';
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
