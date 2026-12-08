#pragma once

#ifdef RASH_ENABLE_PARQUET

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include <arrow/array.h>
#include <arrow/record_batch.h>
#include <arrow/type.h>
#include <parquet/arrow/reader.h>
#include <parquet/arrow/schema.h>
#include <parquet/metadata.h>

#include "../tensorMeta.hpp"

namespace rash::data {

/// A projected, streaming reader for flat columns in a local Parquet file.
class ParquetReader {
   public:
    using Value = std::variant<std::monostate, bool, std::int64_t, std::uint64_t, double, std::string>;
    using Row = std::vector<Value>;
    using Columns = std::vector<std::string>;

    explicit ParquetReader(const std::filesystem::path& path, std::optional<Columns> columns = std::nullopt,
                           int chunkRows = 1024)
        : path_(utf8Path(path)) {
        if (chunkRows <= 0) throw std::invalid_argument("Parquet chunkRows must be positive");
        ::parquet::ReaderProperties readProperties;
        readProperties.enable_buffered_stream();
        ::parquet::ArrowReaderProperties arrowProperties;
        arrowProperties.set_pre_buffer(false);
        arrowProperties.set_batch_size(chunkRows);
        ::parquet::arrow::FileReaderBuilder builder;
        check(builder.OpenFile(path_, false, readProperties));
        reader_ = unwrap(builder.properties(arrowProperties)->Build());

        std::shared_ptr<::arrow::Schema> schema;
        check(reader_->GetSchema(&schema));
        const auto& fields = reader_->manifest().schema_fields;
        if (columns && columns->empty()) throw std::invalid_argument("Parquet column selection is empty");
        if (columns) {
            std::unordered_set<int> selected;
            selected.reserve(columns->size());
            for (const auto& name : *columns) {
                const int field = schema->GetFieldIndex(name);
                if (field < 0) throw std::invalid_argument("Unknown or ambiguous Parquet column: " + name);
                if (!selected.insert(field).second) throw std::invalid_argument("Duplicate Parquet column: " + name);
                select(fields[field]);
            }
        } else {
            for (const auto& field : fields) select(field);
        }
        if (columns_.empty()) throw std::invalid_argument("Parquet reader requires at least one column");

        const auto metadata = reader_->parquet_reader()->metadata();
        offsets_.reserve(static_cast<std::size_t>(metadata->num_row_groups()) + 1);
        for (int group = 0; group < metadata->num_row_groups(); ++group) {
            const auto rows = metadata->RowGroup(group)->num_rows();
            if (rows < 0 || rows > (std::numeric_limits<std::int64_t>::max)() - rowCount()) {
                fail("Invalid row group size");
            }
            offsets_.push_back(rowCount() + rows);
        }
        if (rowCount() != metadata->num_rows()) fail("Row groups do not match the file row count");
    }

    ParquetReader(ParquetReader&&) noexcept = default;
    ParquetReader& operator=(ParquetReader&&) = delete;

    const Columns& columns() const noexcept { return columns_; }
    std::int64_t rowCount() const noexcept { return offsets_.back(); }

    std::optional<Row> next() { return read(nextIndex_); }

    std::optional<Row> read(std::int64_t index) {
        if (!locate(index)) return std::nullopt;
        Row row;
        row.reserve(columns_.size());
        const auto offset = index - batchStart_;
        for (const auto& column : batch_->columns()) row.push_back(valueAt(*column, offset));
        nextIndex_ = index + 1;
        return row;
    }

    std::optional<TensorMeta> nextTensor() { return readTensor(nextIndex_); }

    /// Convert a projected numeric or boolean row into a double tensor of shape {columns}.
    std::optional<TensorMeta> readTensor(std::int64_t index) {
        if (!numeric_) throw std::invalid_argument("Parquet tensor rows require numeric or boolean columns");
        if (!locate(index)) return std::nullopt;
        std::vector<double> values;
        values.reserve(columns_.size());
        const auto offset = index - batchStart_;
        for (const auto& column : batch_->columns()) {
            values.push_back(std::visit([&](const auto& value) -> double {
                using T = std::decay_t<decltype(value)>;
                if constexpr (std::is_arithmetic_v<T>) return static_cast<double>(value);
                fail("Cannot convert a null value at row " + std::to_string(index) + " to a tensor");
            }, valueAt(*column, offset)));
        }
        TensorMeta row(std::move(values), {static_cast<int>(columns_.size())});
        nextIndex_ = index + 1;
        return row;
    }

    void reset() noexcept {
        clearBatch();
        nextIndex_ = 0;
    }

   private:
    static std::string utf8Path(const std::filesystem::path& path) {
        const auto bytes = path.u8string();
        return std::string(bytes.begin(), bytes.end());
    }

    [[noreturn]] void fail(const std::string& message) const {
        throw std::runtime_error("Parquet file " + path_ + ": " + message);
    }

    void check(const ::arrow::Status& status) const {
        if (!status.ok()) fail(status.ToString());
    }

    template <class T>
    T unwrap(::arrow::Result<T> result) const {
        check(result.status());
        return std::move(result).ValueOrDie();
    }

    void select(const ::parquet::arrow::SchemaField& field) {
        const auto& name = field.field->name();
        if (!field.is_leaf()) throw std::invalid_argument("Nested Parquet column is unsupported: " + name);
        using ::arrow::Type;
        auto type = field.field->type();
        while (type->id() == Type::DICTIONARY) {
            type = static_cast<const ::arrow::DictionaryType&>(*type).value_type();
        }
        switch (type->id()) {
            case Type::BOOL:
            case Type::INT8: case Type::INT16: case Type::INT32: case Type::INT64:
            case Type::UINT8: case Type::UINT16: case Type::UINT32: case Type::UINT64:
            case Type::FLOAT: case Type::DOUBLE:
                break;
            case Type::STRING: case Type::LARGE_STRING: case Type::BINARY: case Type::LARGE_BINARY:
                numeric_ = false;
                break;
            case Type::NA:
                break;
            default:
                throw std::invalid_argument("Unsupported Parquet column type for " + name + ": " +
                                            type->ToString());
        }
        columns_.push_back(name);
        columnIndices_.push_back(field.column_index);
    }

    template <class Array, class Type>
    static Value number(const ::arrow::Array& values, std::int64_t index) {
        return static_cast<Type>(static_cast<const Array&>(values).Value(index));
    }

    static Value valueAt(const ::arrow::Array& values, std::int64_t index) {
        if (values.IsNull(index)) return std::monostate{};
        using namespace ::arrow;
        switch (values.type_id()) {
            case Type::BOOL: return number<BooleanArray, bool>(values, index);
            case Type::INT8: return number<Int8Array, std::int64_t>(values, index);
            case Type::INT16: return number<Int16Array, std::int64_t>(values, index);
            case Type::INT32: return number<Int32Array, std::int64_t>(values, index);
            case Type::INT64: return number<Int64Array, std::int64_t>(values, index);
            case Type::UINT8: return number<UInt8Array, std::uint64_t>(values, index);
            case Type::UINT16: return number<UInt16Array, std::uint64_t>(values, index);
            case Type::UINT32: return number<UInt32Array, std::uint64_t>(values, index);
            case Type::UINT64: return number<UInt64Array, std::uint64_t>(values, index);
            case Type::FLOAT: return number<FloatArray, double>(values, index);
            case Type::DOUBLE: return number<DoubleArray, double>(values, index);
            case Type::STRING: return static_cast<const StringArray&>(values).GetString(index);
            case Type::LARGE_STRING: return static_cast<const LargeStringArray&>(values).GetString(index);
            case Type::BINARY: return static_cast<const BinaryArray&>(values).GetString(index);
            case Type::LARGE_BINARY: return static_cast<const LargeBinaryArray&>(values).GetString(index);
            case Type::DICTIONARY: {
                const auto& encoded = static_cast<const DictionaryArray&>(values);
                return valueAt(*encoded.dictionary(), encoded.GetValueIndex(index));
            }
            default: throw std::runtime_error("Unexpected Arrow type in Parquet row");
        }
    }

    bool locate(std::int64_t index) {
        if (index < 0) throw std::invalid_argument("Parquet row index must be nonnegative");
        if (index >= rowCount()) {
            nextIndex_ = rowCount();
            return false;
        }
        if (batch_ && index >= batchStart_ && index - batchStart_ < batch_->num_rows()) return true;

        try {
            if (group_ < 0 || index < batchStart_ || index >= offsets_[group_ + 1]) {
                clearBatch();
                group_ = static_cast<int>(std::upper_bound(offsets_.begin(), offsets_.end(), index) - offsets_.begin() - 1);
                batchStart_ = offsets_[group_];
                stream_ = unwrap(reader_->GetRecordBatchReader({group_}, columnIndices_));
            }
            do {
                if (batch_) batchStart_ += batch_->num_rows();
                batch_.reset();
                batch_ = unwrap(stream_->Next());
                if (!batch_ || batch_->num_rows() > offsets_[group_ + 1] - batchStart_) {
                    fail("Row group data does not match its metadata");
                }
            } while (index - batchStart_ >= batch_->num_rows());
        } catch (...) {
            clearBatch();
            throw;
        }
        return true;
    }

    void clearBatch() noexcept {
        batch_.reset();
        stream_.reset();
        group_ = -1;
    }

    std::string path_;
    Columns columns_;
    std::vector<int> columnIndices_;
    std::vector<std::int64_t> offsets_{0};
    std::unique_ptr<::parquet::arrow::FileReader> reader_;
    std::unique_ptr<::arrow::RecordBatchReader> stream_;
    std::shared_ptr<::arrow::RecordBatch> batch_;
    std::int64_t batchStart_ = 0;
    std::int64_t nextIndex_ = 0;
    int group_ = -1;
    bool numeric_ = true;
};

}  // namespace rash::data

#endif  // RASH_ENABLE_PARQUET
