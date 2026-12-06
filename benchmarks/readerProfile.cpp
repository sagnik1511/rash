#include "rash/data/csv.hpp"
#include "rash/data/text.hpp"

#include <chrono>
#include <cstddef>
#include <iostream>
#include <optional>
#include <string_view>

#ifdef __APPLE__
#include <sys/resource.h>
#endif

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Usage: readerProfile WORKLOAD FILE\n";
        return 1;
    }

    const std::string_view mode = argv[1];
    constexpr int records = 120000;
    const int step = mode == "csv-sparse" || mode == "text-sparse" ? 64 : 1;
    std::size_t checksum = 0;
    const auto start = std::chrono::steady_clock::now();

    if (mode == "csv-all" || mode == "csv-sparse" || mode == "csv-column") {
        using rash::data::CsvReader;
#ifdef RASH_PROFILE_CSV_COLUMNS
        const bool projected = mode == "csv-column";
        CsvReader file(argv[2], ',', false, projected ? std::optional<CsvReader::Columns>{{11}} : std::nullopt);
        const std::size_t fields = projected ? 1 : 12;
#else
        if (mode == "csv-column") return 1;
        CsvReader file(argv[2]);
        constexpr std::size_t fields = 12;
#endif
        for (int index = 0; index < records; index += step) {
            auto row = file.read(index);
            if (!row || row->size() != fields || row->back().empty()) return 2;
            checksum += row->back().size() + static_cast<unsigned char>(row->back().front());
        }
    } else if (mode == "text-all" || mode == "text-sparse") {
        rash::data::TextReader file(argv[2]);
        for (int index = 0; index < records; index += step) {
            auto line = file.read(index);
            if (!line || line->empty()) return 2;
            checksum += line->size() + static_cast<unsigned char>(line->front());
        }
    } else {
        return 1;
    }

    const auto elapsed = std::chrono::steady_clock::now() - start;
    std::cout << "ms=" << std::chrono::duration<double, std::milli>(elapsed).count()
              << " checksum=" << checksum;
#ifdef __APPLE__
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) == 0) std::cout << " peak_rss_bytes=" << usage.ru_maxrss;
#endif
    std::cout << '\n';
}
