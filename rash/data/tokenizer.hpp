#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <locale>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rash::data {

/// A byte-level BPE tokenizer with an ordered vocabulary of learned merges.
class TextTokenizer {
public:
    using Id = std::uint32_t;

    static TextTokenizer train(const std::vector<std::string>& documents, std::size_t vocabularySize = 2048) {
        if (vocabularySize < alphabetSize || vocabularySize > maxVocabulary) {
            throw std::invalid_argument("BPE vocabulary size must fit int and hold 256 bytes");
        }

        if (std::none_of(documents.begin(), documents.end(), [](const auto& text) { return !text.empty(); })) {
            throw std::invalid_argument("Tokenizer training needs nonempty text");
        }

        TextTokenizer tokenizer;
        if (vocabularySize == alphabetSize) return tokenizer;

        struct Piece {
            std::vector<Id> ids;
            std::size_t frequency;
        };
        std::vector<Piece> pieces;
        {
            std::unordered_map<std::string_view, std::size_t> frequencies;
            for (const auto& document : documents) {
                forPieces(document, [&](std::string_view piece) {
                    if (piece.size() > 1) ++frequencies[piece];
                });
            }

            pieces.reserve(frequencies.size());
            for (const auto& entry : frequencies) {
                std::vector<Id> ids;
                ids.reserve(entry.first.size());
                for (unsigned char byte : entry.first) ids.push_back(byte);
                pieces.push_back({std::move(ids), entry.second});
            }
        }

        std::unordered_map<Pair, std::size_t> counts;
        while (tokenizer.tokens_.size() < vocabularySize) {
            counts.clear();
            for (const auto& piece : pieces) {
                for (std::size_t i = 1; i < piece.ids.size(); ++i) {
                    counts[pair(piece.ids[i - 1], piece.ids[i])] += piece.frequency;
                }
            }

            Pair best = 0;
            std::size_t frequency = 1;
            for (const auto& entry : counts) {
                if (entry.second > frequency ||
                    (entry.second == frequency && entry.first < best)) {
                    best = entry.first;
                    frequency = entry.second;
                }
            }
            if (frequency < 2) break;

            const Id merged = tokenizer.addMerge(best);
            for (auto& piece : pieces) merge(piece.ids, 0, best, merged);
            // A piece reduced to one ID has no pairs to count on later passes.
            pieces.erase(std::remove_if(pieces.begin(), pieces.end(), [](const Piece& piece) {
                return piece.ids.size() == 1;
            }), pieces.end());
        }
        return tokenizer;
    }

    static TextTokenizer load(const std::filesystem::path& path) {
        std::ifstream file(path, std::ios::binary);
        file.imbue(std::locale::classic());
        std::string header;
        std::size_t count = 0;
        if (!std::getline(file, header) || header != "RASH-BPE-1" ||
            !(file >> count) || count > maxVocabulary - alphabetSize) {
            throw std::runtime_error("Invalid RASH tokenizer file: " + path.string());
        }

        TextTokenizer tokenizer;
        for (std::size_t i = 0; i < count; ++i) {
            std::uint64_t left = 0, right = 0;
            if (!(file >> left >> right) || left >= tokenizer.tokens_.size() || right >= tokenizer.tokens_.size()) {
                throw std::runtime_error("Invalid RASH tokenizer merge: " + path.string());
            }
            tokenizer.addMerge(pair(static_cast<Id>(left), static_cast<Id>(right)));
        }
        file >> std::ws;
        if (!file.eof() || file.bad()) throw std::runtime_error("Invalid RASH tokenizer file: " + path.string());
        return tokenizer;
    }

    void save(const std::filesystem::path& path) const {
        std::ofstream file(path, std::ios::binary);
        file.imbue(std::locale::classic());
        file << "RASH-BPE-1\n" << rules_.size() << '\n';
        for (Pair rule : rules_) file << leftId(rule) << ' ' << rightId(rule) << '\n';
        file.close();
        if (!file) throw std::runtime_error("Could not save tokenizer: " + path.string());
    }

    int vocabularySize() const { return static_cast<int>(tokens_.size()); }

    std::vector<Id> encode(std::string_view text) const {
        std::vector<Id> ids;
        ids.reserve(text.size());
        forPieces(text, [&](std::string_view piece) {
            const auto begin = ids.size();
            for (unsigned char byte : piece) ids.push_back(byte);
            while (true) {
                Id next = static_cast<Id>(tokens_.size());
                for (auto i = begin + 1; i < ids.size(); ++i) {
                    const auto found = ranks_.find(pair(ids[i - 1], ids[i]));
                    if (found != ranks_.end() && found->second < next) next = found->second;
                }
                if (next == tokens_.size()) break;
                merge(ids, begin, rules_[next - alphabetSize], next);
            }
        });
        return ids;
    }

    std::string decode(const std::vector<Id>& ids) const {
        std::string text;
        for (Id id : ids) {
            if (id >= tokens_.size()) throw std::invalid_argument("Token ID outside the vocabulary");
            text.append(tokens_[id]);
        }
        return text;
    }

private:
    using Pair = std::uint64_t;
    static constexpr Id alphabetSize = 256;
    static constexpr auto maxVocabulary = static_cast<std::size_t>((std::numeric_limits<int>::max)());
    static constexpr std::size_t maxPieceBytes = 128;

    std::vector<std::string> tokens_;
    std::vector<Pair> rules_;
    std::unordered_map<Pair, Id> ranks_;

    TextTokenizer() {
        tokens_.reserve(alphabetSize);
        for (Id byte = 0; byte < alphabetSize; ++byte) tokens_.emplace_back(1, static_cast<char>(byte));
    }

    static Pair pair(Id left, Id right) { return (static_cast<Pair>(left) << 32) | right; }
    static Id leftId(Pair rule) { return static_cast<Id>(rule >> 32); }
    static Id rightId(Pair rule) { return static_cast<Id>(rule); }

    enum class Kind { Text, Digit, Space, Symbol };

    static Kind kind(unsigned char byte) {
        if ((byte >= 'A' && byte <= 'Z') || (byte >= 'a' && byte <= 'z') || byte >= 0x80) return Kind::Text;
        if (byte >= '0' && byte <= '9') return Kind::Digit;
        if (byte == ' ' || (byte >= '\t' && byte <= '\r')) return Kind::Space;
        return Kind::Symbol;
    }

    // Keep runs of like bytes together, and allow one leading space on a nonspace run.
    template <class Emit>
    static void forPieces(std::string_view text, Emit emit) {
        std::size_t offset = 0;
        while (offset < text.size()) {
            const auto begin = offset;
            const auto limit = begin + std::min(maxPieceBytes, text.size() - begin);
            auto group = kind(text[offset++]);
            if (text[begin] == ' ' && offset < limit && kind(text[offset]) != Kind::Space) {
                group = kind(text[offset++]);
            }
            while (offset < limit && kind(text[offset]) == group) ++offset;
            emit(text.substr(begin, offset - begin));
        }
    }

    Id addMerge(Pair rule) {
        const auto& left = tokens_[leftId(rule)];
        const auto& right = tokens_[rightId(rule)];
        const auto id = static_cast<Id>(tokens_.size());
        if (left.size() + right.size() > maxPieceBytes || !ranks_.emplace(rule, id).second) {
            throw std::runtime_error("Invalid or duplicate RASH tokenizer merge");
        }
        tokens_.push_back(left + right);
        rules_.push_back(rule);
        return id;
    }

    // Replace nonoverlapping occurrences from left to right.
    static void merge(std::vector<Id>& ids, std::size_t begin, Pair rule, Id merged) {
        const auto left = leftId(rule);
        const auto right = rightId(rule);
        while (begin + 1 < ids.size() && (ids[begin] != left || ids[begin + 1] != right)) ++begin;
        if (begin + 1 >= ids.size()) return;

        auto out = begin;
        for (auto i = begin; i < ids.size(); ++i) {
            if (ids[i] == left && i + 1 < ids.size() && ids[i + 1] == right) {
                ids[out++] = merged;
                ++i;
            } else {
                ids[out++] = ids[i];
            }
        }
        ids.resize(out);
    }
};

}  // namespace rash::data
