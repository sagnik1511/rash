#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#include "rash/data/tokenizer.hpp"
#include "testSupport.hpp"

namespace {

using rash::data::TextTokenizer;
using rash_test::expectError;
using rash_test::require;

struct TemporaryFile {
    std::filesystem::path path;
    ~TemporaryFile() {
        std::error_code ignored;
        std::filesystem::remove(path, ignored);
    }
};

void bpeAndUtf8() {
    const auto tokenizer = TextTokenizer::train({"attention attention attention", "causal causal attention"}, 295);
    require(tokenizer.vocabularySize() > 256, "Expected learned BPE merges");
    require(tokenizer.encode("attention").size() < std::string("attention").size(),
            "A repeated word should use fewer tokens than bytes");
    const std::string input = "  UTF-8: \xc3\xa9\n\xe6\x97\xa5\xe6\x9c\xac!\t";
    require(tokenizer.decode(tokenizer.encode(input)) == input, "UTF-8 or whitespace changed");
    require(tokenizer.encode("").empty() && tokenizer.decode({}).empty(), "Empty text should round-trip");
}

void roundTripPipeline() {
    const auto path = std::filesystem::path("tokenizer-test.bpe");
    const TemporaryFile temporary{path};
    const auto first = TextTokenizer::train({"same prefix same prefix", "some text"}, 290);
    first.save(path);
    const auto loaded = TextTokenizer::load(path);
    const std::string text = "same prefix  some";
    require(first.encode(text) == loaded.encode(text), "Reload changed token IDs");
    require(loaded.decode(loaded.encode(text)) == text, "Reload changed decoding");

    std::ofstream(path) << "RASH-BPE-1\n1\n100";
    expectError<std::runtime_error>([&] { (void)TextTokenizer::load(path); }, "A truncated merge was accepted");
}

void rankedMerges() {
    const auto tokenizer = TextTokenizer::train({"aaaa", "aaaa"}, 258);
    require(tokenizer.encode("aaaa") == std::vector<TextTokenizer::Id>{257},
            "Repeated pairs should merge left to right");
    require(tokenizer.encode("aaa") == std::vector<TextTokenizer::Id>{256, 'a'},
            "Learned merge order changed");
    require(tokenizer.decode({257, 256}) == "aaaaaa", "BPE merge did not reconstruct the original bytes");

    const auto first = TextTokenizer::train({"abab", "cdcd"}, 258);
    const auto second = TextTokenizer::train({"cdcd", "abab"}, 258);
    require(first.encode("abab cdcd") == second.encode("abab cdcd"), "Tied merges depended on input order");
}

void allBytes() {
    const auto tokenizer = TextTokenizer::train({"seed"}, 256);
    std::string input;
    for (unsigned int byte = 0; byte < 256; ++byte) input.push_back(static_cast<char>(byte));
    input.append(200, 'a');
    require(tokenizer.vocabularySize() == 256 && tokenizer.decode(tokenizer.encode(input)) == input,
            "Unseen bytes or a long piece failed to round-trip");
}

void invalidInput() {
    expectError<std::invalid_argument>([] { (void)TextTokenizer::train({"text"}, 255); },
                                       "Too-small vocabulary was accepted");
    expectError<std::invalid_argument>([] { (void)TextTokenizer::train({""}); }, "Empty training text was accepted");
    const auto tokenizer = TextTokenizer::train({"text"});
    expectError<std::invalid_argument>([&] { (void)tokenizer.decode({9999}); }, "Out-of-range ID was accepted");
    const TemporaryFile temporary{"invalid-tokenizer.bpe"};
    std::ofstream(temporary.path) << "RASH-BPE-1\n2\n97 97\n97 97\n";
    expectError<std::runtime_error>([&] { (void)TextTokenizer::load(temporary.path); }, "Duplicate merge was accepted");
}

}  // namespace

int main() {
    return rash_test::runCases({
        {"Learned BPE and exact UTF-8 round trip", bpeAndUtf8},
        {"Tokenizer file round trip", roundTripPipeline},
        {"Ranked and deterministic BPE merges", rankedMerges},
        {"Unseen bytes and long pieces", allBytes},
        {"Invalid tokenizer inputs", invalidInput},
    });
}
