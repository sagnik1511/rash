# Read dataset files

`DataLoader::next()` batches samples. Inside `fetch_item(index)`, call a file reader to get the sample's contents. A reader can serve one record from a file or decode one image or audio clip identified by a manifest. The manifest can carry paths and labels without holding the decoded contents in memory.

![The loader calls fetch_item, which calls a file reader. DataLoader returns samples. TensorDataLoader stacks TensorMeta or Tensor samples into one tensor with a leading batch axis, and returns zero rows at EOF.](../diagrams/dataset-files.svg)

## Batch records from a CSV file

Create a file named `samples.csv` in the directory where you run the example.

```csv
label,description
0,"red, green"
1,blue
2,yellow
```

Save this program and [build the lesson](index.md#build-and-run-a-lesson).

```cpp
#include "rash/data/csv.hpp"
#include "rash/dataLoader.hpp"

#include <cstddef>
#include <filesystem>
#include <iostream>
#include <optional>

class CsvDataset final : public rash::DataLoader<rash::data::CsvReader::Row> {
   public:
    CsvDataset(const std::filesystem::path& path, std::ptrdiff_t batchSize)
        : DataLoader(batchSize), reader_(path, ',', true) {}

   private:
    std::optional<Sample> fetch_item(int index) override { return reader_.read(index); }
    rash::data::CsvReader reader_;
};

int main() {
    CsvDataset samples("samples.csv", 2);
    while (auto batch = samples.next()) {
        std::cout << "batch " << batch->size() << '\n';
        for (const auto& row : *batch) {
            std::cout << row.at(0) << ' ' << row.at(1) << '\n';
        }
    }
}
```

```text
batch 2
0 red, green
1 blue
batch 1
2 yellow
```

The constructor's third argument marks the first CSV record as a header. Fields remain strings. Choose the label column and convert numeric fields when you prepare tensors. Calling `samples.reset()` starts the next epoch at record zero. The reader automatically rewinds if the requested index goes backward. It validates intervening records as it scans them.

### Read only the columns a dataset uses

For a dataset that uses just the label, construct the reader with a fourth argument listing the zero-based column indices.

```cpp
#include "rash/data/csv.hpp"

int main() {
    using rash::data::CsvReader;
    CsvReader labels("samples.csv", ',', true, CsvReader::Columns{0});
    return labels.header() == CsvReader::Row{"label"} &&
           labels.next() == CsvReader::Row{"0"} ? 0 : 1;
}
```

The selected header and data fields follow the requested order. Use `CsvReader::Columns{1, 0}` to return the description before the label. A requested field must exist in each returned record. The reader still checks quoting and record boundaries in the fields it discards.

## Batch Parquet rows

Use `ParquetReader` when the dataset already stores numeric features or text in Parquet. Select the columns by name. For numeric data, `readTensor(index)` returns a `TensorMeta` row that `TensorDataLoader` can stack directly.

Save this as `main.cpp` in `build/parquet-example`.

```cpp
#include <iostream>
#include "rash/rash.hpp"

class Samples final : public rash::TensorDataLoader {
   public:
    Samples()
        : TensorDataLoader(2),
          reader_("samples.parquet", rash::data::ParquetReader::Columns{"height", "weight"}) {}

   private:
    std::optional<Sample> fetch_item(int index) override {
        return reader_.readTensor(index);
    }

    rash::data::ParquetReader reader_;
};

int main() {
    Samples samples;
    for (auto batch = samples.next(); batch.size(0) != 0; batch = samples.next()) {
        std::cout << batch.size(0) << " rows, " << batch.size(1) << " columns\n";
    }
}
```

Save this `CMakeLists.txt` next to the example. Install the Arrow and Parquet C++ development packages first. Use `CMAKE_PREFIX_PATH` if CMake needs their installation prefix.

```cmake
cmake_minimum_required(VERSION 3.25)
project(ParquetExample LANGUAGES CXX)
set(RASH_ENABLE_PARQUET ON CACHE BOOL "Enable Parquet")
add_subdirectory(../.. rash-build)
add_executable(parquet-example main.cpp)
target_link_libraries(parquet-example PRIVATE RASH::parquet)
```

Run these commands from the RASH root with a `samples.parquet` file containing non-null numeric `height` and `weight` columns. The last batch can have fewer than two rows. For text fields, use `read(index)` with a `DataLoader<ParquetReader::Row>` or tokenize the returned `std::string` before creating a tensor.

```sh
cmake -S build/parquet-example -B build/parquet-example/out -DCMAKE_CXX_STANDARD=20
cmake --build build/parquet-example/out
./build/parquet-example/out/parquet-example
```

See the [Parquet API](../api/file-readers.md#read-parquet-columns) for supported column types and null handling.

## Train a text tokenizer

Include `rash/data/tokenizer.hpp` in a C++17 or C++20 program. Read the input from
any dataset reader, select its text field, and apply the cleanup your dataset needs. Fit the tokenizer on
training text and reuse it for validation, test, and prompts so every ID keeps
the same meaning.

```mermaid
flowchart LR
    A["Dataset reader"] --> B["Select and prepare text"]
    B --> C["Split text into byte runs"]
    C --> D["BPE vocabulary and merges"]
    D --> E["Token IDs"]
    E --> F["Embedding lookup"]
```

```cpp
#include <string>
#include <vector>
#include "rash/data/tokenizer.hpp"

int main() {
    using rash::data::TextTokenizer;
    const std::vector<std::string> trainingText{
        "attention uses context", "attention predicts tokens",
        "context helps attention"
    };
    const auto tokenizer = TextTokenizer::train(trainingText, 1024);
    tokenizer.save("tokenizer.bpe");

    const auto loaded = TextTokenizer::load("tokenizer.bpe");
    const auto ids = loaded.encode("attention uses context");
    return loaded.decode(ids) == "attention uses context" ? 0 : 1;
}
```

For next-token training, take a window of IDs as the input and shift the same
sequence one position to create the targets. For example, IDs `[8, 4, 8, 2]`
give input `[8, 4, 8]` and targets `[4, 8, 2]`. Set the embedding's
vocabulary size to `tokenizer.vocabularySize()`. See the
[tokenizer API](../api/file-readers.md#text-tokenization) for parameters and reloading a saved RASH tokenizer.

## Read text, images, and audio

- **Text.** Use `rash::data::TextReader reader(path)` and return `reader.read(index)` from `fetch_item`. Each line is a `std::string`, including an empty string for a blank line. Apply tokenization or vocabulary mapping before making tensors.
- **Images.** Use `rash::data::readImage(paths[index])` for binary PGM or PPM. Image pixels are stored in `{channels, height, width}` order. Grayscale has one plane and RGB has three consecutive planes. The byte at `(channel, row, column)` is at offset `(channel * height + row) * width + column`. Convert each image to `TensorMeta` with shape `{image.channels, image.height, image.width}` so `TensorDataLoader` produces `{batch, channels, height, width}`. Choose a resizing or padding rule before stacking differently sized images.
- **Audio.** Use `rash::data::readWav(paths[index])` for integer-PCM WAV files or `readAudio(paths[index])` with the optional FFmpeg adapter for MP3, M4A, and WAV. Samples are interleaved in frame, channel order. The result includes the sample rate. Choose how to window or pad clips and whether to resample before stacking them.

For image and audio datasets, `fetch_item(index)` checks the manifest bounds before passing the selected path to the reader. Return `std::nullopt` when the manifest ends. A missing, invalid, or unsupported file raises an exception so a broken sample cannot silently stop the epoch.

See the [file reader API](../api/file-readers.md#file-readers) for headers, supported formats, and the optional JPEG/PNG adapter.

Use `resizeImage(image, height, width, ImageInterpolation::Area)` when reducing a photo substantially. It averages the source region covered by each destination pixel and preserves the channel-first order. For example, a 512 × 512 image resized to 32 × 32 averages a 16 × 16 block for each output pixel.

## Read JPEG and PNG

The source below enables the image adapter. Put `stb_image.h` under `vendor/stb/` next to the source file and compile it with the usual `make path/to/source.cpp` command. [Upstream stb_image header](https://github.com/nothings/stb/blob/master/stb_image.h)

```cpp
#ifndef RASH_ENABLE_STB_IMAGE
#define RASH_ENABLE_STB_IMAGE
#endif
#define STB_IMAGE_IMPLEMENTATION
#include "rash/data/image.hpp"
#include "rash/tensorMeta.hpp"

int main() {
    const auto image = rash::data::readStbImage("sample.png", 3);
    std::vector<double> values(image.pixels.begin(), image.pixels.end());
    rash::TensorMeta sample(std::move(values), {image.channels, image.height, image.width});
    return sample.size(0) == 3 && !sample.rawData.empty() ? 0 : 1;
}
```

Run with a JPEG or PNG file and use its filename in the call. The second argument requests RGB, so the result has shape `{3, height, width}`. Omit it to keep the decoded channel count. If you keep the header elsewhere, add its directory with `CPPFLAGS="-I/path/to/stb"`. For a multi-source build, enable `RASH_ENABLE_STB_IMAGE` for the target and define `STB_IMAGE_IMPLEMENTATION` in one source file.

## Read MP3 and M4A

Install FFmpeg 5.1 or newer with its development headers and libraries. Save this as `read_audio.cpp`.

```cpp
#include "rash/data/audio.hpp"

#include <iostream>

int main(int argc, char** argv) {
    if (argc != 2) return 1;
    const auto clip = rash::data::readAudio(argv[1]);
    std::cout << clip.sampleRate << " Hz, " << clip.frames << " frames, "
              << clip.channels << " channels\n";
}
```

```sh
c++ -std=c++20 -DRASH_ENABLE_FFMPEG_AUDIO -I. read_audio.cpp \
  $(pkg-config --cflags --libs libavformat libavcodec libavutil libswresample) -o read_audio
./read_audio track.m4a
```

If your build uses CMake, configure with `-DRASH_ENABLE_FFMPEG_AUDIO=ON` and link your target to `RASH::ffmpeg_audio`. You can also call the same function with `track.mp3` or an integer-PCM WAV. In a dataset subclass, return `rash::data::readAudio(paths[index])` from `fetch_item` after checking the manifest bounds.

## Batch audio as tensors

Use `TensorDataLoader` when you want `next()` to return a single `Tensor`. The dataset returns one decoded clip from `fetch_item()` as a `TensorMeta` with shape `{frames, channels}`. The loader wraps the stacked values in one `Tensor` and prepends the batch size, including when the final batch contains one clip. At EOF the loader returns a tensor with zero rows. For a dataset that already has tensors, see [batch existing tensors](06-batching.md#batch-existing-tensors).

```cpp
#include "rash/data/audio.hpp"
#include "rash/tensorDataLoader.hpp"

#include <iostream>

class AudioDataset final : public rash::TensorDataLoader {
   public:
    explicit AudioDataset(std::vector<std::filesystem::path> paths)
        : TensorDataLoader(2), paths_(std::move(paths)) {}

   private:
    std::optional<Sample> fetch_item(int index) override {
        const auto position = static_cast<std::size_t>(index);
        if (position >= paths_.size()) return std::nullopt;
        auto clip = rash::data::readAudio(paths_[position]);
        const auto limit = static_cast<std::size_t>((std::numeric_limits<int>::max)());
        if (clip.frames > limit || clip.channels > limit) {
            throw std::length_error("Audio dimensions exceed TensorMeta's index range");
        }
        return Sample(std::move(clip.samples),
                      {static_cast<int>(clip.frames), static_cast<int>(clip.channels)});
    }

    std::vector<std::filesystem::path> paths_;
};

int main(int argc, char** argv) {
    if (argc < 2) return 1;
    AudioDataset dataset(std::vector<std::filesystem::path>(argv + 1, argv + argc));
    while (true) {
        const auto batch = dataset.next();
        const int count = batch.size(0);
        if (count == 0) break;
        std::cout << count << " clips, " << batch.size(1) << " frames, "
                  << batch.size(2) << " channels\n";
    }
}
```

Save it as `batch_audio.cpp` and run from the repository root with the FFmpeg and OpenBLAS development packages installed.

```sh
make batch_audio.cpp \
  CPPFLAGS="-DRASH_ENABLE_FFMPEG_AUDIO $(pkg-config --cflags libavformat libavcodec libavutil libswresample)" \
  LDLIBS="$(pkg-config --libs libavformat libavcodec libavutil libswresample)"
./build/bin/batch_audio track.m4a track.m4a track.m4a
```

Choose a common sample rate, clip length, and channel count for training. Apply resampling, cropping, or padding in `fetch_item()` when the files differ. The loader checks matching sample shapes within each batch. The sample rate stays file metadata and is available before converting each clip.

## Prepare and augment samples

Call the transforms inside `fetch_item()` to prepare a sample before batching. Use fixed output sizes in both training and evaluation. Apply random transforms only for training.

The program below reads a PGM or PPM image, a PCM WAV clip, and the first line of a text file. It produces a 64 × 64 image, 4,000 audio frames at 16 kHz, and eight words. It uses area averaging when both image axes are at least 64 pixels, and bilinear interpolation for images that need enlargement. The optional `train` argument enables augmentation with a seeded engine.

```cpp
#include "rash/data/audio.hpp"
#include "rash/data/image.hpp"
#include "rash/data/text.hpp"

#include <iostream>
#include <random>
#include <string_view>
#include <utility>

int main(int argc, char** argv) {
    if (argc < 4 || argc > 5) return 1;
    const bool train = argc == 5 && std::string_view(argv[4]) == "train";
    std::mt19937 engine(42);

    const auto source = rash::data::readImage(argv[1]);
    using rash::data::ImageInterpolation;
    const auto resizeMode = source.height >= 64 && source.width >= 64
        ? ImageInterpolation::Area
        : ImageInterpolation::Bilinear;
    auto image = rash::data::resizeImage(source, 64, 64, resizeMode);
    if (train && std::bernoulli_distribution(0.5)(engine)) {
        image = rash::data::flipImage(std::move(image));
    }

    auto clip = rash::data::resampleAudio(rash::data::readWav(argv[2]), 16000);
    if (clip.frames > 4000) clip = rash::data::cropAudio(clip, 0, 4000);
    if (clip.frames < 4000) clip = rash::data::padAudio(std::move(clip), 4000);
    if (train) clip = rash::data::addAudioNoise(std::move(clip), 0.01, engine);

    rash::data::TextReader reader(argv[3]);
    const auto line = reader.next();
    if (!line) return 1;
    auto words = rash::data::splitWords(rash::data::normalizeText(*line, true));
    if (train) words = rash::data::dropWords(std::move(words), 0.1, engine);
    words = rash::data::resizeWords(std::move(words), 8);

    std::cout << image.channels << " x " << image.height << " x " << image.width << '\n';
    std::cout << clip.frames << " frames at " << clip.sampleRate << " Hz\n";
    std::cout << words.size() << " tokens\n";
}
```

Save the program as `augment_sample.cpp` and run it with your own files.

```sh
make augment_sample.cpp
./build/bin/augment_sample sample.ppm clip.wav notes.txt train
```

For an RGB PPM, the output dimensions are:

```text
3 x 64 x 64
4000 frames at 16000 Hz
8 tokens
```

### Image transforms

![The same arrow after nearest and bilinear resizing, cropping, horizontal and vertical flips, expanded and fixed-canvas rotation, and a brightness and contrast adjustment.](../diagrams/augment-image.svg)

Each panel starts from the original image, and sizes are shown as height × width. Nearest-neighbor selects an existing pixel. Bilinear blends neighboring pixels. Apply the same geometry with nearest-neighbor sampling to segmentation masks so class values stay intact. Rotation can expand the canvas or crop to the original size. Pixels beyond the source use the fill value.

### Audio transforms

![Waveforms show the original clip, cropping and padding, a time shift, downsampled points, half gain, and Gaussian noise.](../diagrams/augment-audio.svg)

The dashed line is the original waveform wherever it is overlaid. Cropping removes frames and padding appends silence. A positive shift delays the signal while keeping the clip length. The resampling panel zooms in on a two-millisecond window so you can see the larger spacing between samples at 4 kHz. Gain changes amplitude. Noise introduces variation, including in silent portions of the clip.

### Text transforms

![A raw line becomes four normalized words. Separate examples drop a word, swap adjacent words, truncate the list, and add a padding token.](../diagrams/augment-text.svg)

The illustrated token deletion and swap are example outcomes. In a training pipeline, choose any random text changes before padding or truncating to the target length. Then map the resulting tokens to IDs before building a tensor. [Transform API](../api/file-readers.md#dataset-transforms)
