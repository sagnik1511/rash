# File readers and transforms

[API reference](../api.md) · [Quickstart](../quickstart.md)

## File readers

These file readers live in `rash::data`. Include `rash/data/csv.hpp`, `rash/data/text.hpp`, `rash/data/image.hpp`, or `rash/data/audio.hpp` for the corresponding examples. Use `rash/rash.hpp` to combine readers with tensors and layers.

### `CsvReader(path, delimiter = ',', hasHeader = false, columns = std::nullopt)`

**Parameters** `path` names a local CSV. `delimiter` separates fields. Set `hasHeader` to consume the first record as headings. `columns` optionally lists zero-based fields in requested order, with repeats allowed.

**Returns** A reader. Quoted fields can contain separators, quotes, and newlines. A UTF-8 BOM is skipped.

```cpp
rash::data::CsvReader csv("samples.csv", ',', true);
```

### `CsvReader::next(), read(index), header(), reset()`

**Parameters** `index` is a nonnegative, zero-based data record number. The other calls take no arguments.

**Returns** `next()` and `read()` return optional rows of owning strings. `header()` returns the stored optional header by reference. `reset()` returns `void` and rewinds.

```cpp
rash::data::CsvReader csv("samples.csv", ',', true);
const auto& headings = csv.header();
auto first = csv.next();
auto third = csv.read(2);
csv.reset();
```

### `TextReader(path), next(), read(index), reset()`

**Parameters** `path` is a local text file and `index` is zero-based. `next()` and `reset()` take no arguments.

**Returns** The constructor opens the file. Reads return an owning optional string. Blank lines remain empty strings, LF and CRLF are recognized, and EOF gives `std::nullopt`. `reset()` returns `void` and rewinds.

```cpp
rash::data::TextReader lines("notes.txt");
auto first = lines.next();
auto third = lines.read(2);
lines.reset();
```

### `readImage(path)`

**Parameters** `path` names a binary PGM (P5) or PPM (P6) file.

**Returns** An `Image` with height, width, channels, and uint8 pixels in `C × H × W` order. Source samples up to 16 bits are scaled to 0–255.

```cpp
auto image = rash::data::readImage("sample.ppm");
```

### `readStbImage(path, requestedChannels = 0)`

**Parameters** `path` names an image supported by the optional stb adapter. Zero keeps the source channel count. Request 1–4 for gray, gray with alpha, RGB, or RGBA.

**Returns** An `Image` in the same channel-first layout as `readImage()`.

```cpp
auto rgb = rash::data::readStbImage("sample.png", 3);
```

### `readWav(path)`

**Parameters** `path` names a RIFF/WAVE integer-PCM file with 8-, 16-, 24-, or 32-bit samples.

**Returns** An `Audio` with sample rate, frame count, channel count, and interleaved doubles in `[-1, 1)`.

```cpp
auto wav = rash::data::readWav("sample.wav");
```

### `readAudio(path)`

**Parameters** `path` has a `.wav`, `.mp3`, or `.m4a` extension. The compressed formats use the optional FFmpeg adapter.

**Returns** An `Audio` with the decoded sample rate and interleaved channels. Lossy samples can include padding or peaks outside the nominal range.

```cpp
auto clip = rash::data::readAudio("sample.m4a");
```

Reader paths use `std::filesystem::path`. CSV and text return `std::nullopt` at EOF and support `reset()`. Their `read(int index)` accepts a zero-based index and scans from the current position. An earlier index rewinds the reader. This keeps memory independent of the number of records. Use sequential indexing for training without repeated file scans.

CSV column selection applies to the header and every returned row. Indices are zero-based. Requested order and repeated indices are preserved. An empty `CsvReader::Columns{}` validates records and returns an empty row for each one. A requested column missing from the header or a returned record raises `std::runtime_error`. Skipped rows and unselected fields still undergo CSV syntax validation, including quote and multiline handling. Indexed text reads reuse one buffer for skipped lines and preserve the bytes of the returned line.

For JPEG and PNG, define `RASH_ENABLE_STB_IMAGE` for the target, supply `stb_image.h` on its include path, and use `readStbImage(path, requestedChannels = 0)` from `rash/data/image.hpp`. Define `STB_IMAGE_IMPLEMENTATION` before the first inclusion of the RASH image header in exactly one source file. Channel count zero uses the decoded source channel count. Values 1–4 request grayscale, grayscale with alpha, RGB, or RGBA. The result uses the same `C × H × W` layout. [Upstream stb_image header](https://github.com/nothings/stb/blob/master/stb_image.h)

The optional `readAudio()` function uses FFmpeg 5.1 or newer for MP3 and M4A. The CMake target `RASH::ffmpeg_audio` supplies the feature definition and links the codec libraries. It preserves the decoded sample rate and channel order and returns interleaved doubles. Lossy decoding can leave encoder padding at the end of a clip or produce peaks outside the nominal −1 to 1 range. The output reflects the decoded samples without clipping. See the [audio setup](../tutorials/07-dataset-files.md#read-mp3-and-m4a) for linking.

Each image call decodes a single image and each audio call decodes an entire clip. CSV fields and text are kept as strings. Each reader reports file or format errors with an exception. See the [file-loading tutorial](../tutorials/07-dataset-files.md) for using the readers inside `fetch_item`.

### Read selected CSV fields

```cpp
rash::data::CsvReader reader("samples.csv", ',', true, rash::data::CsvReader::Columns{0, 2});
if (auto row = reader.read(0)) {
    const auto& first = (*row)[0];  // Column 0 from the first data record
    const auto& third = (*row)[1];  // Column 2 from the same record
}
```

For a header `path,split,label` followed by `image.pgm,train,cat`, this read returns `{"image.pgm", "cat"}`. With `hasHeader = true`, `header()` contains the corresponding selected names and record index zero refers to the first data row. Use `TextReader::read(0)` for the first line of a text file.

### Read Parquet columns

Include `rash/data/parquet.hpp`. On macOS with Homebrew, install the C++ packages with `brew install apache-arrow`. For a custom installation, set `CMAKE_PREFIX_PATH` to its prefix. Configure CMake with `-DRASH_ENABLE_PARQUET=ON` and link the consuming target to `RASH::parquet`. Install the Apache Arrow and Parquet C++ libraries with their development headers and CMake packages. RASH requires Arrow 21 or newer. Arrow 21 and 22 can be used with C++17, and Arrow 23 or later requires C++20 for targets that link the reader. See the [Arrow C++ language requirements](https://arrow.apache.org/docs/cpp/conventions.html#language-version).

```cpp
#include "rash/data/parquet.hpp"

// Inside a function
using rash::data::ParquetReader;
ParquetReader reader("samples.parquet", ParquetReader::Columns{"text", "label"});
if (auto row = reader.read(0)) {
    if (const auto* text = std::get_if<std::string>(&row->at(0))) {
        // Use *text as an owning string from the first row.
    }
}
```

#### `ParquetReader(path, columns = std::nullopt, chunkRows = 1024)`

**Parameters** Use a local file, optional unique and unambiguous top-level column names in projection order, and a positive chunk size. Omit columns for schema order.

**Returns** A reader that decodes only the selected columns.

```cpp
rash::data::ParquetReader reader("samples.parquet", rash::data::ParquetReader::Columns{"label"});
```

#### `next(), read(index)`

**Parameters** `read()` takes a nonnegative, zero-based row index. `next()` takes no arguments.

**Returns** An owning `std::optional<Row>` or `std::nullopt` at or past EOF. A successful indexed read sets the next row to `index + 1`.

```cpp
rash::data::ParquetReader reader("samples.parquet");
auto first = reader.next();
auto tenth = reader.read(9);
```

#### `nextTensor(), readTensor(index)`

**Parameters** Select numeric or Boolean columns with no null cells in the requested row. `index` is zero-based.

**Returns** An optional `TensorMeta` of shape `{columns}` holding doubles in projection order. Large integers can lose precision. A failed conversion leaves the cursor unchanged.

```cpp
rash::data::ParquetReader reader("samples.parquet", rash::data::ParquetReader::Columns{"label"});
auto first = reader.nextTensor();
auto tenth = reader.readTensor(9);
```

#### `columns(), rowCount(), reset()`

**Parameters** These calls take no arguments.

**Returns** `columns()` returns the selected names by reference. `rowCount()` returns the total file rows as `std::int64_t`. `reset()` returns `void` and sets the next row to zero.

```cpp
rash::data::ParquetReader reader("samples.parquet");
const auto& selected = reader.columns();
auto total = reader.rowCount();
reader.reset();
```

Rows represent nulls as `std::monostate`, booleans as `bool`, signed and unsigned integers as `std::int64_t` and `std::uint64_t`, float and double values as `double`, and UTF-8 and binary values as `std::string`. Dictionary-encoded values are returned using their decoded type. The installed Arrow and Parquet libraries supply compression codecs. Selecting nested, temporal, or decimal columns raises `std::invalid_argument`. Invalid selections also raise `std::invalid_argument`. File errors and nulls in tensor rows raise `std::runtime_error`. A failed tensor conversion leaves the next row unchanged.

The reader uses file metadata to seek directly to the target row group and keeps one decoded Arrow record batch at a time. Arrow may use additional page and codec buffers. Within a group, reaching a row beyond the cached batch decodes the intervening selected batches. See the [Parquet batching example](../tutorials/07-dataset-files.md#batch-parquet-rows).

## Text tokenization

Include `rash/data/tokenizer.hpp` or `rash/rash.hpp`. The tokenizer uses the
C++17 standard library and is available in the default build.

### `TextTokenizer::train(documents, vocabularySize = 2048)`

**Parameters** A vector of strings containing at least one nonempty document. The target must fit an `int` and leave room for 256 byte IDs.

**Returns** A tokenizer with learned byte-pair merges. The final vocabulary can be smaller than the target.

```cpp
auto tokenizer = rash::data::TextTokenizer::train({"aaaa", "aaaa"}, 258);
```

### `encode(text), decode(ids)`

**Parameters** `text` is a `std::string_view`. For decoding, supply IDs from the same vocabulary. An invalid ID raises `std::invalid_argument`.

**Returns** `encode()` returns a vector of unsigned 32-bit IDs. `decode()` returns an owning string, preserving the encoded bytes, including UTF-8 and whitespace.

```cpp
auto tokenizer = rash::data::TextTokenizer::train({"aaaa", "aaaa"}, 258);
auto ids = tokenizer.encode("aaaa!");  // {257, 33}
auto text = tokenizer.decode(ids);    // "aaaa!"
```

### `vocabularySize()`

**Parameters** Takes no arguments.

**Returns** The number of IDs as an `int`, suitable for an embedding vocabulary size.

```cpp
auto tokenizer = rash::data::TextTokenizer::train({"aaaa", "aaaa"}, 258);
int vocabulary = tokenizer.vocabularySize();  // 258
```

### `save(path), TextTokenizer::load(path)`

**Parameters** A local path for RASH’s versioned `.bpe` file. File and format errors raise exceptions.

**Returns** `save()` returns `void`. `load()` returns a tokenizer with the same ordered merge rules and IDs.

```cpp
auto tokenizer = rash::data::TextTokenizer::train({"aaaa", "aaaa"}, 258);
tokenizer.save("tokenizer.bpe");
auto restored = rash::data::TextTokenizer::load("tokenizer.bpe");
```

RASH groups byte runs using ASCII letter, digit, whitespace, and punctuation
boundaries. It groups non-ASCII bytes with text and caps each piece at 128 bytes.
BPE merges stay within a piece. The model starts with all 256 byte IDs and
learns pairs occurring at least twice, with a fixed tie-break by ID.
Choose normalization and dataset-specific cleanup before calling the tokenizer.
See the [tokenization example](../tutorials/07-dataset-files.md#train-a-text-tokenizer).

## Dataset transforms

Apply transforms inside `fetch_item()` after decoding a sample. The functions live in `rash::data` and use the same headers as their file readers.

Image sizes must be positive. Crop coordinates are zero-based, and the rectangle must be inside the image. Rotation angles, brightness, and contrast must be finite, and contrast must be nonnegative. Image functions return an `Image`. Resize and crop change spatial dimensions while preserving the channel count.

Audio crops take an in-bounds start and frame count. Padding takes the final frame count, which must be at least the original length. Sample rates must be positive, fill values finite, and gain and noise deviation finite and nonnegative. Audio functions return an `Audio` with the same channel count.

Text operations return either an owning string or a vector of tokens. The drop probability is in `[0, 1]`. The random transforms take an engine by reference and advance it when they sample.

### Image transforms

#### `resizeImage(image, height, width, method = Bilinear)`

**Parameters** Positive output dimensions. Select Nearest, Bilinear, or Area. Area averages source pixels by coverage.

**Returns** An image with the requested dimensions and original channel count.

```cpp
auto image = rash::data::readImage("sample.ppm");
auto result = rash::data::resizeImage(image, 32, 32, rash::data::ImageInterpolation::Area);
```

#### `rotateImage(image, degrees, expand = true, fill = 0, method = Bilinear)`

**Parameters** A finite angle in degrees, positive counterclockwise. `expand` chooses whether to grow the canvas. `fill` supplies the byte value outside the source. Use nearest or bilinear interpolation.

**Returns** An image on the original or expanded canvas.

```cpp
auto image = rash::data::readImage("sample.ppm");
auto result = rash::data::rotateImage(image, 15.0, false, 0);
```

#### `cropImage(image, top, left, height, width)`

**Parameters** Zero-based coordinates and positive dimensions entirely inside the source.

**Returns** An image with the requested rectangle in every channel.

```cpp
auto image = rash::data::readImage("sample.ppm");
auto result = rash::data::cropImage(image, 0, 0, 1, 1);
```

#### `flipImage(image, horizontal = true, vertical = false)`

**Parameters** Choose which spatial axes to mirror.

**Returns** An image of the same shape with reflected pixels.

```cpp
auto image = rash::data::readImage("sample.ppm");
auto result = rash::data::flipImage(image, true, false);
```

#### `adjustImage(image, brightness, contrast = 1)`

**Parameters** Finite brightness in byte units and finite nonnegative contrast. Contrast is scaled around 127.5.

**Returns** An image with adjusted samples clipped to 0–255.

```cpp
auto image = rash::data::readImage("sample.ppm");
auto result = rash::data::adjustImage(image, 5.0, 1.1);
```

### Audio transforms

#### `resampleAudio(clip, sampleRate)`

**Parameters** A positive target rate. Upsampling is linear and downsampling uses a weighted box average.

**Returns** An audio at the requested rate with the same channels.

```cpp
auto clip = rash::data::readWav("sample.wav");
auto result = rash::data::resampleAudio(clip, 16000);
```

#### `cropAudio(clip, startFrame, frames)`

**Parameters** A zero-based start and frame count within the clip.

**Returns** An audio containing the selected frames.

```cpp
auto clip = rash::data::readWav("sample.wav");
auto result = rash::data::cropAudio(clip, 0, clip.frames / 2);
```

#### `padAudio(clip, frames, fill = 0)`

**Parameters** Final frame count at least the original length, and a finite fill sample.

**Returns** An audio extended at the end.

```cpp
auto clip = rash::data::readWav("sample.wav");
auto result = rash::data::padAudio(clip, clip.frames + 10);
```

#### `shiftAudio(clip, offset, fill = 0)`

**Parameters** A signed offset in frames and a finite fill sample. Positive offsets delay the signal.

**Returns** An audio of the original length with whole frames shifted.

```cpp
auto clip = rash::data::readWav("sample.wav");
auto result = rash::data::shiftAudio(clip, 10);
```

#### `gainAudio(clip, gain)`

**Parameters** A finite nonnegative amplitude multiplier.

**Returns** An audio with scaled doubles and no clipping.

```cpp
auto clip = rash::data::readWav("sample.wav");
auto result = rash::data::gainAudio(clip, 0.5);
```

#### `addAudioNoise(clip, standardDeviation, engine)`

**Parameters** A finite nonnegative Gaussian deviation and a random engine passed by reference.

**Returns** An audio with noise added and the same shape.

```cpp
auto clip = rash::data::readWav("sample.wav");
std::mt19937 rng(42);
auto result = rash::data::addAudioNoise(clip, 0.01, rng);
```

### Text transforms

#### `normalizeText(text, lowercase = false)`

**Parameters** Input text and an optional flag to lowercase ASCII letters.

**Returns** A string with ASCII whitespace normalized and the other bytes preserved.

```cpp
auto result = rash::data::normalizeText("  TWO   words  ", true);
```

#### `splitWords(text), joinWords(words)`

**Parameters** Pass text to split on whitespace, or a vector of strings to join with spaces.

**Returns** A vector of words or an owning string.

```cpp
auto words = rash::data::splitWords("two words");
auto line = rash::data::joinWords(words);  // "two words"
```

#### `resizeWords(words, size, padding = "<pad>")`

**Parameters** A word vector, requested output count, and optional padding string.

**Returns** A vector truncated or padded to the requested count.

```cpp
auto result = rash::data::resizeWords({"a", "b"}, 3);
```

#### `dropWords(words, probability, engine)`

**Parameters** Words, probability in `[0, 1]`, and a random engine by reference.

**Returns** A word vector with independently selected words removed.

```cpp
std::mt19937 rng(42);
auto result = rash::data::dropWords({"a", "b"}, 0.25, rng);
```

#### `swapAdjacentWords(words, engine)`

**Parameters** Words and a random engine by reference.

**Returns** A word vector with one randomly selected adjacent pair swapped when at least two words exist.

```cpp
std::mt19937 rng(42);
auto result = rash::data::swapAdjacentWords({"a", "b"}, rng);
```

```cpp
auto words = rash::data::splitWords(rash::data::normalizeText("  TWO   words  ", true));
auto tokens = rash::data::resizeWords(words, 3);  // {"two", "words", "<pad>"}
```

```cpp
auto image = rash::data::readImage("sample.ppm");
auto pixels = rash::data::resizeImage(image, 32, 32, rash::data::ImageInterpolation::Area);
auto clip = rash::data::readWav("sample.wav");
auto samples = rash::data::resampleAudio(clip, 16000);
```

For decoded media, `resizeImage(image, 32, 32)` returns 32 × 32 pixels per channel, and `resampleAudio(clip, 16000)` returns an interleaved clip at 16 kHz with the same channels.

Images stay in `C × H × W` order. Audio stays interleaved as `{frames, channels}`. Configure augmentation inside the dataset so the same reader can supply training and evaluation samples. [Runnable preprocessing and augmentation example](../tutorials/07-dataset-files.md#prepare-and-augment-samples) · [Image examples](../tutorials/07-dataset-files.md#image-transforms) · [Audio waveforms](../tutorials/07-dataset-files.md#audio-transforms) · [Text examples](../tutorials/07-dataset-files.md#text-transforms)
