# File readers and transforms

[API reference](../api.md) · [Quickstart](../quickstart.md)

## File readers

These file readers live in `rash::data`. Include a narrow header to use one independently, or use `rash/rash.hpp` to combine built-in readers with tensors and layers.

| Header | Entry point | Result |
| --- | --- | --- |
| `rash/data/csv.hpp` | `CsvReader(path, delimiter = ',', hasHeader = false)` | `next()` and `read(index)` return an optional row of strings. Quoted fields may contain delimiters, escaped quotes, and newlines. A UTF-8 BOM is skipped. `header()` exposes the optional header row. Pass `CsvReader::Columns` as a fourth argument to select fields. |
| `rash/data/parquet.hpp` with `RASH_ENABLE_PARQUET` | `ParquetReader(path, columns = std::nullopt, chunkRows = 1024)` | Streams selected columns as optional typed rows or numeric `TensorMeta` samples. |
| `rash/data/text.hpp` | `TextReader(path)` | `next()` and `read(index)` return an optional string. LF and CRLF are accepted, blank lines are preserved, and other bytes pass through unchanged. |
| `rash/data/image.hpp` | `readImage(path)` | An image from binary PGM (P5) or PPM (P6), with `height`, `width`, `channels`, and 8-bit `pixels` in `C × H × W` order. Each RGB channel occupies one contiguous row-major plane. Source samples up to 16 bits are scaled to 0–255. |
| `rash/data/audio.hpp` | `readWav(path)` | A RIFF/WAVE integer-PCM clip with `sampleRate`, `frames`, `channels`, and interleaved `samples` as doubles in `[-1, 1)`. Supports 8-, 16-, 24-, and 32-bit PCM. |
| `rash/data/audio.hpp` with `RASH_ENABLE_FFMPEG_AUDIO` | `readAudio(path)` | The same `Audio` structure from `.wav`, `.mp3`, or `.m4a` (AAC or ALAC). The file extension selects the reader, ignoring case. |

File readers accept `std::filesystem::path`. CSV and text return `std::nullopt` at EOF and support `reset()`. Their `read(int index)` accepts a zero-based index and scans from the current position. An earlier index rewinds the reader. This keeps memory independent of the number of records. Use sequential indexing for training without repeated file scans.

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

Configure CMake with `-DRASH_ENABLE_PARQUET=ON` and link the consuming target to `RASH::parquet`. Install the Apache Arrow and Parquet C++ libraries with their development headers and CMake packages. RASH requires Arrow 21 or newer. Arrow 21 and 22 can be used with C++17, and Arrow 23 or later requires C++20 for targets that link the reader. See the [Arrow C++ language requirements](https://arrow.apache.org/docs/cpp/conventions.html#language-version).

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

| Call | Parameters and constraints | Result |
| --- | --- | --- |
| `ParquetReader(path, columns, chunkRows)` | Local file path. Omit `columns` for schema order, or supply unique, unambiguous top-level names in the desired order. `chunkRows` must be positive. | A reader over one file. Unselected columns are skipped. |
| `next()`, `read(index)` | Sequential or zero-based, nonnegative row index. Indexed reads set the next row to `index + 1` on success. | `std::optional<Row>`, with `std::nullopt` at or past EOF. Every returned value is owned by the row. |
| `nextTensor()`, `readTensor(index)` | The selected columns must be numeric or boolean and every value in the returned row must be present. | `std::optional<TensorMeta>` with shape `{columns}` and doubles in projection order. Large integers can lose precision during conversion to doubles. |
| `columns()`, `rowCount()`, `reset()` | Take no arguments. | Selected column names by reference, total file rows as `std::int64_t`, or rewind to row zero. |

Rows represent nulls as `std::monostate`, booleans as `bool`, signed and unsigned integers as `std::int64_t` and `std::uint64_t`, float and double values as `double`, and UTF-8 and binary values as `std::string`. Dictionary-encoded values are returned using their decoded type. The installed Arrow and Parquet libraries supply compression codecs. Selecting nested, temporal, or decimal columns raises `std::invalid_argument`. Invalid selections also raise `std::invalid_argument`. File errors and nulls in tensor rows raise `std::runtime_error`. A failed tensor conversion leaves the next row unchanged.

The reader uses file metadata to seek directly to the target row group and keeps one decoded Arrow record batch at a time. Arrow may use additional page and codec buffers. Within a group, reaching a row beyond the cached batch decodes the intervening selected batches. See the [Parquet batching example](../tutorials/07-dataset-files.md#batch-parquet-rows).

## Dataset transforms

Apply transforms inside `fetch_item()` after decoding a sample. The functions live in `rash::data` and use the same headers as their file readers.

Image sizes must be positive. Crop coordinates are zero-based, and the rectangle must be inside the image. Rotation angles, brightness, and contrast must be finite, and contrast must be nonnegative. Image functions return an `Image`. Resize and crop change spatial dimensions while preserving the channel count.

Audio crops take an in-bounds start and frame count. Padding takes the final frame count, which must be at least the original length. Sample rates must be positive, fill values finite, and gain and noise deviation finite and nonnegative. Audio functions return an `Audio` with the same channel count.

Text operations return either an owning string or a vector of tokens. The drop probability is in `[0, 1]`. The random transforms take an engine by reference and advance it when they sample.

| Data | Function and parameters | Result and constraints |
| --- | --- | --- |
| Image | `resizeImage(image, height, width, method = Bilinear)` | Nearest and Bilinear resample pixel centers. `ImageInterpolation::Area` averages source pixels by their overlap with each destination pixel. Area is available for resize. |
| Image | `rotateImage(image, degrees, expand = true, fill = 0, method = Bilinear)` | Rotates counterclockwise for positive angles. A fixed canvas is useful when every sample must have the same shape. |
| Image | `cropImage(image, top, left, height, width)`, `flipImage(image, horizontal = true, vertical = false)` | Crops an in-bounds rectangle or mirrors the selected axes. |
| Image | `adjustImage(image, brightness, contrast = 1)` | Adds brightness in byte units, scales contrast around 127.5, and clips the result to 0–255. |
| Audio | `resampleAudio(clip, sampleRate)` | Converts sample rate per channel. Uses linear interpolation when upsampling and a weighted box average when downsampling. |
| Audio | `cropAudio(clip, startFrame, frames)`, `padAudio(clip, frames, fill = 0)`, `shiftAudio(clip, offset, fill = 0)` | Operates on whole interleaved frames. Padding extends the end. Positive shifts delay the signal and keep the original frame count. |
| Audio | `gainAudio(clip, gain)`, `addAudioNoise(clip, standardDeviation, engine)` | Scales amplitude or adds Gaussian noise to the samples. Amplitudes remain doubles with no clipping step. |
| Text | `normalizeText(text, lowercase = false)`, `splitWords(text)`, `joinWords(words)` | Normalizes ASCII whitespace, optionally lowercases ASCII letters, or splits and joins whitespace-delimited tokens. UTF-8 bytes in each token are preserved. |
| Text | `resizeWords(words, size, padding = "<pad>")`, `dropWords(words, probability, engine)`, `swapAdjacentWords(words, engine)` | Truncates or pads a token list, drops tokens independently, or swaps one randomly selected adjacent pair. |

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
