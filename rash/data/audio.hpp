#ifndef RASH_DATA_AUDIO_HPP
#define RASH_DATA_AUDIO_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef RASH_ENABLE_FFMPEG_AUDIO
#include <cerrno>
#include <cctype>
#include <memory>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libswresample/swresample.h>
}
#endif

namespace rash::data {

struct Audio {
    std::uint32_t sampleRate;
    std::size_t frames;
    std::size_t channels;
    // Frame-major interleaved channels. Integer PCM WAV decodes to [-1, 1).
    std::vector<double> samples;
};

namespace detail {

inline std::uint32_t wavLittleEndian(const unsigned char* bytes, std::size_t count) {
    std::uint32_t value = 0;
    for (std::size_t i = 0; i < count; ++i) {
        value |= static_cast<std::uint32_t>(bytes[i]) << (8 * i);
    }
    return value;
}

} // namespace detail

// Read one little-endian RIFF/WAVE file containing uncompressed integer PCM.
inline Audio readWav(const std::filesystem::path& path) {
    const auto error = [&](const char* message) {
        return std::runtime_error("WAV file " + path.string() + ": " + message);
    };
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) throw error("could not open");
    const std::streamoff fileSize = input.tellg();
    if (fileSize < 12) throw error("incomplete RIFF header");
    const auto seek = [&](std::uint64_t position) {
        if (!input.seekg(static_cast<std::streamoff>(position))) throw error("could not seek");
    };
    const auto read = [&](unsigned char* buffer, std::size_t size) {
        if (!input.read(reinterpret_cast<char*>(buffer), static_cast<std::streamsize>(size))) {
            throw error("unexpected end of file or read error");
        }
    };
    const auto littleEndian = detail::wavLittleEndian;

    seek(0);
    std::array<unsigned char, 12> riff;
    read(riff.data(), riff.size());
    if (std::memcmp(riff.data(), "RIFF", 4) != 0 ||
        std::memcmp(riff.data() + 8, "WAVE", 4) != 0) {
        throw error("expected a little-endian RIFF/WAVE file");
    }
    const std::uint64_t riffEnd = 8ULL + littleEndian(riff.data() + 4, 4);
    if (riffEnd < riff.size() || riffEnd > static_cast<std::uint64_t>(fileSize)) {
        throw error("invalid RIFF size");
    }

    std::uint32_t sampleRate = 0;
    std::size_t channels = 0;
    std::size_t bytesPerSample = 0;
    std::uint64_t dataOffset = 0;
    std::uint32_t dataSize = 0;
    for (std::uint64_t position = riff.size(); position < riffEnd;) {
        std::array<unsigned char, 8> chunk;
        if (riffEnd - position < chunk.size()) throw error("incomplete chunk header");
        read(chunk.data(), chunk.size());
        const std::uint32_t size = littleEndian(chunk.data() + 4, 4);
        const std::uint64_t payload = position + chunk.size();
        const auto payloadEnd = payload + size;
        const bool isData = std::memcmp(chunk.data(), "data", 4) == 0;
        // Some WAV exporters omit the pad byte for the final data chunk.
        const auto nextChunk = isData && payloadEnd == riffEnd ? payloadEnd
                                                             : payloadEnd + (size % 2U);
        if (nextChunk > riffEnd) throw error("chunk extends past the RIFF boundary");

        if (std::memcmp(chunk.data(), "fmt ", 4) == 0) {
            std::array<unsigned char, 16> format;
            if (bytesPerSample || size < format.size()) throw error("invalid format chunk");
            read(format.data(), format.size());
            const auto encoding = littleEndian(format.data(), 2);
            if (encoding != 1) throw error("expected integer PCM encoding");

            channels = littleEndian(format.data() + 2, 2);
            sampleRate = littleEndian(format.data() + 4, 4);
            const auto byteRate = littleEndian(format.data() + 8, 4);
            const auto blockAlign = littleEndian(format.data() + 12, 2);
            const auto bits = littleEndian(format.data() + 14, 2);
            if (bits != 8 && bits != 16 && bits != 24 && bits != 32) {
                throw error("expected 8-, 16-, 24-, or 32-bit samples");
            }
            bytesPerSample = bits / 8;
            if (!channels || !sampleRate || blockAlign != channels * bytesPerSample ||
                byteRate != static_cast<std::uint64_t>(sampleRate) * blockAlign) {
                throw error("inconsistent sample rate or frame size");
            }
        } else if (isData) {
            if (!bytesPerSample || dataOffset) throw error("invalid data chunk");
            dataOffset = payload;
            dataSize = size;
        }

        position = nextChunk;
        if (position < riffEnd) seek(position);
    }
    if (!dataOffset) throw error("missing data chunk");
    const std::size_t frameSize = channels * bytesPerSample;
    if (dataSize % frameSize != 0) throw error("data ends in a partial frame");

    Audio audio{sampleRate, dataSize / frameSize, channels, {}};
    const std::size_t sampleCount = dataSize / bytesPerSample;
    if (sampleCount > audio.samples.max_size()) throw error("sample count exceeds storage limit");
    audio.samples.reserve(sampleCount);
    seek(dataOffset);

    // Work in whole samples, using bounded scratch space even for long clips.
    std::array<unsigned char, 16 * 1024> buffer;
    const std::size_t samplesPerRead = buffer.size() / bytesPerSample;
    const auto halfRange = std::int64_t{1} << (8 * bytesPerSample - 1);
    const double scale = 1.0 / static_cast<double>(halfRange);
    for (std::size_t remaining = sampleCount; remaining;) {
        const auto count = std::min(remaining, samplesPerRead);
        const auto byteCount = count * bytesPerSample;
        read(buffer.data(), byteCount);
        for (std::size_t offset = 0; offset < byteCount; offset += bytesPerSample) {
            const std::int64_t raw = littleEndian(buffer.data() + offset, bytesPerSample);
            const std::int64_t value = bytesPerSample == 1 ? raw - halfRange
                                      : raw < halfRange   ? raw
                                                          : raw - 2 * halfRange;
            audio.samples.push_back(static_cast<double>(value) * scale);
        }
        remaining -= count;
    }
    return audio;
}

namespace detail {

inline std::size_t audioSampleCount(std::size_t frames, std::size_t channels) {
    if (channels == 0) throw std::invalid_argument("Audio must have at least one channel");
    if (frames > std::vector<double>().max_size() / channels) {
        throw std::length_error("Audio sample count exceeds the storage limit");
    }
    return frames * channels;
}

inline void validateAudio(const Audio& audio) {
    if (audio.sampleRate == 0 || audio.samples.size() != audioSampleCount(audio.frames, audio.channels)) {
        throw std::invalid_argument("Audio sample count, channels, or sample rate are invalid");
    }
}

}  // namespace detail

/// Copy a frame range and preserve the original sample rate and channel count.
inline Audio cropAudio(const Audio& audio, std::size_t startFrame, std::size_t frames) {
    detail::validateAudio(audio);
    if (startFrame > audio.frames || frames > audio.frames - startFrame) {
        throw std::out_of_range("Audio crop lies outside the clip");
    }
    const auto start = audio.samples.begin() + startFrame * audio.channels;
    return {audio.sampleRate, frames, audio.channels,
            std::vector<double>(start, start + frames * audio.channels)};
}

/// Extend the clip at the end with the same fill value in each channel.
inline Audio padAudio(Audio audio, std::size_t frames, double fill = 0.0) {
    detail::validateAudio(audio);
    if (frames < audio.frames || !std::isfinite(fill)) {
        throw std::invalid_argument("Audio padding must extend the clip and use a finite value");
    }
    audio.samples.resize(detail::audioSampleCount(frames, audio.channels), fill);
    audio.frames = frames;
    return audio;
}

/// Shift the clip by whole frames. Positive offsets delay the signal.
inline Audio shiftAudio(const Audio& audio, std::ptrdiff_t offset, double fill = 0.0) {
    detail::validateAudio(audio);
    if (!std::isfinite(fill)) throw std::invalid_argument("Audio shift fill must be finite");
    if (offset == 0) return audio;
    const auto distance = offset < 0 ? static_cast<std::size_t>(-(offset + 1)) + 1
                                     : static_cast<std::size_t>(offset);
    auto shifted = Audio{audio.sampleRate, audio.frames, audio.channels,
                         std::vector<double>(audio.samples.size(), fill)};
    if (distance < audio.frames) {
        const auto skip = distance * audio.channels;
        std::copy_n(audio.samples.begin() + (offset < 0 ? skip : 0),
                    audio.samples.size() - skip, shifted.samples.begin() + (offset > 0 ? skip : 0));
    }
    return shifted;
}

/// Convert the sample rate using linear interpolation or a box average when downsampling.
inline Audio resampleAudio(const Audio& audio, std::uint32_t sampleRate) {
    detail::validateAudio(audio);
    if (sampleRate == 0) throw std::invalid_argument("Target audio sample rate must be positive");
    if (sampleRate == audio.sampleRate) return audio;
    if (audio.frames == 0) return {sampleRate, 0, audio.channels, {}};

    const long double frames = static_cast<long double>(audio.frames) * sampleRate / audio.sampleRate;
    const long double rounded = std::max(1.0L, std::round(frames));
    if (rounded > static_cast<long double>(audio.samples.max_size() / audio.channels)) {
        throw std::length_error("Resampled audio exceeds the storage limit");
    }
    Audio output{sampleRate, static_cast<std::size_t>(rounded), audio.channels, {}};
    output.samples.resize(detail::audioSampleCount(output.frames, output.channels));
    const double stride = static_cast<double>(audio.sampleRate) / sampleRate;
    if (stride < 1) {
        for (std::size_t frame = 0; frame < output.frames; ++frame) {
            const auto position = std::min(frame * stride, static_cast<double>(audio.frames - 1));
            const auto left = std::min(static_cast<std::size_t>(position), audio.frames - 1);
            const auto right = std::min(left + 1, audio.frames - 1);
            const auto fraction = position - left;
            for (std::size_t channel = 0; channel < audio.channels; ++channel) {
                const auto first = audio.samples[left * audio.channels + channel];
                const auto second = audio.samples[right * audio.channels + channel];
                output.samples[frame * audio.channels + channel] = first + fraction * (second - first);
            }
        }
    } else {
        for (std::size_t frame = 0; frame < output.frames; ++frame) {
            const auto left = frame * stride;
            const auto right = std::min((frame + 1) * stride, static_cast<double>(audio.frames));
            auto* samples = output.samples.data() + frame * audio.channels;
            const auto invWidth = 1.0 / (right - left);
            const auto end = std::min(audio.frames, static_cast<std::size_t>(std::ceil(right)));
            for (auto index = static_cast<std::size_t>(left); index < end; ++index) {
                const auto weight = (std::min(right, index + 1.0) -
                                     std::max(left, static_cast<double>(index))) * invWidth;
                const auto* source = audio.samples.data() + index * audio.channels;
                for (std::size_t channel = 0; channel < audio.channels; ++channel) {
                    samples[channel] += source[channel] * weight;
                }
            }
        }
    }
    return output;
}

/// Multiply the amplitudes by a finite nonnegative gain.
inline Audio gainAudio(Audio audio, double gain) {
    detail::validateAudio(audio);
    if (!std::isfinite(gain) || gain < 0) throw std::invalid_argument("Audio gain must be finite and nonnegative");
    for (double& value : audio.samples) value *= gain;
    return audio;
}

/// Add sample-wise Gaussian noise using a caller-owned random engine.
template <class Engine>
Audio addAudioNoise(Audio audio, double standardDeviation, Engine& engine) {
    detail::validateAudio(audio);
    if (!std::isfinite(standardDeviation) || standardDeviation < 0) {
        throw std::invalid_argument("Audio noise deviation must be finite and nonnegative");
    }
    if (standardDeviation == 0) return audio;
    std::normal_distribution<double> noise(0, standardDeviation);
    for (double& value : audio.samples) value += noise(engine);
    return audio;
}

#ifdef RASH_ENABLE_FFMPEG_AUDIO
namespace ffmpeg_detail {

template <class T, void (*Release)(T**)>
struct Deleter {
    void operator()(T* resource) const noexcept { Release(&resource); }
};

template <class T, void (*Release)(T**)>
using Resource = std::unique_ptr<T, Deleter<T, Release>>;

inline Audio decode(const std::filesystem::path& path, bool mp3) {
    const auto error = [&](const std::string& message) {
        return std::runtime_error("Audio file " + path.string() + ": " + message);
    };
    const auto check = [&](int result, const char* operation) {
        if (result < 0) {
            char reason[AV_ERROR_MAX_STRING_SIZE]{};
            av_strerror(result, reason, sizeof(reason));
            throw error(std::string(operation) + ": " + reason);
        }
    };
    const auto* inputFormat = av_find_input_format(mp3 ? "mp3" : "mov");
    if (!inputFormat) throw error("FFmpeg was built without the required demuxer");
    const auto utf8 = std::filesystem::absolute(path).u8string();
    std::string filename("file:");
    filename.append(utf8.begin(), utf8.end());

    AVDictionary* options = nullptr;
    const int optionResult = av_dict_set(&options, "protocol_whitelist", "file", 0);
    if (optionResult < 0) {
        av_dict_free(&options);
        check(optionResult, "could not set file protocol");
    }
    AVFormatContext* input = nullptr;
    const int openResult = avformat_open_input(&input, filename.c_str(), inputFormat, &options);
    av_dict_free(&options);
    Resource<AVFormatContext, avformat_close_input> format(input);
    check(openResult, "could not open");
    check(avformat_find_stream_info(format.get(), nullptr), "could not read streams");

    const AVCodec* decoder = nullptr;
    const int stream = av_find_best_stream(format.get(), AVMEDIA_TYPE_AUDIO, -1, -1, &decoder, 0);
    check(stream, "could not select an audio stream");
    const auto* track = format->streams[stream];
    const auto* parameters = track->codecpar;
    const auto codecId = parameters->codec_id;
    if (mp3 ? codecId != AV_CODEC_ID_MP3 : codecId != AV_CODEC_ID_AAC && codecId != AV_CODEC_ID_ALAC) {
        throw error("expected MP3 audio or AAC/ALAC audio in M4A");
    }

    Resource<AVCodecContext, avcodec_free_context> codec(avcodec_alloc_context3(decoder));
    Resource<AVPacket, av_packet_free> packet(av_packet_alloc());
    Resource<AVFrame, av_frame_free> frame(av_frame_alloc());
    if (!codec || !packet || !frame) throw std::bad_alloc();
    check(avcodec_parameters_to_context(codec.get(), parameters), "could not configure decoder");
    codec->pkt_timebase = track->time_base;
    codec->err_recognition = AV_EF_EXPLODE;
    check(avcodec_open2(codec.get(), decoder, nullptr), "could not open decoder");

    Resource<SwrContext, swr_free> converter;
    AVChannelLayout sourceLayout{};
    const std::unique_ptr<AVChannelLayout, decltype(&av_channel_layout_uninit)> layout(
        &sourceLayout, av_channel_layout_uninit);
    auto sourceFormat = AV_SAMPLE_FMT_NONE;
    Audio result{};
    const auto appendFrame = [&] {
        const int rate = frame->sample_rate;
        const int channels = frame->ch_layout.nb_channels;
        if (rate <= 0 || channels <= 0 || frame->nb_samples < 0) throw error("invalid audio frame");
        if (frame->nb_samples == 0) return;
        if (!converter) {
            result.sampleRate = static_cast<std::uint32_t>(rate);
            result.channels = static_cast<std::size_t>(channels);
            sourceFormat = static_cast<AVSampleFormat>(frame->format);
            check(av_channel_layout_copy(&sourceLayout, &frame->ch_layout), "could not copy channel layout");
            SwrContext* context = nullptr;
            const int allocate = swr_alloc_set_opts2(&context, &sourceLayout, AV_SAMPLE_FMT_DBL, rate,
                                                     &sourceLayout, sourceFormat, rate, 0, nullptr);
            converter.reset(context);
            check(allocate, "could not configure sample conversion");
            check(swr_init(converter.get()), "could not initialize sample conversion");
        } else if (static_cast<std::uint32_t>(rate) != result.sampleRate ||
                   frame->format != sourceFormat ||
                   av_channel_layout_compare(&sourceLayout, &frame->ch_layout) != 0) {
            throw error("audio format changed within the track");
        }

        const auto start = result.samples.size();
        const auto frameCount = static_cast<std::size_t>(frame->nb_samples);
        if (frameCount > (result.samples.max_size() - start) / result.channels) {
            throw error("decoded sample count exceeds storage limit");
        }
        result.samples.resize(start + frameCount * result.channels);
        auto* destination = reinterpret_cast<std::uint8_t*>(result.samples.data() + start);
        // swr_convert's C API takes a mutable pointer array but only reads its input.
        auto* source = const_cast<const std::uint8_t**>(frame->extended_data);
        const int written = swr_convert(converter.get(), &destination, frame->nb_samples,
                                        source, frame->nb_samples);
        check(written, "could not convert audio samples");
        if (written != frame->nb_samples) throw error("unexpected delay in sample format conversion");
    };
    const auto drain = [&] {
        int status;
        while ((status = avcodec_receive_frame(codec.get(), frame.get())) >= 0) {
            appendFrame();
            av_frame_unref(frame.get());
        }
        if (status != AVERROR(EAGAIN) && status != AVERROR_EOF) check(status, "could not decode audio frame");
    };

    int status;
    while ((status = av_read_frame(format.get(), packet.get())) >= 0) {
        if (packet->stream_index == stream) {
            if (packet->flags & AV_PKT_FLAG_CORRUPT) throw error("corrupt audio packet");
            check(avcodec_send_packet(codec.get(), packet.get()), "could not submit audio packet");
            drain();
        }
        av_packet_unref(packet.get());
    }
    if (status != AVERROR_EOF) check(status, "could not read audio packet");
    check(avcodec_send_packet(codec.get(), nullptr), "could not flush audio decoder");
    drain();

    if (result.samples.empty()) throw error("no decoded audio samples");
    result.frames = result.samples.size() / result.channels;
    return result;
}

}  // namespace ffmpeg_detail

/// Read integer-PCM WAV, MP3, or AAC/ALAC in M4A, using the path extension to select the reader.
inline Audio readAudio(const std::filesystem::path& path) {
    auto extension = path.extension().string();
    std::transform(extension.begin(), extension.end(), extension.begin(),
                   [](unsigned char byte) { return static_cast<char>(std::tolower(byte)); });
    if (extension == ".wav") return readWav(path);
    if (extension == ".mp3" || extension == ".m4a") {
        return ffmpeg_detail::decode(path, extension == ".mp3");
    }
    throw std::invalid_argument("Unsupported audio extension: " + extension);
}
#endif

} // namespace rash::data

#endif
