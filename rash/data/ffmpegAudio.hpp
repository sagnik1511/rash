#pragma once

#include "audio.hpp"

#include <algorithm>
#include <cerrno>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libswresample/swresample.h>
}

namespace rash::data {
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

}  // namespace rash::data
