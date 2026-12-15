// -*- mode:c++;indent-tabs-mode:nil;c-basic-offset:4;coding:utf-8 -*-
// vi: set et ft=cpp ts=4 sts=4 sw=4 fenc=utf-8 :vi

#define MA_NO_DEVICE_IO
#define MA_NO_FLAC
#define MA_NO_MP3
#define MINIAUDIO_IMPLEMENTATION
#include "miniaudio.h"

#include "whisperfile/slurp.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <unistd.h>
#endif

extern "C" {
bool FLAG_log_disable = true;
}

static int failures;

static void check(bool condition, const char *name) {
    if (!condition) {
        fprintf(stderr, "FAIL: %s\n", name);
        ++failures;
    }
}

static bool equal(const std::vector<float> &a, const std::vector<float> &b) {
    if (a.size() != b.size())
        return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (!(std::fabs(a[i] - b[i]) <= 1e-6f))
            return false;
    return true;
}

static void test_mix(const char *path, size_t frames, int right_sign,
                     const std::vector<float> *speech = nullptr) {
    std::vector<ma_int16> samples(frames * 2);
    std::vector<float> left(frames), right(frames);
    for (size_t i = 0; i < frames; ++i) {
        ma_int16 value = speech ? std::lround((*speech)[i] * 32768.f)
                                : (i % 4 < 2 ? -16384 : 8192);
        samples[2*i] = value;
        samples[2*i+1] = value * right_sign;
        left[i] = samples[2*i] / 32768.f;
        right[i] = samples[2*i+1] / 32768.f;
    }
    ma_encoder encoder;
    ma_encoder_config config =
            ma_encoder_config_init(ma_encoding_format_wav, ma_format_s16, 2, 16000);
    if (ma_encoder_init_file(path, &config, &encoder) != MA_SUCCESS) {
        check(false, "create WAV fixture");
        return;
    }
    ma_uint64 written;
    check(ma_encoder_write_pcm_frames(&encoder, samples.data(), frames, &written)
                  == MA_SUCCESS && written == frames, "write WAV fixture");
    ma_encoder_uninit(&encoder);

    std::vector<float> mono, mixed;
    std::vector<std::vector<float>> ignored, channels;
    check(slurp_audio_file(path, mono, ignored, false), "decode mono");
    check(slurp_audio_file(path, mixed, channels, true), "decode diarization");
    check(equal(mixed, mono), "diarization preserves mono waveform");
    check(channels.size() == 2 && equal(channels[0], left)
                                  && equal(channels[1], right),
          "diarization preserves individual channels");
    if (channels.size() != 2)
        return;
    if (right_sign == 1)
        check(equal(mixed, left), "identical channels preserve signed samples");

    std::vector<float> expected = mono;
    expected.insert(expected.end(), mono.begin(), mono.end());
    left.insert(left.end(), channels[0].begin(), channels[0].end());
    right.insert(right.end(), channels[1].begin(), channels[1].end());
    check(slurp_audio_file(path, mixed, channels, true), "append diarization");
    check(equal(mixed, expected) && equal(channels[0], left)
                                 && equal(channels[1], right),
          "append preserves the mix and individual channels");
}

int main() {
#ifdef _WIN32
    char directory[MAX_PATH], path[MAX_PATH];
    if (!GetTempPathA(MAX_PATH, directory) ||
        !GetTempFileNameA(directory, "slp", 0, path))
        return 1;
#else
    char path[] = "/tmp/slurp_audio_test.XXXXXX";
    int fd = mkstemp(path);
    if (fd == -1)
        return 1;
    close(fd);
#endif
    for (size_t frames : {1, 255, 256, 257, 512, 7680}) {
        for (int right_sign : {-1, 0, 1})
            test_mix(path, frames, right_sign);
    }
    std::vector<float> speech;
    std::vector<std::vector<float>> ignored;
    check(slurp_audio_file("whisperfile/jfk.wav", speech, ignored, false),
          "decode bundled speech fixture");
    if (!speech.empty())
        test_mix(path, speech.size(), 1, &speech);
    std::remove(path);
    if (failures)
        fprintf(stderr, "%d audio checks failed\n", failures);
    else
        puts("18 stereo WAV scenarios and bundled speech passed");
    return failures ? 1 : 0;
}
