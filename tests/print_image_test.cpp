// -*- mode:c++;indent-tabs-mode:nil;c-basic-offset:4;coding:utf-8 -*-
// vi: set et ft=cpp ts=4 sts=4 sw=4 fenc=utf-8 :vi
//
// Copyright 2026 Mozilla Foundation
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// print_image() previews an uploaded image in the terminal by scaling it with
// half blocks. It used to compute the destination size in int with no cap on
// the height, so an image one pixel wide and 223,697 pixels tall (a valid PNG
// of under a kilobyte) wrapped
//
//     80 columns * 17,895,760 image rows * 3 channels = 4,294,982,400
//
// down to 15,104 bytes, and the resize library then wrote the full 4.29 GB
// past the end of that buffer, killing the chat and, in combined mode, the
// built-in server with it. These tests assert the destination print_image()
// asks the resize library to fill stays bounded no matter what dimensions an
// image claims, so its buffer is always big enough.
//
// The dimension math is tested directly, which needs no image files; the last
// test drives print_image() itself on PNG images synthesized in memory.

#include "image.h"
#include "macros.h"
#include <cmath>
#include <cstdio>
#include <fcntl.h>
#include <limits.h>
#include <stdlib.h>
#include <string>
#include <unistd.h>

using namespace lf;

static int test_count = 0;
static int fail_count = 0;

#define TEST(name) \
    static void test_##name(); \
    static struct TestRegister_##name { \
        TestRegister_##name() { test_##name(); } \
    } test_register_##name; \
    static void test_##name()

#define CHECK(cond, msg) \
    do { \
        test_count++; \
        if (!(cond)) { \
            fprintf(stderr, "FAIL: %s\n  expected: %s\n", msg, #cond); \
            fail_count++; \
        } \
    } while (0)

#define CHECK_EQ(expected, actual, msg) \
    do { \
        test_count++; \
        if ((expected) != (actual)) { \
            fprintf(stderr, "FAIL: %s\n  expected: %s = %d\n  actual: %d\n", \
                    msg, #expected, (int)(expected), (int)(actual)); \
            fail_count++; \
        } \
    } while (0)

// what print_image() passes to the resize library, in bytes
static size_t dest_bytes(int xn, int yn) {
    return (size_t)xn * (size_t)yn * 3;
}

// the largest destination print_image() may ever ask for: max_width columns of
// half blocks, kImageMaxRows lines tall, and half blocks draw two image rows
static size_t max_dest_bytes(int max_width) {
    return (size_t)max_width * 2 * kImageMaxRows * 3;
}

// print_image() derives its width cap from the terminal, and a terminal can
// report anything as its width, including zero
static int columns(int max_width, int ws_col) {
    return MIN(MAX(max_width, 1), MAX(ws_col, 1));
}

// Asserts an image is either refused, or drawn within max_dest_bytes() by a
// size computation that could not have wrapped had it been done in int.
static void check_bounded(int width, int height, int max_width, int ws_col, const char *what) {
    int cols = columns(max_width, ws_col);
    int xn = -1, yn = -1;
    test_count++;
    if (!image_scaled_dims(width, height, cols, kImageMaxRows, &xn, &yn))
        return; // refused: nothing allocated, nothing drawn, nothing to overflow
    bool bad = dest_bytes(xn, yn) > max_dest_bytes(max_width) ||
               (long long)xn * yn * 3 > INT_MAX || // would wrap if computed in int
               xn < 1 || xn > max_width ||
               yn < 2 || (yn & 1) || yn > 2 * kImageMaxRows;
    if (bad) {
        fprintf(stderr, "FAIL: %s (%dx%d at %d columns) drew %dx%d = %zu bytes\n",
                what, width, height, cols, xn, yn, dest_bytes(xn, yn));
        fail_count++;
    }
}

// heights chosen around the old wrap point: at 80 columns, a 1-pixel-wide image
// wrapped xn * yn * 3 once it passed 111,849 rows tall, and 223,697 is the
// reported proof of concept, whose wrap landed on a small positive size.
static const int kHeights[] = {
    100000,  111849,  111850,   150000,     223697, 447393, 800000,
    1 << 24, // our image library's own height limit
    1 << 28,  // past what it decodes at all, but the helper shouldn't care
};

// a terminal reports its width; llamafile used to scale with it and could be
// pushed off a cliff at any width, so check the whole range
static const int kCols[] = {0, 1, 10, 40, 80, 200};

TEST(heights_that_wrapped_are_refused_or_bounded) {
    for (int h : kHeights)
        for (int c : kCols) {
            check_bounded(1, h, 80, c, "1-pixel-wide image");
            check_bounded(2, h, 80, c, "2-pixel-wide image");
            check_bounded(3, h, 80, c, "3-pixel-wide image");
        }
}

TEST(arbitrary_dimensions_are_refused_or_bounded) {
    static const int dims[] = {1, 2, 3, 7, 64, 800, 4096, 100000, 1 << 20};
    for (int w : dims)
        for (int h : dims)
            for (int c : kCols)
                check_bounded(w, h, 80, c, "arbitrary dimensions");
}

TEST(width_caps_are_honored) {
    // /upload asks for 80 columns, but print_image() takes the cap as an
    // argument, and a caller asking for more shouldn't loosen the bound
    static const int caps[] = {1, 2, 8, 80, 1000};
    for (int cap : caps)
        for (int w : {1, 2, 64, 1920})
            for (int h : kHeights)
                for (int c : kCols)
                    check_bounded(w, h, cap, c, "arbitrary width cap");
}

TEST(refused_images_are_reported) {
    int xn, yn;

    // the reported proof of concept, at the 80 columns /upload draws at
    CHECK(!image_scaled_dims(1, 223697, 80, kImageMaxRows, &xn, &yn),
          "1x223697 must not be drawn");
    CHECK(!image_scaled_dims(1, 223697, columns(80, 40), kImageMaxRows, &xn, &yn),
          "1x223697 must not be drawn on a narrow terminal either");

    // an image is refused once fitting it in kImageMaxRows lines would leave it
    // narrower than two columns, i.e. past an aspect ratio of kImageMaxRows:1
    CHECK(image_scaled_dims(400, 80000, 80, kImageMaxRows, &xn, &yn), "200:1 still draws");
    CHECK_EQ(2, xn, "at the ratio limit only two columns survive");
    CHECK_EQ(400, yn, "at the ratio limit the height is capped at kImageMaxRows * 2");
    CHECK(!image_scaled_dims(400, 80001, 80, kImageMaxRows, &xn, &yn),
          "past the ratio limit nothing is left to draw");

    // the terminal only ever lowers the cap, so it can't be the reason an
    // image is refused when there's room to draw it
    CHECK(image_scaled_dims(640, 480, columns(80, 1), kImageMaxRows, &xn, &yn),
          "a one-column terminal still draws");
    CHECK_EQ(1, xn, "one column terminal draws one column");
    CHECK_EQ(2, yn, "two image rows per line of text");
}

TEST(ordinary_images_are_unchanged) {
    // these are what print_image() drew before the height cap existed, so
    // previews of real images don't move
    struct { int w, h, xn, yn; } cases[] = {
        {1920, 1080, 80, 46},
        {1080, 2400, 80, 178},
        {800, 100, 80, 10},
        {640, 480, 80, 60},
        {320, 240, 80, 60},
        {1, 1, 80, 80},
        {4096, 4096, 80, 80},
        {1024, 512, 80, 40},
    };
    for (const auto &c : cases) {
        int xn = 0, yn = 0;
        CHECK(image_scaled_dims(c.w, c.h, 80, kImageMaxRows, &xn, &yn),
              "ordinary images are still drawn");
        CHECK_EQ(c.xn, xn, "width unchanged for ordinary images");
        CHECK_EQ(c.yn, yn, "height unchanged for ordinary images");
    }
}

TEST(capped_images_keep_aspect_ratio) {
    int xn = 0, yn = 0;
    CHECK(image_scaled_dims(1280, 10000, 80, kImageMaxRows, &xn, &yn),
          "a tall capture is still drawn");
    CHECK_EQ(51, xn, "width shrinks along with a capped height");
    CHECK_EQ(400, yn, "height capped at kImageMaxRows * 2");
    double want = (double)1280 / 10000, got = (double)xn / yn;
    CHECK(std::fabs(got - want) < want * 0.02, "aspect ratio kept to within 2%");
}

TEST(very_wide_images_draw_one_line) {
    // the mirror image of the tall case is never refused: a scaled height that
    // rounds down to zero used to draw nothing at all, and the floor of two
    // image rows now gives such an image one line of text at the full width
    struct { int w, h; } cases[] = {{1000, 10}, {8000, 99}, {100000, 1}, {1 << 24, 1}};
    for (const auto &c : cases) {
        int xn = 0, yn = 0;
        CHECK(image_scaled_dims(c.w, c.h, 80, kImageMaxRows, &xn, &yn),
              "a very wide image is still drawn");
        CHECK_EQ(80, xn, "a very wide image keeps the full width");
        CHECK_EQ(2, yn, "a very wide image gets one line of text");
    }
}

TEST(nonsensical_inputs) {
    int xn = -1, yn = -1;
    CHECK(!image_scaled_dims(0, 100, 80, kImageMaxRows, &xn, &yn), "width 0");
    CHECK(!image_scaled_dims(100, 0, 80, kImageMaxRows, &xn, &yn), "height 0");
    CHECK(!image_scaled_dims(-100, 100, 80, kImageMaxRows, &xn, &yn), "negative width");
    CHECK(!image_scaled_dims(100, -100, 80, kImageMaxRows, &xn, &yn), "negative height");
    CHECK(!image_scaled_dims(100, 100, 0, kImageMaxRows, &xn, &yn), "width cap 0");
    CHECK(!image_scaled_dims(100, 100, 80, 0, &xn, &yn), "row cap 0");
    CHECK_EQ(-1, xn, "no dimensions written when refused");
    CHECK_EQ(-1, yn, "no dimensions written when refused");
}

// PNG is the format to synthesize: it's what /upload accepts, it's what the
// bug was reported on, and deflate's uncompressed blocks let us build one from
// raw bytes without a compression library. The image is 8-bit grayscale unless
// a pixel and its PNG color type say otherwise.
static unsigned crc32_of(const unsigned char *p, size_t n) {
    static unsigned tab[256];
    for (unsigned i = 0; i < 256; ++i) {
        unsigned c = i;
        for (int k = 0; k < 8; ++k)
            c = (c & 1) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
        tab[i] = c;
    }
    unsigned crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i)
        crc = tab[(crc ^ p[i]) & 0xFF] ^ (crc >> 8);
    return crc ^ 0xFFFFFFFFu;
}

static unsigned adler32_of(const unsigned char *p, size_t n) {
    unsigned a = 1, b = 0;
    for (size_t i = 0; i < n; ++i) {
        a += p[i];
        if (a >= 65521)
            a -= 65521;
        b += a;
        if (b >= 65521)
            b -= 65521;
    }
    return (b << 16) | a;
}

// a valid zlib stream of uncompressed deflate blocks: no matches, no Huffman
static std::string deflate_uncompressed(const std::string &raw) {
    std::string z = "\x78\x01"; // zlib header; CMF=120 and FLG=1 pass its checksum
    for (size_t i = 0; i < raw.size(); i += 65535) {
        unsigned len = (unsigned)MIN((size_t)65535, raw.size() - i);
        bool last = i + len >= raw.size();
        unsigned nlen = len ^ 0xffff;
        char blk[5] = {
            (char)(last ? 1 : 0),                     // BFINAL bit, BTYPE=00
            (char)(len & 255), (char)(len >> 8),      // little-endian LEN
            (char)(nlen & 255), (char)(nlen >> 8),    // and its complement
        };
        z.append(blk, sizeof(blk));
        z.append(raw.data() + i, len);
    }
    unsigned ad = adler32_of((const unsigned char *)raw.data(), raw.size());
    char trailer[4] = {(char)(ad >> 24), (char)(ad >> 16), (char)(ad >> 8), (char)ad}; // big-endian
    z.append(trailer, sizeof(trailer));
    return z;
}

static void png_chunk(std::string *png, const char *type, const std::string &data) {
    unsigned len = (unsigned)data.size();
    char head[4] = {(char)(len >> 24), (char)(len >> 16), (char)(len >> 8), (char)len};
    std::string payload(type, 4);
    payload += data;
    unsigned crc = crc32_of((const unsigned char *)payload.data(), payload.size());
    char tail[4] = {(char)(crc >> 24), (char)(crc >> 16), (char)(crc >> 8), (char)crc};
    png->append(head, sizeof(head));
    png->append(payload);
    png->append(tail, sizeof(tail));
}

static std::string make_image(int w, int h, const std::string &pixel = "\x40", char color_type = 0) {
    std::string raw;
    raw.reserve((size_t)(w * pixel.size() + 1) * h);
    for (int y = 0; y < h; ++y) {
        raw += '\0'; // filter type 0: no filtering
        for (int x = 0; x < w; ++x)
            raw += pixel;
    }
    std::string idat = deflate_uncompressed(raw);

    std::string ihdr;
    unsigned dims[2] = {(unsigned)w, (unsigned)h};
    for (int i = 0; i < 2; ++i) {
        ihdr += (char)(dims[i] >> 24);
        ihdr += (char)(dims[i] >> 16);
        ihdr += (char)(dims[i] >> 8);
        ihdr += (char)dims[i];
    }
    const char fields[] = {8, color_type, 0, 0, 0}; // bit depth, color type, compression, filter, interlace
    ihdr.append(fields, sizeof(fields));

    std::string png = "\x89PNG\r\n\x1a\n";
    png_chunk(&png, "IHDR", ihdr);
    png_chunk(&png, "IDAT", idat);
    png_chunk(&png, "IEND", std::string());
    return png;
}

TEST(print_image_end_to_end) {
    std::string tall = make_image(1, 223697);
    std::string small = make_image(320, 240);

    // is_image() is what /upload checks before drawing, and it accepts the
    // tall image: the bound has to hold up all the way through print_image
    CHECK(is_image(tall), "is_image accepts a 1x223697 PNG");
    CHECK(is_image(small), "is_image accepts a 320x240 PNG");

    int fd = open("/dev/null", O_WRONLY);
    CHECK(fd >= 0, "opened /dev/null");
    if (fd < 0)
        return;

    // print_image() gets the terminal's size from fd; /dev/null has none, so it
    // falls back to its 80-column default and these are the 80-column cases
    CHECK_EQ(-1, print_image(fd, tall, 80), "print_image refuses 1x223697");
    CHECK(print_image(fd, small, 80) > 0, "print_image draws a 320x240 image");
    CHECK(print_image(fd, make_image(1000, 10), 80) > 0, "print_image draws a 1000x10 image");
    close(fd);
}

TEST(translucent_pixels_keep_their_color) {
    // mtmd drops the alpha channel of the copy the model gets, and the preview
    // has to show those colors, not ones scaled by alpha
    std::string red = make_image(4, 4, std::string("\xff\x00\x00\x80", 4), 6); // RGBA
    CHECK(is_image(red), "is_image accepts an RGBA PNG");

    setenv("COLORTERM", "truecolor", 1);
    int fds[2];
    CHECK(pipe(fds) == 0, "opened a pipe");
    // two columns: a pipe has no terminal size, and two cells fit its buffer
    CHECK(print_image(fds[1], red, 2) > 0, "print_image draws an RGBA image");
    close(fds[1]);
    char buf[512] = {0};
    ssize_t n = read(fds[0], buf, sizeof(buf) - 1);
    close(fds[0]);
    CHECK(n > 0, "print_image wrote the preview");

    int r = -1, g = -1, b = -1;
    CHECK_EQ(3, sscanf(buf, "\033[38;2;%d;%d;%dm", &r, &g, &b), "preview starts with a truecolor cell");
    CHECK_EQ(255, r, "red of a half-transparent red pixel");
    CHECK_EQ(0, g, "green of a half-transparent red pixel");
    CHECK_EQ(0, b, "blue of a half-transparent red pixel");
}

// little-endian fields of the BMP and TGA headers below
static void put16(std::string *s, unsigned v) {
    *s += (char)v;
    *s += (char)(v >> 8);
}

static void put32(std::string *s, unsigned v) {
    put16(s, v & 0xffff);
    put16(s, v >> 16);
}

TEST(is_image_follows_the_decoder) {
    // /upload takes a file as an image when is_image() does, and is_image()
    // asks the decoder mtmd uses. These are 2x2 images of each format that can
    // be written out by hand.
    const std::string rgb(12, '\x40');

    std::string pgm = "P5\n2 2\n255\n" + std::string(4, '\x40');
    pgm.append(8, '\n'); // trailing bytes: get_image_type() wants 16 to look at
    std::string ppm = "P6\n2 2\n255\n" + rgb;

    std::string bmp = "BM";
    put32(&bmp, 14 + 40 + 16); // file size
    put32(&bmp, 0);
    put32(&bmp, 14 + 40);      // offset of the pixels
    put32(&bmp, 40);           // BITMAPINFOHEADER
    put32(&bmp, 2);            // width
    put32(&bmp, 2);            // height
    put16(&bmp, 1);            // planes
    put16(&bmp, 24);           // bits per pixel
    put32(&bmp, 0);            // no compression
    put32(&bmp, 16);           // two rows of 6 bytes, padded to 8
    put32(&bmp, 2835);
    put32(&bmp, 2835);
    put32(&bmp, 0);
    put32(&bmp, 0);
    bmp.append(16, '\x40');

    std::string tga;
    tga += '\0';               // no image id
    tga += '\0';               // no color map
    tga += '\2';               // uncompressed true color
    tga.append(5, '\0');       // color map specification
    put16(&tga, 0);
    put16(&tga, 0);
    put16(&tga, 2);            // width
    put16(&tga, 2);            // height
    tga += (char)24;           // bits per pixel
    tga += '\0';
    tga += rgb;

    CHECK(is_image(make_image(2, 2)), "PNG");
    CHECK(is_image(pgm), "PGM");
    CHECK(is_image(ppm), "PPM");
    CHECK(is_image(bmp), "BMP");
    CHECK(is_image(tga), "TGA");

    // recognized by get_image_type(), but llama.cpp's decoder has no module for it
    std::string hdr = "#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 1\n";
    hdr += std::string("\x80\x80\x80\x81", 4);
    CHECK_EQ(IMAGE_TYPE_HDR, get_image_type(hdr), "Radiance HDR is recognized");
    CHECK(!is_image(hdr), "Radiance HDR is not an image the model can be sent");
}

int main(int argc, char *argv[]) {
    (void)argc;
    (void)argv;

    fprintf(stderr, "Running print_image tests...\n");

    if (fail_count > 0) {
        fprintf(stderr, "\n%d/%d tests FAILED\n", fail_count, test_count);
        return 1;
    }

    fprintf(stderr, "All %d tests PASSED\n", test_count);
    return 0;
}
