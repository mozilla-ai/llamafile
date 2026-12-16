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

#include "sgemm.h"

#if defined(__aarch64__) && !defined(_MSC_VER)

#include "ggml-cpu-impl.h"
#include "ggml.h"
#include <algorithm>
#include <arm_sme.h>
#include <cosmo.h>
#include <cstdint>
#include <cstdlib>
#include <libc/dce.h>
#include <sys/auxv.h>
#include <unistd.h>

//
//
//                                ██████╗ ██╗   █████╗ ██████╗
//         ██████╗██╗██╗ ██╗██═██╗██╔══██╗██║  ██╔══██╗██╔═══╝
//         ╚═██╔═╝██║███▄██║██ ██║██████╔╝██║  ███████║██████╗
//           ██║  ██║██▀███║╚███╔╝██╔══██╗██║  ██╔══██║╔═══██║
//           ██║  ██║██║ ██║ ███║ ██████╔╝████╗██║  ██║██████║
//           ╚═╝  ╚═╝╚═╝ ╚═╝ ╚══╝ ╚═════╝ ╚═══╝╚═╝  ╚═╝╚═════╝
//
//                   BASIC LINEAR ALGEBRA SUBPROGRAMS
//                BF16 MATRIX MULTIPLICATION FOR ARM SME
//
// Computes C = Aᵀ * B where A is BF16 and both B and C are F32. On CPUs
// with FEAT_SME_B16B16 we use kernels that have twice the peak throughput
// but accumulate in BF16, for up to B16_FLUSH steps between additions to
// F32, which causes a relative error of about 1%. All sums accumulate in
// F32 if that's what ggml_prec_set_acc() requested for the operation, or
// if LLAMAFILE_NO_SME_B16B16=1 is in the environment.
//
// Machines like Apple M4+ have one SME unit per cluster that's shared by
// all its cores. It only goes full speed when several ZA tiles get used.
// Clusters run at different speeds so work needs to be handed out using
// a counter, rather than being divided evenly between threads.

namespace {

#define ALIGN 128
#define GEMV_MAX 11 // this few columns go faster without packing
#define B16_FLUSH 128 // lower is more accurate and slower; multiple of 4
#ifndef MIN_WORK
#define MIN_WORK (1l << 21) // smaller matmuls aren't worth the overhead
#endif

struct Job {
    long m, n, k;
    const __bf16 *A;
    long lda;
    const float *B;
    long ldb;
    float *C;
    long ldc;
    __bf16 *pb; // packed panels of B, shared by threads
    __bf16 *pa; // packed panels of A, for this thread only
    long *next_pack;
    long *next_tile;
};

inline long roundup(long x, long y) {
    return (x + y - 1) / y * y;
}

// vector elements packed per panel
inline long panel_size(long k, long H) __arm_streaming_compatible {
    return (k + 1) / 2 * H;
}

#pragma GCC push_options
#pragma GCC target("arch=armv8.2-a+sme2+bf16")

inline long claim(long *counter, long n) __arm_streaming_compatible {
    return __atomic_fetch_add(counter, n, __ATOMIC_RELAXED);
}

inline svbfloat16_t loadbf(const __bf16 *p, long n) __arm_streaming {
    return svld1(svwhilelt_b16_s64(0, n), p);
}

inline svbfloat16_t loadbf(const float *p, long n) __arm_streaming {
    return svcvt_bf16_f32_x2(svld1_x2(svwhilelt_c32_s64(0, n, 2), p));
}

// transposes `rows` (up to svcntw) into panel of bf16 pairs
//
//     P[l/2*H + i*2 + l%2] = A[i*lda + l]
//
template <typename T>
inline void pack(__bf16 *P, const T *A, long lda, long rows,
                 long k) __arm_streaming __arm_inout("za") {
    long H = svcnth();
    long W = svcntw();
    for (long l = 0; l < k; l += H) {
        svzero_za();
        for (long i = 0; i < rows; ++i)
            svwrite_hor_za32_f32_m(0, i, svptrue_b32(),
                                   svreinterpret_f32(loadbf(A + lda * i + l, k - l)));
        long cols = std::min(W, (k - l + 1) / 2);
        for (long c = 0; c < cols; c += 4)
            svst1(svwhilelt_c16_s64(c * H, cols * H, 4), P + l * W + c * H,
                  svreinterpret_bf16(svread_ver_za32_f32_vg4(0, c)));
    }
}

// packs B into panels of W columns, converting it to bf16
__arm_locally_streaming __arm_new("za") void pack_worker(const Job *J) {
    long W = svcntw();
    long S = panel_size(J->k, svcnth());
    long panels = (J->n + W - 1) / W;
    for (long p; (p = claim(J->next_pack, 1)) < panels;)
        pack(J->pb + p * S, J->B + p * W * J->ldb, J->ldb, std::min(W, J->n - p * W), J->k);
}

// computes 2W×2W tile
inline void kernel(const __bf16 *a0, const __bf16 *a1, const __bf16 *b0, const __bf16 *b1, long k,
                   float *C, long ldc, long mr, long nr) __arm_streaming __arm_inout("za") {
    svbool_t pt = svptrue_b16();
    svcount_t pn = svptrue_c16();
    long H = svcnth();
    long W = svcntw();
    svzero_za();
#define STEP(a0v, a1v, b0v, b1v) \
    do { \
        svmopa_za32_bf16_m(0, pt, pt, b0v, a0v); \
        svmopa_za32_bf16_m(1, pt, pt, b0v, a1v); \
        svmopa_za32_bf16_m(2, pt, pt, b1v, a0v); \
        svmopa_za32_bf16_m(3, pt, pt, b1v, a1v); \
    } while (0)
    long pairs = (k + 1) / 2;
    long l = 0;
    for (; l + 4 <= pairs; l += 4) {
        svbfloat16x4_t x0 = svld1_x4(pn, a0 + l * H);
        svbfloat16x4_t x1 = svld1_x4(pn, a1 + l * H);
        svbfloat16x4_t y0 = svld1_x4(pn, b0 + l * H);
        svbfloat16x4_t y1 = svld1_x4(pn, b1 + l * H);
        STEP(svget4(x0, 0), svget4(x1, 0), svget4(y0, 0), svget4(y1, 0));
        STEP(svget4(x0, 1), svget4(x1, 1), svget4(y0, 1), svget4(y1, 1));
        STEP(svget4(x0, 2), svget4(x1, 2), svget4(y0, 2), svget4(y1, 2));
        STEP(svget4(x0, 3), svget4(x1, 3), svget4(y0, 3), svget4(y1, 3));
    }
    for (; l < pairs; ++l) {
        svbfloat16_t x0 = svld1(pt, a0 + l * H);
        svbfloat16_t x1 = svld1(pt, a1 + l * H);
        svbfloat16_t y0 = svld1(pt, b0 + l * H);
        svbfloat16_t y1 = svld1(pt, b1 + l * H);
        STEP(x0, x1, y0, y1);
    }
#undef STEP
    svbool_t p0 = svwhilelt_b32_s64(0, mr);
    svbool_t p1 = svwhilelt_b32_s64(W, mr);
    for (long j = 0; j < std::min(W, nr); ++j) {
        svst1_hor_za32(0, j, p0, C + ldc * j);
        svst1_hor_za32(1, j, p1, C + ldc * j + W);
    }
    for (long j = W; j < nr; ++j) {
        svst1_hor_za32(2, j - W, p0, C + ldc * j);
        svst1_hor_za32(3, j - W, p1, C + ldc * j + W);
    }
}

// packs a few rows of A at a time and multiplies them by all of B
__arm_locally_streaming __arm_new("za") void gemm_worker(const Job *J) {
    long W = svcntw();
    long S = panel_size(J->k, svcnth());
    for (long i; (i = claim(J->next_tile, 2 * W)) < J->m;) {
        long mr = std::min(2 * W, J->m - i);
        __bf16 *a0 = J->pa;
        __bf16 *a1 = mr > W ? a0 + S : a0;
        pack(a0, J->A + J->lda * i, J->lda, std::min(W, mr), J->k);
        if (mr > W)
            pack(a1, J->A + J->lda * (i + W), J->lda, mr - W, J->k);
        for (long j = 0; j < J->n; j += 2 * W) {
            long nr = std::min(2 * W, J->n - j);
            const __bf16 *b0 = J->pb + j / W * S;
            const __bf16 *b1 = nr > W ? b0 + S : b0;
            kernel(a0, a1, b0, b1, J->k, J->C + J->ldc * j + i, J->ldc, mr, nr);
        }
    }
}

#pragma GCC push_options
#pragma GCC target("arch=armv8.2-a+sme2+sme-b16b16+bf16")

// transposes `rows` (up to svcnth) into panel of bf16
//
//     P[l*H + i] = A[i*lda + l]
//
template <typename T>
inline void pack_b16(__bf16 *P, const T *A, long lda, long rows,
                     long k) __arm_streaming __arm_inout("za") {
    long H = svcnth();
    for (long l = 0; l < k; l += H) {
        svzero_za();
        for (long i = 0; i < rows; ++i)
            svwrite_hor_za16_bf16_m(0, i, svptrue_b16(), loadbf(A + lda * i + l, k - l));
        long cols = std::min(H, k - l);
        for (long c = 0; c < cols; c += 4)
            svst1(svwhilelt_c16_s64(c * H, cols * H, 4), P + (l + c) * H,
                  svread_ver_za16_bf16_vg4(0, c));
    }
}

// packs B into panels of H columns, converting it to bf16
__arm_locally_streaming __arm_new("za") void pack_worker_b16(const Job *J) {
    long H = svcnth();
    long panels = (J->n + H - 1) / H;
    for (long p; (p = claim(J->next_pack, 1)) < panels;)
        pack_b16(J->pb + p * J->k * H, J->B + p * H * J->ldb, J->ldb, std::min(H, J->n - p * H),
                 J->k);
}

// computes 2H×H tile
inline void kernel_b16(const __bf16 *a0, const __bf16 *a1, const __bf16 *b, long k, float *C,
                       long ldc, long mr, long nr) __arm_streaming __arm_inout("za") {
    svbool_t pt = svptrue_b16();
    svbool_t ps = svptrue_b32();
    svcount_t pn = svptrue_c16();
    svcount_t pc = svwhilelt_c32_s64(0, mr, 4);
    svbfloat16_t z = svreinterpret_bf16(svdup_u16(0));
    long H = svcnth();
#define STEP(a0v, a1v, bv) \
    do { \
        svmopa_za16_bf16_m(0, pt, pt, bv, a0v); \
        svmopa_za16_bf16_m(1, pt, pt, bv, a1v); \
    } while (0)
    for (long start = 0; start < k; start += B16_FLUSH) {
        long end = std::min(k, start + B16_FLUSH);
        long l = start;
        svzero_za();
        for (; l + 4 <= end; l += 4) {
            svbfloat16x4_t x0 = svld1_x4(pn, a0 + l * H);
            svbfloat16x4_t x1 = svld1_x4(pn, a1 + l * H);
            svbfloat16x4_t y = svld1_x4(pn, b + l * H);
            STEP(svget4(x0, 0), svget4(x1, 0), svget4(y, 0));
            STEP(svget4(x0, 1), svget4(x1, 1), svget4(y, 1));
            STEP(svget4(x0, 2), svget4(x1, 2), svget4(y, 2));
            STEP(svget4(x0, 3), svget4(x1, 3), svget4(y, 3));
        }
        for (; l < end; ++l)
            STEP(svld1(pt, a0 + l * H), svld1(pt, a1 + l * H), svld1(pt, b + l * H));
        // interleaving zeros below a bf16 turns it into a f32
        for (long j = 0; j < nr; ++j) {
            svbfloat16_t r0 = svread_hor_za16_bf16_m(z, pt, 0, j);
            svbfloat16_t r1 = svread_hor_za16_bf16_m(z, pt, 1, j);
            svfloat32_t s0 = svreinterpret_f32(svzip1(z, r0));
            svfloat32_t s1 = svreinterpret_f32(svzip2(z, r0));
            svfloat32_t s2 = svreinterpret_f32(svzip1(z, r1));
            svfloat32_t s3 = svreinterpret_f32(svzip2(z, r1));
            if (start) {
                svfloat32x4_t c = svld1_x4(pc, C + ldc * j);
                s0 = svadd_x(ps, s0, svget4(c, 0));
                s1 = svadd_x(ps, s1, svget4(c, 1));
                s2 = svadd_x(ps, s2, svget4(c, 2));
                s3 = svadd_x(ps, s3, svget4(c, 3));
            }
            svst1(pc, C + ldc * j, svcreate4(s0, s1, s2, s3));
        }
    }
#undef STEP
}

// packs a few rows of A at a time and multiplies them by all of B
__arm_locally_streaming __arm_new("za") void gemm_worker_b16(const Job *J) {
    long H = svcnth();
    long S = J->k * H;
    for (long i; (i = claim(J->next_tile, 2 * H)) < J->m;) {
        long mr = std::min(2 * H, J->m - i);
        __bf16 *a0 = J->pa;
        __bf16 *a1 = mr > H ? a0 + S : a0;
        pack_b16(a0, J->A + J->lda * i, J->lda, std::min(H, mr), J->k);
        if (mr > H)
            pack_b16(a1, J->A + J->lda * (i + H), J->lda, mr - H, J->k);
        for (long j = 0; j < J->n; j += H)
            kernel_b16(a0, a1, J->pb + j * J->k, J->k, J->C + J->ldc * j + i, J->ldc, mr,
                       std::min(H, J->n - j));
    }
}

#pragma GCC pop_options

// computes dot product of `R` rows with a vector
template <int R>
inline void dots(const __bf16 *A, long lda, const __bf16 *x, long k,
                 float *C) __arm_streaming __arm_inout("za") {
    long H = svcnth();
    svcount_t pt = svptrue_c16();
    svzero_za();
    long l = 0;
    for (; l + 4 * H <= k; l += 4 * H) {
        svbfloat16x4_t v = svld1_x4(pt, x + l);
        svdot_za32_bf16_vg1x4(0, svld1_x4(pt, A + l), v);
        if constexpr (R == 4) {
            svdot_za32_bf16_vg1x4(1, svld1_x4(pt, A + lda + l), v);
            svdot_za32_bf16_vg1x4(2, svld1_x4(pt, A + lda * 2 + l), v);
            svdot_za32_bf16_vg1x4(3, svld1_x4(pt, A + lda * 3 + l), v);
        }
    }
    if (l < k) {
        svcount_t pn = svwhilelt_c16_s64(l, k, 4);
        svbfloat16x4_t v = svld1_x4(pn, x + l);
        svdot_za32_bf16_vg1x4(0, svld1_x4(pn, A + l), v);
        if constexpr (R == 4) {
            svdot_za32_bf16_vg1x4(1, svld1_x4(pn, A + lda + l), v);
            svdot_za32_bf16_vg1x4(2, svld1_x4(pn, A + lda * 2 + l), v);
            svdot_za32_bf16_vg1x4(3, svld1_x4(pn, A + lda * 3 + l), v);
        }
    }
    svbool_t pg = svptrue_b32();
    for (int r = 0; r < R; ++r) {
        svfloat32x4_t s = svread_za32_f32_vg1x4(r);
        svfloat32_t t = svadd_x(pg, svadd_x(pg, svget4(s, 0), svget4(s, 1)),
                                svadd_x(pg, svget4(s, 2), svget4(s, 3)));
        C[r] = svaddv(pg, t);
    }
}

__arm_locally_streaming __arm_new("za") void gemv_worker(const Job *J) {
    long H = svcnth();
    long K = roundup(J->k, H);
    for (long j = 0; j < J->n; ++j)
        for (long l = 0; l < J->k; l += H)
            svst1(svptrue_b16(), J->pa + K * j + l, loadbf(J->B + J->ldb * j + l, J->k - l));
    long step = roundup(std::max(4l, 131072 / (J->k * 2)), 4);
    for (long i; (i = claim(J->next_tile, step)) < J->m;) {
        long e = std::min(i + step, J->m);
        for (long j = 0; j < J->n; ++j) {
            long r = i;
            for (; r + 4 <= e; r += 4)
                dots<4>(J->A + J->lda * r, J->lda, J->pa + K * j, J->k, J->C + J->ldc * j + r);
            for (; r < e; ++r)
                dots<1>(J->A + J->lda * r, J->lda, J->pa + K * j, J->k, J->C + J->ldc * j + r);
        }
    }
}

__attribute__((__noinline__)) long get_vector_bytes() {
    return svcntsb();
}

#pragma GCC pop_options

// the code below runs on all arm systems, so it can't use sme

bool have_feature(const char *xnu, unsigned long hwcap) {
    if ((getauxval(AT_HWCAP2) & hwcap) == hwcap)
        return true;
    if (IsXnu()) {
        // if the user has an old version of ape-m1.c installed, it'll
        // supply a hard-coded number for the hwcap values, that never
        // specifies the more recent sme isas on later microprocessors
        int x = 0;
        size_t n = sizeof(x);
        return !sysctlbyname(xnu, &x, &n, nullptr, 0) && x;
    }
    return false;
}

bool have_sme() {
    static const bool have = have_feature("hw.optional.arm.FEAT_SME2", HWCAP2_SME2) &&
                             have_feature("hw.optional.arm.SME_B16F32", HWCAP2_SME_B16F32) &&
                             !getenv("LLAMAFILE_NO_SME");
    return have;
}

bool have_b16b16() {
    static const bool have =
        have_sme() && have_feature("hw.optional.arm.FEAT_SME_B16B16", HWCAP2_SME_B16B16) &&
        !getenv("LLAMAFILE_NO_SME_B16B16");
    return have;
}

enum Kernel {
    KERNEL_NONE, // operation isn't supported here
    KERNEL_GEMV, // accumulates in f32 without packing A
    KERNEL_GEMM, // accumulates in f32
    KERNEL_GEMM_B16, // accumulates in bf16 which is faster but less accurate
};

// checks if operation permits its results to be accumulated in bf16
bool allows_bf16_acc(const ggml_tensor *dst) {
    ggml_prec prec = ggml_prec_get_acc(dst);
    return prec == GGML_PREC_UNDEFINED || prec == GGML_PREC_BF16;
}

// chooses best kernel for the types, precision, and shape of an operation
//
// This must only depend on things that don't change between when the graph
// is planned and when it's computed, since it determines workspace layout.
Kernel choose_kernel(const ggml_tensor *dst) {
    if (dst->op != GGML_OP_MUL_MAT || !have_sme())
        return KERNEL_NONE;
    const ggml_tensor *a = dst->src[0];
    const ggml_tensor *b = dst->src[1];
    if (a->type != GGML_TYPE_BF16 || a->nb[0] != 2 || a->nb[1] % 2 || //
        b->type != GGML_TYPE_F32 || b->nb[0] != 4 || b->nb[1] % 4 || //
        dst->type != GGML_TYPE_F32 || dst->nb[0] != 4 || dst->nb[1] % 4)
        return KERNEL_NONE;
    if (a->ne[2] != 1 || a->ne[3] != 1 || b->ne[2] != 1 || b->ne[3] != 1)
        return KERNEL_NONE;
    if (a->ne[0] * a->ne[1] * b->ne[1] < MIN_WORK)
        return KERNEL_NONE;
    if (b->ne[1] <= GEMV_MAX)
        return KERNEL_GEMV;
    if (have_b16b16() && allows_bf16_acc(dst))
        return KERNEL_GEMM_B16;
    return KERNEL_GEMM;
}

// bytes needed to pack B
size_t shared_bytes(const ggml_tensor *dst, Kernel kernel) {
    long k = dst->src[0]->ne[0];
    long n = dst->src[1]->ne[1];
    long H = get_vector_bytes() / 2;
    long W = H / 2;
    switch (kernel) {
    case KERNEL_GEMM:
        return roundup(panel_size(k, H) * 2 * (roundup(n, W) / W), ALIGN);
    case KERNEL_GEMM_B16:
        return roundup(roundup(n, H) * k * 2, ALIGN);
    default:
        return 0;
    }
}

// bytes needed by each thread
size_t thread_bytes(const ggml_tensor *dst, Kernel kernel) {
    long k = dst->src[0]->ne[0];
    long n = dst->src[1]->ne[1];
    long H = get_vector_bytes() / 2;
    switch (kernel) {
    case KERNEL_GEMV:
        return roundup(roundup(k, H) * n * 2, ALIGN);
    case KERNEL_GEMM:
        return roundup(panel_size(k, H) * 2 * 2, ALIGN);
    case KERNEL_GEMM_B16:
        return roundup(k * H * 2 * 2, ALIGN);
    default:
        return 0;
    }
}

size_t total_bytes(const ggml_tensor *dst, Kernel kernel, int nth) {
    return ALIGN + ALIGN * 2 + shared_bytes(dst, kernel) + thread_bytes(dst, kernel) * nth;
}

} // namespace

size_t llamafile_mul_mat_sme_needs(const ggml_tensor *dst, int nth) {
    Kernel kernel = choose_kernel(dst);
    return kernel == KERNEL_NONE ? 0 : total_bytes(dst, kernel, nth);
}

bool llamafile_mul_mat_sme(const ggml_compute_params *params, ggml_tensor *dst) {
    Kernel kernel = choose_kernel(dst);
    if (kernel == KERNEL_NONE)
        return false;
    if (params->wsize < total_bytes(dst, kernel, params->nth))
        return false;
    const ggml_tensor *a = dst->src[0];
    const ggml_tensor *b = dst->src[1];
    char *w = (char *)roundup((intptr_t)params->wdata, ALIGN);
    Job J;
    J.m = a->ne[1];
    J.n = b->ne[1];
    J.k = a->ne[0];
    J.A = (const __bf16 *)a->data;
    J.lda = a->nb[1] / 2;
    J.B = (const float *)b->data;
    J.ldb = b->nb[1] / 4;
    J.C = (float *)dst->data;
    J.ldc = dst->nb[1] / 4;
    J.next_pack = (long *)w;
    J.next_tile = (long *)(w + ALIGN);
    J.pb = (__bf16 *)(w + ALIGN * 2);
    J.pa = (__bf16 *)(w + ALIGN * 2 + shared_bytes(dst, kernel) +
                     thread_bytes(dst, kernel) * params->ith);
    if (!params->ith) {
        *J.next_pack = 0;
        *J.next_tile = 0;
    }
    ggml_barrier(params->threadpool);
    switch (kernel) {
    case KERNEL_GEMV:
        gemv_worker(&J);
        break;
    case KERNEL_GEMM_B16:
        pack_worker_b16(&J);
        ggml_barrier(params->threadpool);
        gemm_worker_b16(&J);
        break;
    default:
        pack_worker(&J);
        ggml_barrier(params->threadpool);
        gemm_worker(&J);
        break;
    }
    return true;
}

#else // __aarch64__

size_t llamafile_mul_mat_sme_needs(const struct ggml_tensor *, int) {
    return 0;
}

bool llamafile_mul_mat_sme(const struct ggml_compute_params *, struct ggml_tensor *) {
    return false;
}

#endif // __aarch64__
