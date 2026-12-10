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
#include <cosmo.h>
#include <cstdint>
#include <libc/dce.h>
#include <sys/auxv.h>
#include <third_party/aarch64/arm_sve.internal.h>
#include <unistd.h>
#pragma GCC aarch64 "arm_sme.h" // cosmocc 4.0.2 has no header for this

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
// Computes C = Aᵀ * B where A is BF16 and both B and C are F32. All sums
// accumulate in F32.
//
// Machines like Apple M4+ have one SME unit per cluster that's shared by
// all its cores. It only goes full speed when several ZA tiles get used.
// Clusters run at different speeds so work needs to be handed out using
// a counter, rather than being divided evenly between threads.

// Calls `worker(job)` in streaming mode with ZA enabled.
//
// This is used rather than __arm_locally_streaming because gcc 14 would
// then emit CNTD outside streaming mode, in order to save the vector len
// for unwinders. That's illegal on Apple, since it has SME but not SVE.
// Changing modes clobbers all vectors, so we save those that ABI wants.
extern "C" void tinyblas_call_sme(const void *worker, const void *job);
asm(".text\n\t"
    ".p2align\t4\n\t"
    ".globl\ttinyblas_call_sme\n\t"
    ".hidden\ttinyblas_call_sme\n\t"
    ".type\ttinyblas_call_sme,%function\n"
    "tinyblas_call_sme:\n\t"
    ".cfi_startproc\n\t"
    "stp\tx29,x30,[sp,-80]!\n\t"
    ".cfi_def_cfa_offset 80\n\t"
    ".cfi_offset 29,-80\n\t"
    ".cfi_offset 30,-72\n\t"
    "mov\tx29,sp\n\t"
    "stp\td8,d9,[sp,16]\n\t"
    "stp\td10,d11,[sp,32]\n\t"
    "stp\td12,d13,[sp,48]\n\t"
    "stp\td14,d15,[sp,64]\n\t"
    "mov\tx9,x0\n\t"
    "mov\tx0,x1\n\t"
    ".inst\t0xd503477f\n\t" // smstart
    "blr\tx9\n\t"
    ".inst\t0xd503467f\n\t" // smstop
    "ldp\td8,d9,[sp,16]\n\t"
    "ldp\td10,d11,[sp,32]\n\t"
    "ldp\td12,d13,[sp,48]\n\t"
    "ldp\td14,d15,[sp,64]\n\t"
    "ldp\tx29,x30,[sp],80\n\t"
    ".cfi_restore 29\n\t"
    ".cfi_restore 30\n\t"
    ".cfi_def_cfa_offset 0\n\t"
    "ret\n\t"
    ".cfi_endproc\n\t"
    ".size\ttinyblas_call_sme,.-tinyblas_call_sme");

namespace {

#define ALIGN 128
#define GEMV_MAX 11 // this few columns go faster without packing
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
__attribute__((__noinline__)) void pack_worker(const Job *J) __arm_streaming __arm_inout("za") {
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
__attribute__((__noinline__)) void gemm_worker(const Job *J) __arm_streaming __arm_inout("za") {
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

__attribute__((__noinline__)) void gemv_worker(const Job *J) __arm_streaming __arm_inout("za") {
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

bool have_feature(const char *xnu, unsigned long linux2) {
    if (IsXnu()) {
        int x = 0;
        size_t n = sizeof(x);
        return !sysctlbyname(xnu, &x, &n, nullptr, 0) && x;
    }
    return IsLinux() && (getauxval(AT_HWCAP2) & linux2);
}

bool have_sme() {
    static const bool have = have_feature("hw.optional.arm.FEAT_SME2", 1ul << 37) &&
                             have_feature("hw.optional.arm.SME_B16F32", 1ul << 28) &&
                             !getenv("LLAMAFILE_NO_SME");
    return have;
}

bool is_supported(const ggml_tensor *dst) {
    const ggml_tensor *a = dst->src[0];
    const ggml_tensor *b = dst->src[1];
    return dst->op == GGML_OP_MUL_MAT && have_sme() && //
           a->type == GGML_TYPE_BF16 && a->nb[0] == 2 && a->nb[1] % 2 == 0 && //
           b->type == GGML_TYPE_F32 && b->nb[0] == 4 && b->nb[1] % 4 == 0 && //
           dst->type == GGML_TYPE_F32 && dst->nb[0] == 4 && dst->nb[1] % 4 == 0 && //
           a->ne[0] * a->ne[1] * b->ne[1] >= MIN_WORK && //
           a->ne[2] == 1 && a->ne[3] == 1 && b->ne[2] == 1 && b->ne[3] == 1;
}

// bytes needed to pack B
size_t shared_bytes(const ggml_tensor *dst) {
    long n = dst->src[1]->ne[1];
    if (n <= GEMV_MAX)
        return 0;
    long W = get_vector_bytes() / 4;
    long panels = roundup(n, W) / W;
    return roundup(panel_size(dst->src[0]->ne[0], W * 2) * 2 * panels, ALIGN);
}

// bytes needed by each thread
size_t thread_bytes(const ggml_tensor *dst) {
    long k = dst->src[0]->ne[0];
    long n = dst->src[1]->ne[1];
    long H = get_vector_bytes() / 2;
    if (n <= GEMV_MAX)
        return roundup(roundup(k, H) * n * 2, ALIGN);
    return roundup(panel_size(k, H) * 2 * 2, ALIGN);
}

} // namespace

size_t llamafile_mul_mat_sme_needs(const ggml_tensor *dst, int nth) {
    if (!is_supported(dst))
        return 0;
    return ALIGN + ALIGN * 2 + shared_bytes(dst) + thread_bytes(dst) * nth;
}

bool llamafile_mul_mat_sme(const ggml_compute_params *params, ggml_tensor *dst) {
    if (!is_supported(dst))
        return false;
    if (params->wsize < llamafile_mul_mat_sme_needs(dst, params->nth))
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
    J.pa = (__bf16 *)(w + ALIGN * 2 + shared_bytes(dst) + thread_bytes(dst) * params->ith);
    if (!params->ith) {
        *J.next_pack = 0;
        *J.next_tile = 0;
    }
    ggml_barrier(params->threadpool);
    if (J.n <= GEMV_MAX) {
        tinyblas_call_sme((const void *)gemv_worker, &J);
    } else {
        tinyblas_call_sme((const void *)pack_worker, &J);
        ggml_barrier(params->threadpool);
        tinyblas_call_sme((const void *)gemm_worker, &J);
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
