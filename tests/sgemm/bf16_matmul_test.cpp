// -*- mode:c++;indent-tabs-mode:nil;c-basic-offset:4;coding:utf-8 -*-
// vi: set et ft=cpp ts=4 sts=4 sw=4 fenc=utf-8 :vi
//
// Checks BF16 × F32 matmul against a double precision reference, using
// matrix shapes that exercise the edges of the kernels.
//
// On CPUs with ARM SME2 this covers llamafile/tinyblas_cpu_sme.cpp. On
// others it covers whichever kernel is used instead. The tolerance is
// lenient since some CPUs sum in bf16. The build runs this a second time
// with LLAMAFILE_NO_SME_B16B16=1 which makes the tolerance strict.

#include "ggml-cpu.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static float numba(void) { // (-1,1)
    static unsigned long long lcg = 1;
    lcg *= 6364136223846793005;
    lcg += 1442695040888963407;
    return 1.f / 8388608 * (((unsigned)(lcg >> 32) >> 9) + .5f) * 2 - 1;
}

static bool test(int m, int n, int k, int nth, ggml_prec prec, bool lenient) {
    ggml_init_params ip = {64 * 1024 * 1024, nullptr, false};
    ggml_context *ctx = ggml_init(ip);
    ggml_tensor *A = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, k, m);
    ggml_tensor *B = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
    ggml_bf16_t *a = (ggml_bf16_t *)A->data;
    float *b = (float *)B->data;
    for (long i = 0; i < (long)m * k; ++i)
        a[i] = ggml_fp32_to_bf16(numba());
    for (long i = 0; i < (long)n * k; ++i) // some kernels convert b to bf16
        b[i] = ggml_bf16_to_fp32(ggml_fp32_to_bf16(numba()));

    ggml_tensor *C = ggml_mul_mat(ctx, A, B);
    if (prec != GGML_PREC_UNDEFINED)
        ggml_prec_set_acc(C, prec);
    ggml_cgraph *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, C);
    ggml_cplan plan = ggml_graph_plan(graph, nth, nullptr);
    std::vector<uint8_t> work(plan.work_size);
    plan.work_data = work.data();
    bool ok = ggml_graph_compute(graph, &plan) == GGML_STATUS_SUCCESS;

    double worst = 0, sum = 0;
    const float *c = (const float *)C->data;
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < m; ++i) {
            double d = 0;
            for (int l = 0; l < k; ++l)
                d += (double)ggml_bf16_to_fp32(a[(long)k * i + l]) * b[(long)k * j + l];
            double e = fabs(d - c[(long)m * j + i]);
            if (!(e <= worst)) // propagates nan
                worst = e;
            sum += e * e;
        }
    double rms = sqrt(sum / ((double)m * n));
    // the dot product of these random vectors is about sqrt(k)/3. summing
    // in bf16 has an rms error of 1% but large sums can be off by far more
    double scale = sqrt(k) / 3;
    if (lenient ? !(rms < scale * .03 && worst < scale * .5) : !(worst < scale * 3e-5)) {
        fprintf(stderr, "error: m=%d n=%d k=%d nth=%d prec=%d is off by %g (rms %g)\n", m, n, k,
                nth, prec, worst, rms);
        ok = false;
    }
    ggml_free(ctx);
    return ok;
}

int main() {
    bool lenient = !getenv("LLAMAFILE_NO_SME_B16B16");
    static const int shapes[][3] = {
        // {m, n, k}
        {1, 1, 1},       {5, 3, 64},    {31, 33, 5},    {33, 31, 31},   {100, 3, 129},
        // these are large enough for sme
        {9, 64, 4096},   {17, 130, 1000}, {97, 161, 255}, {128, 17, 1023}, {300, 238, 321},
        {515, 4, 2047},  {700, 11, 513}, {700, 12, 513}, {1025, 33, 127}, {2049, 1, 3073},
        {2049, 3, 1111},
    };
    int errors = 0;
    ggml_cpu_init();
    for (auto &s : shapes)
        for (int nth : {1, 2, 5})
            for (ggml_prec prec :
                 {GGML_PREC_UNDEFINED, GGML_PREC_BF16, GGML_PREC_F16, GGML_PREC_F32}) {
                // only these allow the results to be accumulated in bf16
                bool bf16_ok = prec == GGML_PREC_UNDEFINED || prec == GGML_PREC_BF16;
                errors += !test(s[0], s[1], s[2], nth, prec, lenient && bf16_ok);
            }
    if (errors)
        return 1;
    printf("bf16_matmul_test: ok\n");
}
