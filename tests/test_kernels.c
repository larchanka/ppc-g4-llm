/*
 * test_kernels.c - Comprehensive unit test suite for ppc-g4-llm math kernels.
 *
 * Tests BACKEND_SCALAR against independent float32/double references on
 * 32-byte-aligned synthetic tensors. When compiled on PowerPC G4 with
 * __ALTIVEC__ and PPC_LLM_HAS_ALTIVEC, also verifies BACKEND_ALTIVEC against
 * BACKEND_SCALAR within the AGENTS.md Invariant 5 tolerance (<= 1e-3).
 */

#include "../src/ppc_llm.c"

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* ============================================================================
 * Test Helpers (Big-Endian packing, deterministic PRNG, assertions)
 * ============================================================================ */

static void write_bef32(uint8_t *dst, float val) {
    uint32_t bits;
    memcpy(&bits, &val, sizeof(bits));
    dst[0] = (uint8_t)((bits >> 24) & 0xFF);
    dst[1] = (uint8_t)((bits >> 16) & 0xFF);
    dst[2] = (uint8_t)((bits >> 8) & 0xFF);
    dst[3] = (uint8_t)(bits & 0xFF);
}

static void assert_near(float actual, float expected, float tol, const char *label) {
    float diff = fabsf(actual - expected);
    if (diff > tol || isnan(actual) || isinf(actual)) {
        fprintf(stderr, "FAIL %s: actual=%.6f expected=%.6f diff=%.6f tol=%.6f\n",
                label, actual, expected, diff, tol);
        exit(1);
    }
}

static void assert_vec_near(const float *actual, const float *expected,
                            int n, float tol, const char *label) {
    for (int i = 0; i < n; i++) {
        assert_near(actual[i], expected[i], tol, label);
    }
}

static float det_val(uint32_t seed, int idx) {
    uint32_t x = seed ^ ((uint32_t)idx * 2654435761u);
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    /* Map to [-1.5, 1.5] */
    return ((float)(x & 0xFFFFu) / 32767.5f - 1.0f) * 1.5f;
}

static void fill_det(float *buf, int n, uint32_t seed) {
    for (int i = 0; i < n; i++) {
        buf[i] = det_val(seed, i);
    }
}

/* Pack float32 matrix [rows, cols] into Big-Endian Q4_G4 SoA and optionally
 * output the exact dequantized float32 matrix for reference matmul checks. */
static void pack_q4_g4_matrix(const float *src, uint8_t *dst, float *dequant_out,
                              int rows, int cols) {
    int n_blocks = cols / G4LM_BLOCK_SIZE;
    size_t scales_padded = soa_scales_padded(cols);
    size_t row_bytes = q4_g4_row_bytes(cols);

    for (int r = 0; r < rows; r++) {
        const float *srow = src + (size_t)r * cols;
        uint8_t *d_scales = dst + (size_t)r * row_bytes;
        uint8_t *d_qs = d_scales + scales_padded;
        memset(d_scales, 0, scales_padded);

        for (int b = 0; b < n_blocks; b++) {
            const float *blk = srow + b * G4LM_BLOCK_SIZE;
            float amax = 0.0f;
            for (int j = 0; j < G4LM_BLOCK_SIZE; j++) {
                float v = fabsf(blk[j]);
                if (v > amax) amax = v;
            }
            float scale = amax / 7.0f;
            float inv = scale > 0.0f ? (1.0f / scale) : 0.0f;
            write_bef32(d_scales + (size_t)b * 4, scale);

            uint8_t *qptr = d_qs + (size_t)b * 16;
            for (int j = 0; j < 16; j++) {
                int lo = (int)roundf(blk[j] * inv) + 8;
                int hi = (int)roundf(blk[j + 16] * inv) + 8;
                if (lo < 0) lo = 0; else if (lo > 15) lo = 15;
                if (hi < 0) hi = 0; else if (hi > 15) hi = 15;
                qptr[j] = (uint8_t)((hi << 4) | lo);
                if (dequant_out) {
                    float *dq = dequant_out + (size_t)r * cols + b * G4LM_BLOCK_SIZE;
                    dq[j]      = (float)(lo - 8) * scale;
                    dq[j + 16] = (float)(hi - 8) * scale;
                }
            }
        }
    }
}

/* Pack float32 matrix [rows, cols] into Big-Endian Q8_0 SoA and optionally
 * output the exact dequantized float32 matrix. */
static void pack_q8_0_matrix(const float *src, uint8_t *dst, float *dequant_out,
                             int rows, int cols) {
    int n_blocks = cols / G4LM_BLOCK_SIZE;
    size_t scales_padded = soa_scales_padded(cols);
    size_t row_bytes = q8_0_row_bytes(cols);

    for (int r = 0; r < rows; r++) {
        const float *srow = src + (size_t)r * cols;
        uint8_t *d_scales = dst + (size_t)r * row_bytes;
        int8_t *d_qs = (int8_t *)(d_scales + scales_padded);
        memset(d_scales, 0, scales_padded);

        for (int b = 0; b < n_blocks; b++) {
            const float *blk = srow + b * G4LM_BLOCK_SIZE;
            float amax = 0.0f;
            for (int j = 0; j < G4LM_BLOCK_SIZE; j++) {
                float v = fabsf(blk[j]);
                if (v > amax) amax = v;
            }
            float scale = amax / 127.0f;
            float inv = scale > 0.0f ? (1.0f / scale) : 0.0f;
            write_bef32(d_scales + (size_t)b * 4, scale);

            int8_t *qptr = d_qs + b * G4LM_BLOCK_SIZE;
            for (int j = 0; j < G4LM_BLOCK_SIZE; j++) {
                int q = (int)roundf(blk[j] * inv);
                if (q < -127) q = -127; else if (q > 127) q = 127;
                qptr[j] = (int8_t)q;
                if (dequant_out) {
                    dequant_out[(size_t)r * cols + b * G4LM_BLOCK_SIZE + j] = (float)q * scale;
                }
            }
        }
    }
}

static void ref_matmul_f32(float *out, const float *w, const float *x, int n, int d) {
    for (int i = 0; i < d; i++) {
        double acc = 0.0;
        const float *row = w + (size_t)i * n;
        for (int j = 0; j < n; j++) {
            acc += (double)row[j] * (double)x[j];
        }
        out[i] = (float)acc;
    }
}

/* ============================================================================
 * Unit Tests: Alignment, Quantization, Matmul, Nonlinearities, RoPE, GQA
 * ============================================================================ */

static void test_alloc_aligned32(void) {
    void *p = alloc_aligned32(100);
    assert(p != NULL);
    assert(((uintptr_t)p % 32) == 0);
    const uint8_t *bytes = (const uint8_t *)p;
    for (int i = 0; i < 100; i++) {
        assert(bytes[i] == 0);
    }
    free_aligned32(p);
    printf("PASS test_alloc_aligned32\n");
}

static void test_quantize_row_q8(void) {
    const int n = 64;
    float *x = (float *)alloc_aligned32(n * sizeof(float));
    int8_t *xq = (int8_t *)alloc_aligned32(n * sizeof(int8_t));
    float *xs = (float *)alloc_aligned32(2 * sizeof(float));
    int32_t *x_sum = (int32_t *)alloc_aligned32(2 * sizeof(int32_t));

    /* Block 0: known values; Block 1: all zeros (edge case) */
    x[0] = 12.7f;
    x[1] = -6.35f;
    x[16] = 1.27f;

    quantize_row_q8(x, xq, xs, x_sum, n);

    assert_near(xs[0], 0.1f, 1e-6f, "q8 scale blk0");
    assert(xq[0] == 127);
    assert(xq[1] == -64 || xq[1] == -63);
    assert(xq[16] == 13);
    assert(x_sum[0] == (int32_t)xq[0] + (int32_t)xq[1] + (int32_t)xq[16]);

    assert_near(xs[1], 0.0f, 1e-7f, "q8 scale blk1 zero");
    assert(x_sum[1] == 0);
    for (int j = 32; j < 64; j++) assert(xq[j] == 0);

#if defined(__ALTIVEC__) && defined(PPC_LLM_HAS_ALTIVEC_MATMUL)
    int8_t *xq_av = (int8_t *)alloc_aligned32(n * sizeof(int8_t));
    float *xs_av = (float *)alloc_aligned32(2 * sizeof(float));
    int32_t *x_sum_av = (int32_t *)alloc_aligned32(2 * sizeof(int32_t));
    quantize_row_q8_altivec(x, xq_av, xs_av, x_sum_av, n);
    assert_vec_near(xs_av, xs, 2, 1e-6f, "q8 altivec scales");
    for (int j = 0; j < n; j++) {
        assert(abs((int)xq_av[j] - (int)xq[j]) <= 1);
    }
    assert(abs(x_sum_av[0] - x_sum[0]) <= 2);
    assert(x_sum_av[1] == 0);
    free_aligned32(xq_av); free_aligned32(xs_av); free_aligned32(x_sum_av);
#endif

    free_aligned32(x);
    free_aligned32(xq);
    free_aligned32(xs);
    free_aligned32(x_sum);
    printf("PASS test_quantize_row_q8\n");
}

static void test_matmul_q4_g4_zero_point(void) {
    /* Non-zero mean activation with all-zero-point (q=8) weights must yield 0.0 */
    const int n = 64;
    const int d = 4;
    size_t row_bytes = q4_g4_row_bytes(n);
    size_t scales_padded = soa_scales_padded(n);
    uint8_t *w = (uint8_t *)alloc_aligned32((size_t)d * row_bytes);
    float *x = (float *)alloc_aligned32(n * sizeof(float));
    int8_t *xq = (int8_t *)alloc_aligned32(n * sizeof(int8_t));
    float *xs = (float *)alloc_aligned32(2 * sizeof(float));
    int32_t *x_sum = (int32_t *)alloc_aligned32(2 * sizeof(int32_t));
    float *out = (float *)alloc_aligned32(d * sizeof(float));

    for (int i = 0; i < d; i++) {
        uint8_t *row = w + (size_t)i * row_bytes;
        write_bef32(row + 0, 0.75f);
        write_bef32(row + 4, 1.25f);
        memset(row + scales_padded, 0x88, 32); /* low=8, high=8 => w=0 */
    }
    for (int j = 0; j < n; j++) x[j] = 1.0f + 0.05f * (float)j;

    quantize_row_q8_scalar(x, xq, xs, x_sum, n);
    assert(x_sum[0] != 0 && x_sum[1] != 0);
    matmul_q4_g4_scalar(out, xq, xs, x_sum, w, n, d);

    for (int i = 0; i < d; i++) {
        assert_near(out[i], 0.0f, 1e-6f, "q4_g4 zero-point correction");
    }

    free_aligned32(w); free_aligned32(x); free_aligned32(xq); free_aligned32(xs); free_aligned32(x_sum); free_aligned32(out);
    printf("PASS test_matmul_q4_g4_zero_point\n");
}

static void test_matmul_q4_g4_multi_row(void) {
    const int n = 64; /* 2 blocks of 32 */
    const int d = 7;  /* 7 rows (exercises 4-row unrolling + 3-row tail on AltiVec) */
    float *w_f32 = (float *)alloc_aligned32((size_t)d * n * sizeof(float));
    float *w_dq  = (float *)alloc_aligned32((size_t)d * n * sizeof(float));
    uint8_t *w_q4 = (uint8_t *)alloc_aligned32((size_t)d * q4_g4_row_bytes(n));
    float *x = (float *)alloc_aligned32(n * sizeof(float));
    float *x_dq = (float *)alloc_aligned32(n * sizeof(float));
    int8_t *xq = (int8_t *)alloc_aligned32(n * sizeof(int8_t));
    float *xs = (float *)alloc_aligned32((n / 32) * sizeof(float));
    int32_t *x_sum = (int32_t *)alloc_aligned32((n / 32) * sizeof(int32_t));
    float *out_scalar = (float *)alloc_aligned32(d * sizeof(float));
    float *out_ref = (float *)alloc_aligned32(d * sizeof(float));

    fill_det(w_f32, d * n, 0x12345u);
    fill_det(x, n, 0x6789Au);
    pack_q4_g4_matrix(w_f32, w_q4, w_dq, d, n);

    quantize_row_q8_scalar(x, xq, xs, x_sum, n);
    for (int j = 0; j < n; j++) {
        x_dq[j] = (float)xq[j] * xs[j / G4LM_BLOCK_SIZE];
    }

    ref_matmul_f32(out_ref, w_dq, x_dq, n, d);
    matmul_q4_g4_scalar(out_scalar, xq, xs, x_sum, w_q4, n, d);
    assert_vec_near(out_scalar, out_ref, d, 1e-4f, "matmul_q4_g4_scalar vs f32 ref");

    float *out_dispatch = (float *)alloc_aligned32(d * sizeof(float));
    matmul_q4_g4(out_dispatch, xq, xs, x_sum, w_q4, n, d);
    assert_vec_near(out_dispatch, out_scalar, d, 1e-3f, "matmul_q4_g4 dispatch vs scalar");
    free_aligned32(out_dispatch);

#if defined(__ALTIVEC__) && defined(PPC_LLM_HAS_ALTIVEC_MATMUL)
    float *out_altivec = (float *)alloc_aligned32(d * sizeof(float));
    matmul_q4_g4_altivec(out_altivec, xq, xs, x_sum, w_q4, n, d);
    assert_vec_near(out_altivec, out_scalar, d, 1e-3f, "matmul_q4_g4 altivec vs scalar");
    free_aligned32(out_altivec);
#endif

    free_aligned32(w_f32); free_aligned32(w_dq); free_aligned32(w_q4);
    free_aligned32(x); free_aligned32(x_dq); free_aligned32(xq); free_aligned32(xs); free_aligned32(x_sum);
    free_aligned32(out_scalar); free_aligned32(out_ref);
    printf("PASS test_matmul_q4_g4_multi_row\n");
}

static void test_matmul_q8_0_multi_row(void) {
    const int n = 64;
    const int d = 6;
    float *w_f32 = (float *)alloc_aligned32((size_t)d * n * sizeof(float));
    float *w_dq  = (float *)alloc_aligned32((size_t)d * n * sizeof(float));
    uint8_t *w_q8 = (uint8_t *)alloc_aligned32((size_t)d * q8_0_row_bytes(n));
    float *x = (float *)alloc_aligned32(n * sizeof(float));
    float *x_dq = (float *)alloc_aligned32(n * sizeof(float));
    int8_t *xq = (int8_t *)alloc_aligned32(n * sizeof(int8_t));
    float *xs = (float *)alloc_aligned32((n / 32) * sizeof(float));
    int32_t *x_sum = (int32_t *)alloc_aligned32((n / 32) * sizeof(int32_t));
    float *out_scalar = (float *)alloc_aligned32(d * sizeof(float));
    float *out_ref = (float *)alloc_aligned32(d * sizeof(float));

    fill_det(w_f32, d * n, 0xABCDEu);
    fill_det(x, n, 0x54321u);
    pack_q8_0_matrix(w_f32, w_q8, w_dq, d, n);

    quantize_row_q8_scalar(x, xq, xs, x_sum, n);
    for (int j = 0; j < n; j++) {
        x_dq[j] = (float)xq[j] * xs[j / G4LM_BLOCK_SIZE];
    }

    ref_matmul_f32(out_ref, w_dq, x_dq, n, d);
    matmul_q8_0_scalar(out_scalar, xq, xs, w_q8, n, d);
    assert_vec_near(out_scalar, out_ref, d, 1e-4f, "matmul_q8_0_scalar vs f32 ref");

    float *out_dispatch = (float *)alloc_aligned32(d * sizeof(float));
    matmul_q8_0(out_dispatch, xq, xs, w_q8, n, d);
    assert_vec_near(out_dispatch, out_scalar, d, 1e-3f, "matmul_q8_0 dispatch vs scalar");
    free_aligned32(out_dispatch);

#if defined(__ALTIVEC__) && defined(PPC_LLM_HAS_ALTIVEC_MATMUL)
    float *out_altivec = (float *)alloc_aligned32(d * sizeof(float));
    matmul_q8_0_altivec(out_altivec, xq, xs, w_q8, n, d);
    assert_vec_near(out_altivec, out_scalar, d, 1e-3f, "matmul_q8_0 altivec vs scalar");
    free_aligned32(out_altivec);
#endif

    free_aligned32(w_f32); free_aligned32(w_dq); free_aligned32(w_q8);
    free_aligned32(x); free_aligned32(x_dq); free_aligned32(xq); free_aligned32(xs); free_aligned32(x_sum);
    free_aligned32(out_scalar); free_aligned32(out_ref);
    printf("PASS test_matmul_q8_0_multi_row\n");
}

static void test_rmsnorm(void) {
    const int n = 64;
    const float eps = 1e-5f;
    float *x = (float *)alloc_aligned32(n * sizeof(float));
    float *w = (float *)alloc_aligned32(n * sizeof(float));
    float *out_scalar = (float *)alloc_aligned32(n * sizeof(float));
    float *out_ref = (float *)alloc_aligned32(n * sizeof(float));

    fill_det(x, n, 0x1111u);
    fill_det(w, n, 0x2222u);

    double ss = 0.0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * (double)x[i];
    double inv = 1.0 / sqrt(ss / (double)n + (double)eps);
    for (int i = 0; i < n; i++) out_ref[i] = (float)((double)w[i] * (double)x[i] * inv);

    rmsnorm_scalar(out_scalar, x, w, n, eps);
    assert_vec_near(out_scalar, out_ref, n, 1e-5f, "rmsnorm_scalar vs double ref");

    float *out_dispatch = (float *)alloc_aligned32(n * sizeof(float));
    rmsnorm(out_dispatch, x, w, n, eps);
    assert_vec_near(out_dispatch, out_scalar, n, 1e-3f, "rmsnorm dispatch vs scalar");
    free_aligned32(out_dispatch);

#if defined(__ALTIVEC__) && defined(PPC_LLM_HAS_ALTIVEC)
    float *out_altivec = (float *)alloc_aligned32(n * sizeof(float));
    rmsnorm_altivec(out_altivec, x, w, n, eps);
    assert_vec_near(out_altivec, out_scalar, n, 1e-3f, "rmsnorm altivec vs scalar");
    free_aligned32(out_altivec);
#endif

    /* All-zero input with eps > 0 must yield zeros without NaN */
    memset(x, 0, n * sizeof(float));
    rmsnorm_scalar(out_scalar, x, w, n, eps);
    for (int i = 0; i < n; i++) assert_near(out_scalar[i], 0.0f, 1e-7f, "rmsnorm zero");

    free_aligned32(x); free_aligned32(w); free_aligned32(out_scalar); free_aligned32(out_ref);
    printf("PASS test_rmsnorm\n");
}

static void test_softmax(void) {
    const int n = 64;
    float *x = (float *)alloc_aligned32(n * sizeof(float));
    float *out_scalar = (float *)alloc_aligned32(n * sizeof(float));
    float *out_ref = (float *)alloc_aligned32(n * sizeof(float));

    fill_det(x, n, 0x3333u);
    /* Shift by +1000 to verify numerical stability */
    for (int i = 0; i < n; i++) x[i] += 1000.0f;

    double max_v = x[0];
    for (int i = 1; i < n; i++) if (x[i] > max_v) max_v = x[i];
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        out_ref[i] = (float)exp((double)x[i] - max_v);
        sum += exp((double)x[i] - max_v);
    }
    for (int i = 0; i < n; i++) out_ref[i] = (float)(exp((double)x[i] - max_v) / sum);

    memcpy(out_scalar, x, n * sizeof(float));
    softmax_scalar(out_scalar, n);
    assert_vec_near(out_scalar, out_ref, n, 1e-6f, "softmax_scalar vs double ref");

    float *out_dispatch = (float *)alloc_aligned32(n * sizeof(float));
    memcpy(out_dispatch, x, n * sizeof(float));
    softmax(out_dispatch, n);
    assert_vec_near(out_dispatch, out_scalar, n, 1e-3f, "softmax dispatch vs scalar");
    free_aligned32(out_dispatch);

    /* Non-multiple-of-4 length (e.g. attention pos+1 = 13) */
    float *odd_ref = (float *)alloc_aligned32(13 * sizeof(float));
    float *odd_out = (float *)alloc_aligned32(13 * sizeof(float));
    memcpy(odd_ref, x, 13 * sizeof(float));
    memcpy(odd_out, x, 13 * sizeof(float));
    softmax_scalar(odd_ref, 13);
    softmax(odd_out, 13);
    assert_vec_near(odd_out, odd_ref, 13, 1e-3f, "softmax odd length");
    free_aligned32(odd_ref); free_aligned32(odd_out);

    float total = 0.0f;
    for (int i = 0; i < n; i++) {
        assert(out_scalar[i] >= 0.0f && out_scalar[i] <= 1.0f);
        total += out_scalar[i];
    }
    assert_near(total, 1.0f, 1e-5f, "softmax sum == 1");

#if defined(__ALTIVEC__) && defined(PPC_LLM_HAS_ALTIVEC)
    float *out_altivec = (float *)alloc_aligned32(n * sizeof(float));
    memcpy(out_altivec, x, n * sizeof(float));
    softmax_altivec(out_altivec, n);
    assert_vec_near(out_altivec, out_scalar, n, 1e-3f, "softmax altivec vs scalar");
    free_aligned32(out_altivec);
#endif

    free_aligned32(x); free_aligned32(out_scalar); free_aligned32(out_ref);
    printf("PASS test_softmax\n");
}

static void test_rope(void) {
    const int seq_len = 16;
    const int n_heads = 3;
    const int head_dim = 64;
    const int half = head_dim / 2;
    const float theta = 10000.0f;

    float *cos_tab = (float *)alloc_aligned32((size_t)seq_len * half * sizeof(float));
    float *sin_tab = (float *)alloc_aligned32((size_t)seq_len * half * sizeof(float));
    rope_precompute(cos_tab, sin_tab, seq_len, head_dim, theta);

    float *vec = (float *)alloc_aligned32((size_t)n_heads * head_dim * sizeof(float));
    float *orig = (float *)alloc_aligned32((size_t)n_heads * head_dim * sizeof(float));
    fill_det(orig, n_heads * head_dim, 0x4444u);

    /* pos = 0 must be identity */
    memcpy(vec, orig, (size_t)n_heads * head_dim * sizeof(float));
    rope_scalar(vec, n_heads, head_dim, cos_tab, sin_tab);
    assert_vec_near(vec, orig, n_heads * head_dim, 1e-6f, "rope pos0 identity");

    /* pos = 7: check norm preservation and exact rotation */
    const int pos = 7;
    memcpy(vec, orig, (size_t)n_heads * head_dim * sizeof(float));
    rope_scalar(vec, n_heads, head_dim, cos_tab + pos * half, sin_tab + pos * half);

    for (int h = 0; h < n_heads; h++) {
        double norm_before = 0.0, norm_after = 0.0;
        for (int i = 0; i < half; i++) {
            double x0 = orig[h * head_dim + i];
            double x1 = orig[h * head_dim + i + half];
            double freq = 1.0 / pow((double)theta, (double)(2 * i) / (double)head_dim);
            double angle = (double)pos * freq;
            float exp0 = (float)(x0 * cos(angle) - x1 * sin(angle));
            float exp1 = (float)(x1 * cos(angle) + x0 * sin(angle));
            assert_near(vec[h * head_dim + i], exp0, 1e-5f, "rope pos7 x0");
            assert_near(vec[h * head_dim + i + half], exp1, 1e-5f, "rope pos7 x1");
            norm_before += x0 * x0 + x1 * x1;
            norm_after += (double)vec[h * head_dim + i] * vec[h * head_dim + i] +
                          (double)vec[h * head_dim + i + half] * vec[h * head_dim + i + half];
        }
        assert_near((float)norm_after, (float)norm_before, 1e-4f, "rope norm preserved");
    }

    free_aligned32(cos_tab); free_aligned32(sin_tab); free_aligned32(vec); free_aligned32(orig);
    printf("PASS test_rope\n");
}

static void test_silu_mul(void) {
    const int n = 64;
    float *gate = (float *)alloc_aligned32(n * sizeof(float));
    float *up = (float *)alloc_aligned32(n * sizeof(float));
    float *out = (float *)alloc_aligned32(n * sizeof(float));
    float *ref = (float *)alloc_aligned32(n * sizeof(float));

    fill_det(gate, n, 0x5555u);
    fill_det(up, n, 0x6666u);
    gate[0] = 0.0f;

    for (int i = 0; i < n; i++) {
        double g = gate[i];
        ref[i] = (float)((g / (1.0 + exp(-g))) * (double)up[i]);
    }
    silu_mul_scalar(out, gate, up, n);
    assert_vec_near(out, ref, n, 1e-5f, "silu_mul_scalar vs double ref");

    free_aligned32(gate); free_aligned32(up); free_aligned32(out); free_aligned32(ref);
    printf("PASS test_silu_mul\n");
}

static void test_gqa_head_mapping(void) {
    /* SmolLM2-135M: n_heads=9, n_kv_heads=3 (group size 3) */
    const int smol_expected[9] = {0, 0, 0, 1, 1, 1, 2, 2, 2};
    for (int h = 0; h < 9; h++) {
        assert(gqa_kv_head_index(h, 9, 3) == smol_expected[h]);
    }

    /* Qwen2.5-0.5B: n_heads=14, n_kv_heads=2 (group size 7) */
    for (int h = 0; h < 14; h++) {
        assert(gqa_kv_head_index(h, 14, 2) == (h < 7 ? 0 : 1));
    }

    /* Standard MHA: n_heads=4, n_kv_heads=4 */
    for (int h = 0; h < 4; h++) {
        assert(gqa_kv_head_index(h, 4, 4) == h);
    }
    printf("PASS test_gqa_head_mapping\n");
}

static void test_g4lm_load_and_run_state(void) {
    const char *path = "build/smollm2-135m.g4lm";
    if (access(path, R_OK) != 0) {
        printf("SKIP test_g4lm_load_and_run_state (%s not found)\n", path);
        return;
    }

    G4LMModel model;
    assert(g4lm_load(&model, path) == 0);
    assert(model.header.dim == 576);
    assert(model.header.n_layers == 30);
    assert(model.token_embedding_table != NULL);
    assert(((uintptr_t)(model.token_embedding_table - model.mmap_base) % 32) == 0);
    assert(model.layers != NULL);
    assert(model.layers[0].wqkv != NULL);
    assert(((uintptr_t)(model.layers[0].wqkv - model.mmap_base) % 32) == 0);
    assert(model.rms_final_weight != NULL);

    RunState state;
    assert(run_state_init(&state, &model.header) == 0);
    assert(((uintptr_t)state.x % 32) == 0);
    assert(((uintptr_t)state.xq % 32) == 0);
    assert(((uintptr_t)state.key_cache % 32) == 0);
    assert(((uintptr_t)state.rope_cos % 32) == 0);

    run_state_free(&state);
    g4lm_free(&model);
    printf("PASS test_g4lm_load_and_run_state\n");
}

static void test_dequantize_q8_0_row(void) {
    const int rows = 4;
    const int cols = 64;
    float *w_f32 = (float *)alloc_aligned32((size_t)rows * cols * sizeof(float));
    float *w_dq  = (float *)alloc_aligned32((size_t)rows * cols * sizeof(float));
    uint8_t *w_q8 = (uint8_t *)alloc_aligned32((size_t)rows * q8_0_row_bytes(cols));
    float *out = (float *)alloc_aligned32((size_t)cols * sizeof(float));

    fill_det(w_f32, rows * cols, 0x7777u);
    pack_q8_0_matrix(w_f32, w_q8, w_dq, rows, cols);

    for (int r = 0; r < rows; r++) {
        dequantize_q8_0_row(out, w_q8, r, cols);
        assert_vec_near(out, w_dq + (size_t)r * cols, cols, 1e-6f, "dequantize_q8_0_row");
    }

    free_aligned32(w_f32); free_aligned32(w_dq); free_aligned32(w_q8); free_aligned32(out);
    printf("PASS test_dequantize_q8_0_row\n");
}

static void test_sampler(void) {
    float logits[5] = { -1.0f, 0.5f, 3.25f, 2.0f, -4.0f };
    uint64_t rng = 42u;

    /* Greedy (temperature == 0.0f) must always return argmax (index 2) */
    int tok = sample_token(logits, 5, 0.0f, 0.9f, &rng);
    assert(tok == 2);

    /* Non-zero temperature with dominant logit should sample valid token in [0, 5) */
    float sharp[5] = { -50.0f, -50.0f, -50.0f, 10.0f, -50.0f };
    int tok2 = sample_token(sharp, 5, 0.8f, 0.9f, &rng);
    assert(tok2 == 3);

    /* Uniform logits with top-p sampling must always return a valid index */
    for (int i = 0; i < 16; i++) {
        float unif[5] = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
        int t = sample_token(unif, 5, 1.0f, 0.9f, &rng);
        assert(t >= 0 && t < 5);
    }

    /* Edge cases: vocab_size == 1 (must not divide by zero in sample_topp) and 0 */
    float single[1] = { 2.5f };
    assert(sample_token(single, 1, 1.0f, 0.9f, &rng) == 0);
    assert(sample_token(single, 0, 1.0f, 0.9f, &rng) == 0);

    /* Header validation edge cases */
    G4LMHeader h;
    memset(&h, 0, sizeof(h));
    h.dim = 64; h.hidden_dim = 64; h.n_heads = 4; h.n_kv_heads = 2;
    h.vocab_size = 16; h.seq_len = 32;
    assert(g4lm_validate_header(&h) == 0);

    G4LMHeader bad = h; bad.n_kv_heads = 8; /* n_kv_heads > n_heads */
    assert(g4lm_validate_header(&bad) != 0);
    bad = h; bad.n_kv_heads = 3; /* n_heads % n_kv_heads != 0 */
    assert(g4lm_validate_header(&bad) != 0);
    bad = h; bad.vocab_size = 0;
    assert(g4lm_validate_header(&bad) != 0);
    bad = h; bad.seq_len = 0;
    assert(g4lm_validate_header(&bad) != 0);

    printf("PASS test_sampler\n");
}

static void test_transformer_forward_synthetic(void) {
    G4LMModel m;
    memset(&m, 0, sizeof(m));
    m.header.version = 1;
    m.header.arch_type = 1;
    m.header.dim = 32;
    m.header.hidden_dim = 32;
    m.header.n_layers = 1;
    m.header.n_heads = 2;
    m.header.n_kv_heads = 1;
    m.header.vocab_size = 4;
    m.header.seq_len = 8;
    m.header.rope_theta = 10000.0f;
    m.header.rms_norm_eps = 1e-5f;
    m.header.flags = G4LM_FLAG_TIED_EMBEDDINGS;

    const int dim = 32, hidden = 32, vocab = 4;
    const int kv_dim = 16; /* head_dim=16, n_kv_heads=1 */
    const int qkv_dim = dim + 2 * kv_dim;

    float *emb_f32 = (float *)alloc_aligned32((size_t)vocab * dim * sizeof(float));
    uint8_t *emb_q8 = (uint8_t *)alloc_aligned32((size_t)vocab * q8_0_row_bytes(dim));
    fill_det(emb_f32, vocab * dim, 0x9999u);
    pack_q8_0_matrix(emb_f32, emb_q8, NULL, vocab, dim);
    m.token_embedding_table = emb_q8;

    float *ones = (float *)alloc_aligned32((size_t)dim * sizeof(float));
    for (int i = 0; i < dim; i++) ones[i] = 1.0f;

    /* Zero Q4_G4 matrices (all nibbles = 0x88 => q - 8 = 0) */
    uint8_t *z_wqkv = (uint8_t *)alloc_aligned32((size_t)qkv_dim * q4_g4_row_bytes(dim));
    uint8_t *z_wo   = (uint8_t *)alloc_aligned32((size_t)dim * q4_g4_row_bytes(dim));
    uint8_t *z_wgu  = (uint8_t *)alloc_aligned32((size_t)(2 * hidden) * q4_g4_row_bytes(dim));
    uint8_t *z_wdn  = (uint8_t *)alloc_aligned32((size_t)dim * q4_g4_row_bytes(hidden));
    memset(z_wqkv, 0x88, (size_t)qkv_dim * q4_g4_row_bytes(dim));
    memset(z_wo,   0x88, (size_t)dim * q4_g4_row_bytes(dim));
    memset(z_wgu,  0x88, (size_t)(2 * hidden) * q4_g4_row_bytes(dim));
    memset(z_wdn,  0x88, (size_t)dim * q4_g4_row_bytes(hidden));

    LayerWeights layer;
    memset(&layer, 0, sizeof(layer));
    layer.rms_att_weight = ones;
    layer.wqkv = z_wqkv;
    layer.wo = z_wo;
    layer.rms_ffn_weight = ones;
    layer.w_gate_up = z_wgu;
    layer.w_down = z_wdn;
    m.layers = &layer;
    m.rms_final_weight = ones;

    RunState state;
    assert(run_state_init(&state, &m.header) == 0);

    float *logits0 = transformer_forward(&m, &state, 2, 0);
    assert(logits0 == state.logits);
    for (int v = 0; v < vocab; v++) {
        assert(!isnan(logits0[v]) && !isinf(logits0[v]));
    }
    /* With zero layer weights and tied embeddings, token 2 must have highest self-dot logit */
    uint64_t rng = 1;
    assert(sample_token(logits0, vocab, 0.0f, 0.9f, &rng) == 2);

    /* Second step at pos=1 exercises KV cache across 2 positions */
    float *logits1 = transformer_forward(&m, &state, 1, 1);
    assert(logits1 == state.logits);
    assert(sample_token(logits1, vocab, 0.0f, 0.9f, &rng) == 1);

    run_state_free(&state);
    free_aligned32(emb_f32); free_aligned32(emb_q8); free_aligned32(ones);
    free_aligned32(z_wqkv); free_aligned32(z_wo); free_aligned32(z_wgu); free_aligned32(z_wdn);
    printf("PASS test_transformer_forward_synthetic\n");
}

static void test_transformer_forward_qkv_bias(void) {
    G4LMModel m;
    memset(&m, 0, sizeof(m));
    m.header.version = 1;
    m.header.arch_type = 2; /* Qwen2.5 */
    m.header.dim = 32;
    m.header.hidden_dim = 32;
    m.header.n_layers = 1;
    m.header.n_heads = 2;
    m.header.n_kv_heads = 1;
    m.header.vocab_size = 4;
    m.header.seq_len = 8;
    m.header.rope_theta = 1000000.0f;
    m.header.rms_norm_eps = 1e-6f;
    m.header.flags = G4LM_FLAG_HAS_QKV_BIAS | G4LM_FLAG_TIED_EMBEDDINGS;

    const int dim = 32, hidden = 32, vocab = 4;
    const int kv_dim = 16;
    const int qkv_dim = dim + 2 * kv_dim;

    float *emb_f32 = (float *)alloc_aligned32((size_t)vocab * dim * sizeof(float));
    uint8_t *emb_q8 = (uint8_t *)alloc_aligned32((size_t)vocab * q8_0_row_bytes(dim));
    fill_det(emb_f32, vocab * dim, 0x4242u);
    pack_q8_0_matrix(emb_f32, emb_q8, NULL, vocab, dim);
    m.token_embedding_table = emb_q8;

    float *ones = (float *)alloc_aligned32((size_t)dim * sizeof(float));
    for (int i = 0; i < dim; i++) ones[i] = 1.0f;

    /* Non-zero wo so attention value (driven by bqkv V-bias) flows into residual */
    float *wo_f32 = (float *)alloc_aligned32((size_t)dim * dim * sizeof(float));
    uint8_t *wo_q4 = (uint8_t *)alloc_aligned32((size_t)dim * q4_g4_row_bytes(dim));
    fill_det(wo_f32, dim * dim, 0x5151u);
    pack_q4_g4_matrix(wo_f32, wo_q4, NULL, dim, dim);

    uint8_t *z_wqkv = (uint8_t *)alloc_aligned32((size_t)qkv_dim * q4_g4_row_bytes(dim));
    uint8_t *z_wgu  = (uint8_t *)alloc_aligned32((size_t)(2 * hidden) * q4_g4_row_bytes(dim));
    uint8_t *z_wdn  = (uint8_t *)alloc_aligned32((size_t)dim * q4_g4_row_bytes(hidden));
    memset(z_wqkv, 0x88, (size_t)qkv_dim * q4_g4_row_bytes(dim));
    memset(z_wgu,  0x88, (size_t)(2 * hidden) * q4_g4_row_bytes(dim));
    memset(z_wdn,  0x88, (size_t)dim * q4_g4_row_bytes(hidden));

    float *bqkv = (float *)alloc_aligned32((size_t)qkv_dim * sizeof(float));
    for (int i = 0; i < qkv_dim; i++) bqkv[i] = 0.5f;

    LayerWeights layer;
    memset(&layer, 0, sizeof(layer));
    layer.rms_att_weight = ones;
    layer.wqkv = z_wqkv;
    layer.bqkv = NULL;
    layer.wo = wo_q4;
    layer.rms_ffn_weight = ones;
    layer.w_gate_up = z_wgu;
    layer.w_down = z_wdn;
    m.layers = &layer;
    m.rms_final_weight = ones;

    RunState s_nobias, s_bias;
    assert(run_state_init(&s_nobias, &m.header) == 0);
    assert(run_state_init(&s_bias, &m.header) == 0);

    float *logits_nobias = transformer_forward(&m, &s_nobias, 0, 0);
    layer.bqkv = bqkv;
    float *logits_bias = transformer_forward(&m, &s_bias, 0, 0);

    float max_diff = 0.0f;
    for (int v = 0; v < vocab; v++) {
        assert(!isnan(logits_bias[v]) && !isinf(logits_bias[v]));
        float d = fabsf(logits_bias[v] - logits_nobias[v]);
        if (d > max_diff) max_diff = d;
    }
    /* Non-zero QKV bias must meaningfully shift logits */
    assert(max_diff > 1e-2f);

    run_state_free(&s_nobias);
    run_state_free(&s_bias);
    free_aligned32(emb_f32); free_aligned32(emb_q8); free_aligned32(ones);
    free_aligned32(wo_f32); free_aligned32(wo_q4); free_aligned32(z_wqkv); free_aligned32(z_wgu); free_aligned32(z_wdn); free_aligned32(bqkv);
    printf("PASS test_transformer_forward_qkv_bias\n");
}

static void test_chatml_helpers(void) {
    char buf[256];
    int n = chatml_format_turn(buf, sizeof(buf), NULL, "Hello", 1);
    assert(n > 0);
    assert(strcmp(buf, "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n") == 0);

    n = chatml_format_turn(buf, sizeof(buf), "Be brief.", "Hi", 1);
    assert(n > 0);
    assert(strcmp(buf,
        "<|im_start|>system\nBe brief.<|im_end|>\n"
        "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n") == 0);

    n = chatml_format_turn(buf, sizeof(buf), "Be brief.", "Next?", 0);
    assert(n > 0);
    assert(strcmp(buf, "<|im_end|>\n<|im_start|>user\nNext?<|im_end|>\n<|im_start|>assistant\n") == 0);

    /* Buffer too small must return -1 */
    assert(chatml_format_turn(buf, 10, NULL, "Hello", 1) == -1);

    /* Stop-token predicate */
    assert(chatml_is_stop_token(2, 2, 100) == 1);
    assert(chatml_is_stop_token(100, 2, 100) == 1);
    assert(chatml_is_stop_token(5, 2, 100) == 0);
    assert(chatml_is_stop_token(5, 2, -1) == 0);

    /* tokenizer_find_token on a minimal synthetic 2-token Big-Endian blob */
    const uint8_t tok_blob[] = {
        0,0,0,2, 0,0,0,0, 0,0,0,0, 0,0,0,1, 0,0,0,0, /* header: vocab=2, merges=0, bos=0, eos=1, special=0 */
        0,2, 'h','i',
        0,10, '<','|','i','m','_','e','n','d','|','>'
    };
    Tokenizer tok;
    assert(tokenizer_init(&tok, tok_blob, sizeof(tok_blob)) == 0);
    assert(tokenizer_find_token(&tok, "hi") == 0);
    assert(tokenizer_find_token(&tok, "<|im_end|>") == 1);
    assert(tokenizer_find_token(&tok, "<|missing|>") == -1);
    tokenizer_free(&tok);

    printf("PASS test_chatml_helpers\n");
}

static void test_altivec_dst_control(void) {
    /* PowerPC G4 dst control word: [3:7]=block_size_qwords, [8:15]=block_count, [16:31]=stride */
    assert(altivec_dst_control(4, 16, 64) == ((4u << 24) | (16u << 16) | 64u));
    /* Bitmask truncation: 32 qwords encodes as 0 (meaning 32 in hardware) */
    assert(altivec_dst_control(32, 256, 0x10000u) == 0u);
    printf("PASS test_altivec_dst_control\n");
}

static void test_altivec_exp2(void) {
#if defined(__ALTIVEC__) && defined(PPC_LLM_HAS_ALTIVEC)
    /* Relative error: an absolute tolerance hides large errors on small values. */
    float in[4] __attribute__((aligned(16)));
    float out[4] __attribute__((aligned(16)));
    double worst = 0.0;
    for (int i = 0; i <= 126 * 64; i += 4) {
        for (int k = 0; k < 4; k++) {
            int s = i + k <= 126 * 64 ? i + k : 126 * 64;
            in[k] = -(float)s / 64.0f;
        }
        vec_st(altivec_exp2_f32(vec_ld(0, in)), 0, out);
        for (int k = 0; k < 4; k++) {
            double ref = exp((double)in[k] * 0.69314718055994530942);
            double err = fabs((double)out[k] / ref - 1.0);
            if (err > worst) worst = err;
        }
    }
    if (worst > 1e-6) {
        fprintf(stderr, "FAIL altivec_exp2_f32: max relative error %g\n", worst);
        exit(1);
    }
    printf("PASS test_altivec_exp2 (max relative error %.2g)\n", worst);
#else
    printf("SKIP test_altivec_exp2 (AltiVec not enabled)\n");
#endif
}

static void test_matmul_q4x4(void) {
    const int ns[3] = {32, 96, 576};
    const int d = 12;
    for (int t = 0; t < 3; t++) {
        int n = ns[t];
        size_t bytes = (size_t)d * q4_g4_row_bytes(n);
        float *w_f32 = (float *)alloc_aligned32((size_t)d * n * sizeof(float));
        float *w_dq = (float *)alloc_aligned32((size_t)d * n * sizeof(float));
        uint8_t *w = (uint8_t *)alloc_aligned32(bytes);
        float *x = (float *)alloc_aligned32(n * sizeof(float));
        int8_t *xq = (int8_t *)alloc_aligned32(n);
        float *xs = (float *)alloc_aligned32((n / 32) * sizeof(float));
        int32_t *xsum = (int32_t *)alloc_aligned32((n / 32) * sizeof(int32_t));
        float *ref = (float *)alloc_aligned32(d * sizeof(float));
        float *out = (float *)alloc_aligned32(d * sizeof(float));
        float *row = (float *)alloc_aligned32(n * sizeof(float));
        fill_det(w_f32, d * n, 0x2468u + n);
        fill_det(x, n, 0x1357u + n);
        pack_q4_g4_matrix(w_f32, w, w_dq, d, n);
        quantize_row_q8_scalar(x, xq, xs, xsum, n);
        matmul_q4_g4_scalar(ref, xq, xs, xsum, w, n, d);
        assert(q4x4_pack_inplace(w, n, 7) == -1);
        assert(q4x4_pack_inplace(w, n, d) == 0);
        matmul_q4x4_scalar(out, xq, xs, xsum, w, n, d);
        assert_vec_near(out, ref, d, 1e-5f, "matmul_q4x4_scalar vs q4_g4");
        matmul_q4x4(out, xq, xs, xsum, w, n, d);
        assert_vec_near(out, ref, d, 1e-3f, "matmul_q4x4 dispatch vs q4_g4");
        for (int i = 0; i < d; i++) {
            dequantize_q4x4_row(row, w, i, n);
            assert_vec_near(row, w_dq + (size_t)i * n, n, 1e-6f, "dequantize_q4x4_row");
        }
        free_aligned32(w_f32); free_aligned32(w_dq); free_aligned32(w); free_aligned32(x); free_aligned32(xq);
        free_aligned32(xs); free_aligned32(xsum); free_aligned32(ref); free_aligned32(out); free_aligned32(row);
    }
    printf("PASS test_matmul_q4x4\n");
}

static void test_fast_kernels(void) {
    const int dims[3] = {8, 64, 128};
    const int count = 23;
    for (int k = 0; k < 3; k++) {
        int dim = dims[k];
        float *q = (float *)alloc_aligned32(4 * dim * sizeof(float));
        float *kv = (float *)alloc_aligned32((size_t)count * dim * sizeof(float));
        float *a = (float *)alloc_aligned32((count + 4 * dim) * sizeof(float));
        float *b = (float *)alloc_aligned32((count + 4 * dim) * sizeof(float));
        float *c = (float *)alloc_aligned32(dim * sizeof(float));
        float *sn = (float *)alloc_aligned32(dim * sizeof(float));
        fill_det(q, 4 * dim, 0x11u + dim); fill_det(kv, count * dim, 0x22u + dim);
        for (int n = 1; n <= count; n++) {
            attn_scores_scalar(a, q, kv, dim, n, 0.125f);
            attn_scores(b, q, kv, dim, n, 0.125f);
            assert_vec_near(b, a, n, 1e-5f, "attn_scores");
            memset(a, 0, dim * sizeof(float)); memset(b, 0, dim * sizeof(float));
            attn_mix_scalar(a, q, kv, dim, n < 4 * dim ? n : 4 * dim);
            attn_mix(b, q, kv, dim, n < 4 * dim ? n : 4 * dim);
            assert_vec_near(b, a, dim, 1e-5f, "attn_mix");
        }
        for (int i = 0; i < dim; i++) { c[i] = cosf((float)i); sn[i] = sinf((float)i); }
        memcpy(a, q, 4 * dim * sizeof(float)); memcpy(b, q, 4 * dim * sizeof(float));
        rope_scalar(a, 4, dim, c, sn); rope(b, 4, dim, c, sn);
        assert_vec_near(b, a, 4 * dim, 1e-6f, "rope");
        free_aligned32(q); free_aligned32(kv); free_aligned32(a); free_aligned32(b); free_aligned32(c); free_aligned32(sn);
    }
    const int n = 4096;
    float *g = (float *)alloc_aligned32(n * sizeof(float)), *u = (float *)alloc_aligned32(n * sizeof(float));
    float *o1 = (float *)alloc_aligned32(n * sizeof(float)), *o2 = (float *)alloc_aligned32(n * sizeof(float));
    for (int i = 0; i < n; i++) { g[i] = (float)(i - n / 2) * 0.05f; u[i] = 1.0f; }
    silu_mul_scalar(o1, g, u, n); silu_mul(o2, g, u, n);
    for (int i = 0; i < n; i++) assert(fabsf(o2[i] - o1[i]) <= 2e-6f * (1.0f + fabsf(o1[i])));
    fill_det(g, n, 0x77u);
    assert(argmax(g, n) == argmax_scalar(g, n));
    g[n - 1] = 1e6f; assert(argmax(g, n) == n - 1);
    g[0] = 1e6f; assert(argmax(g, n) == 0);
    free_aligned32(g); free_aligned32(u); free_aligned32(o1); free_aligned32(o2);
    printf("PASS test_fast_kernels\n");
}

/* Top-p sampling must pick the same token as a full descending sort. */
static int cmp_desc_ref(const void *a, const void *b) {
    float x = ((const ProbIndex *)a)->prob, y = ((const ProbIndex *)b)->prob;
    return (x < y) - (x > y);
}
static void test_topp_reference(void) {
    enum { N = 2000 };
    static float p[N]; static ProbIndex ref[N], tmp[N];
    float sum = 0.0f;
    for (int i = 0; i < N; i++) { p[i] = 1.0f / (float)(1 + (i * 7919) % N); p[i] *= p[i]; sum += p[i]; }
    for (int i = 0; i < N; i++) { p[i] /= sum; ref[i].prob = p[i]; ref[i].index = i; }
    qsort(ref, N, sizeof(ProbIndex), cmp_desc_ref);
    for (int k = 0; k < 200; k++) {
        float coin = (float)k / 200.0f, topp = 0.5f + 0.0024f * (float)k;
        float cum = 0.0f, cdf = 0.0f, cut = (1.0f - topp) / (float)(N - 1);
        int last = -1, want = -1;
        for (int i = 0; i < N && ref[i].prob >= cut; i++) { cum += ref[i].prob; last = i; if (cum > topp) break; }
        want = ref[last].index;
        for (int i = 0; i <= last; i++) { cdf += ref[i].prob; if (coin * cum < cdf) { want = ref[i].index; break; } }
        assert(sample_topp(p, N, topp, coin, tmp) == want);
    }
    printf("PASS test_topp_reference\n");
}

int main(void) {
    test_alloc_aligned32();
    test_altivec_dst_control();
    test_quantize_row_q8();
    test_matmul_q4_g4_zero_point();
    test_matmul_q4_g4_multi_row();
    test_matmul_q4x4();
    test_fast_kernels();
    test_topp_reference();
    test_matmul_q8_0_multi_row();
    test_rmsnorm();
    test_altivec_exp2();
    test_softmax();
    test_rope();
    test_silu_mul();
    test_gqa_head_mapping();
    test_dequantize_q8_0_row();
    test_sampler();
    test_transformer_forward_synthetic();
    test_transformer_forward_qkv_bias();
    test_chatml_helpers();
    test_g4lm_load_and_run_state();
    printf("ALL KERNEL UNIT TESTS PASSED\n");
    return 0;
}
