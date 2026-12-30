/*
 * g4lm_kernels.h - BACKEND_SCALAR reference math kernels (and future AltiVec kernels).
 * Included by src/ppc_llm.c after READ_BEF32 and SoA layout helpers.
 */

#ifndef G4LM_KERNELS_H
#define G4LM_KERNELS_H

void quantize_row_q8_scalar(const float *x, int8_t *xq, float *xs,
                            int32_t *x_sum_block, int n) {
    int n_blocks = n / G4LM_BLOCK_SIZE;
    for (int b = 0; b < n_blocks; b++) {
        const float *xb = x + b * G4LM_BLOCK_SIZE;
        int8_t *qb = xq + b * G4LM_BLOCK_SIZE;

        float amax = 0.0f;
        for (int j = 0; j < G4LM_BLOCK_SIZE; j++) {
            float v = fabsf(xb[j]);
            if (v > amax) amax = v;
        }
        float scale = amax / 127.0f;
        float inv_scale = scale > 0.0f ? (1.0f / scale) : 0.0f;
        xs[b] = scale;

        int32_t bsum = 0;
        for (int j = 0; j < G4LM_BLOCK_SIZE; j++) {
            int32_t q = (int32_t)roundf(xb[j] * inv_scale);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            qb[j] = (int8_t)q;
            bsum += q;
        }
        x_sum_block[b] = bsum;
    }
}

void matmul_q4_g4_scalar(float *xout, const int8_t *xq, const float *xs,
                         const int32_t *x_sum_block, const uint8_t *w,
                         int n, int d) {
    int n_blocks = n / G4LM_BLOCK_SIZE;
    size_t scales_padded = soa_scales_padded(n);
    size_t row_bytes = scales_padded + (size_t)n_blocks * 16;

    for (int i = 0; i < d; i++) {
        const uint8_t *row_scales = w + (size_t)i * row_bytes;
        const uint8_t *row_qs = row_scales + scales_padded;
        float acc = 0.0f;

        for (int b = 0; b < n_blocks; b++) {
            float w_scale = READ_BEF32(row_scales + (size_t)b * 4);
            const uint8_t *qptr = row_qs + (size_t)b * 16;
            const int8_t *x_lo = xq + (size_t)b * G4LM_BLOCK_SIZE;
            const int8_t *x_hi = x_lo + 16;

            int32_t isum = 0;
            for (int j = 0; j < 16; j++) {
                uint8_t byte = qptr[j];
                int32_t w_lo = (int32_t)(byte & 0x0F);
                int32_t w_hi = (int32_t)(byte >> 4);
                isum += w_lo * (int32_t)x_lo[j] + w_hi * (int32_t)x_hi[j];
            }
            /* Zero-point correction: sum((w_q - 8) * x_q) = sum(w_q * x_q) - 8 * sum(x_q) */
            isum -= 8 * x_sum_block[b];
            acc += (float)isum * (w_scale * xs[b]);
        }
        xout[i] = acc;
    }
}

void matmul_q8_0_scalar(float *xout, const int8_t *xq, const float *xs,
                        const uint8_t *w, int n, int d) {
    int n_blocks = n / G4LM_BLOCK_SIZE;
    size_t scales_padded = soa_scales_padded(n);
    size_t row_bytes = scales_padded + (size_t)n;

    for (int i = 0; i < d; i++) {
        const uint8_t *row_scales = w + (size_t)i * row_bytes;
        const int8_t *row_qs = (const int8_t *)(row_scales + scales_padded);
        float acc = 0.0f;

        for (int b = 0; b < n_blocks; b++) {
            float w_scale = READ_BEF32(row_scales + (size_t)b * 4);
            const int8_t *wptr = row_qs + (size_t)b * G4LM_BLOCK_SIZE;
            const int8_t *xptr = xq + (size_t)b * G4LM_BLOCK_SIZE;

            int32_t isum = 0;
            for (int j = 0; j < G4LM_BLOCK_SIZE; j++) {
                isum += (int32_t)wptr[j] * (int32_t)xptr[j];
            }
            acc += (float)isum * (w_scale * xs[b]);
        }
        xout[i] = acc;
    }
}

void rmsnorm_scalar(float *o, const float *x, const float *weight,
                    int size, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < size; i++) {
        ss += x[i] * x[i];
    }
    ss = ss / (float)size + eps;
    float inv = 1.0f / sqrtf(ss);
    for (int i = 0; i < size; i++) {
        o[i] = weight[i] * (x[i] * inv);
    }
}

void softmax_scalar(float *x, int size) {
    float max_val = x[0];
    for (int i = 1; i < size; i++) {
        if (x[i] > max_val) max_val = x[i];
    }
    float sum = 0.0f;
    for (int i = 0; i < size; i++) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }
    float inv_sum = 1.0f / sum;
    for (int i = 0; i < size; i++) {
        x[i] *= inv_sum;
    }
}

void rope_scalar(float *vec, int n_heads, int head_dim,
                 const float *cos_row, const float *sin_row) {
    int half = head_dim / 2;
    for (int h = 0; h < n_heads; h++) {
        float *head = vec + (size_t)h * head_dim;
        for (int i = 0; i < half; i++) {
            float x0 = head[i];
            float x1 = head[i + half];
            float c = cos_row[i];
            float s = sin_row[i];
            head[i]        = x0 * c - x1 * s;
            head[i + half] = x1 * c + x0 * s;
        }
    }
}

void silu_mul_scalar(float *out, const float *gate, const float *up, int size) {
    for (int i = 0; i < size; i++) {
        float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

int gqa_kv_head_index(int q_head, int n_heads, int n_kv_heads) {
    return q_head / (n_heads / n_kv_heads);
}

void dequantize_q8_0_row(float *out, const uint8_t *w, int row, int dim) {
    int n_blocks = dim / G4LM_BLOCK_SIZE;
    size_t scales_padded = soa_scales_padded(dim);
    size_t row_bytes = scales_padded + (size_t)dim;
    const uint8_t *row_scales = w + (size_t)row * row_bytes;
    const int8_t *row_qs = (const int8_t *)(row_scales + scales_padded);

    for (int b = 0; b < n_blocks; b++) {
        float scale = READ_BEF32(row_scales + (size_t)b * 4);
        const int8_t *qptr = row_qs + (size_t)b * G4LM_BLOCK_SIZE;
        float *optr = out + (size_t)b * G4LM_BLOCK_SIZE;
        for (int j = 0; j < G4LM_BLOCK_SIZE; j++) {
            optr[j] = (float)qptr[j] * scale;
        }
    }
}

/* Attention scores: att[t] = scale * dot(q, keys[t]), keys contiguous [count, dim]. */
void attn_scores_scalar(float *att, const float *q, const float *keys, int dim, int count, float scale) {
    for (int t = 0; t < count; t++) {
        const float *k = keys + (size_t)t * dim;
        float score = 0.0f;
        for (int i = 0; i < dim; i++) score += q[i] * k[i];
        att[t] = score * scale;
    }
}

/* Weighted sum of values: out += sum_t att[t] * vals[t], vals contiguous [count, dim]. */
void attn_mix_scalar(float *out, const float *att, const float *vals, int dim, int count) {
    for (int t = 0; t < count; t++) {
        const float *v = vals + (size_t)t * dim;
        float a = att[t];
        for (int i = 0; i < dim; i++) out[i] += a * v[i];
    }
}

int argmax_scalar(const float *v, int n) {
    int best = 0;
    for (int i = 1; i < n; i++) if (v[i] > v[best]) best = i;
    return best;
}

/* ============================================================================
 * Q4_G4x4: rows interleaved in groups of 4. Each block holds 4 Big-Endian scales
 * followed by 4 x 16 weight bytes (80 bytes), so matmul reads memory sequentially.
 * Requires d % 4 == 0. Never larger than Q4_G4, so it can be packed in place.
 * ============================================================================ */
#define Q4X4_BLOCK_BYTES 80

int q4x4_pack_inplace(uint8_t *w, int n, int d) {
    int n_blocks = n / G4LM_BLOCK_SIZE;
    size_t sp = soa_scales_padded(n);
    size_t rb = sp + (size_t)n_blocks * 16;
    uint8_t *tmp;
    uint8_t *o = w;
    if (d % 4 != 0) return -1;
    tmp = (uint8_t *)malloc(rb * 4);
    if (!tmp) return -1;
    for (int i = 0; i < d; i += 4) {
        memcpy(tmp, w + (size_t)i * rb, rb * 4);
        for (int b = 0; b < n_blocks; b++, o += Q4X4_BLOCK_BYTES) {
            for (int r = 0; r < 4; r++) {
                memcpy(o + r * 4, tmp + (size_t)r * rb + (size_t)b * 4, 4);
                memcpy(o + 16 + r * 16, tmp + (size_t)r * rb + sp + (size_t)b * 16, 16);
            }
        }
    }
    free(tmp);
    return 0;
}

void matmul_q4x4_scalar(float *xout, const int8_t *xq, const float *xs,
                        const int32_t *x_sum_block, const uint8_t *w, int n, int d) {
    int n_blocks = n / G4LM_BLOCK_SIZE;
    const uint8_t *p = w;
    for (int i = 0; i + 4 <= d; i += 4) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int b = 0; b < n_blocks; b++, p += Q4X4_BLOCK_BYTES) {
            const int8_t *xb = xq + (size_t)b * G4LM_BLOCK_SIZE;
            for (int r = 0; r < 4; r++) {
                const uint8_t *q = p + 16 + r * 16;
                int32_t s = 0;
                for (int j = 0; j < 16; j++) s += xb[j] * (q[j] & 15) + xb[j + 16] * (q[j] >> 4);
                acc[r] += (float)(s - 8 * x_sum_block[b]) * (READ_BEF32(p + r * 4) * xs[b]);
            }
        }
        for (int r = 0; r < 4; r++) xout[i + r] = acc[r];
    }
}

void dequantize_q4x4_row(float *out, const uint8_t *w, int row, int dim) {
    int n_blocks = dim / G4LM_BLOCK_SIZE;
    int r = row & 3;
    const uint8_t *p = w + (size_t)(row >> 2) * (size_t)n_blocks * Q4X4_BLOCK_BYTES;
    for (int b = 0; b < n_blocks; b++, p += Q4X4_BLOCK_BYTES, out += G4LM_BLOCK_SIZE) {
        float s = READ_BEF32(p + r * 4);
        const uint8_t *q = p + 16 + r * 16;
        for (int j = 0; j < 16; j++) {
            out[j]      = (float)((int)(q[j] & 15) - 8) * s;
            out[j + 16] = (float)((int)(q[j] >> 4) - 8) * s;
        }
    }
}

/* ============================================================================
 * AltiVec Data Stream Touch (vec_dst) control word helper
 * ============================================================================ */

/* PowerPC G4 (MPC7447) dst control word layout (32-bit Big-Endian):
 *   bits [0..2]   : reserved (0)
 *   bits [3..7]   : block size in 16-byte quadwords (0 => 32 qwords = 512 B)
 *   bits [8..15]  : block count (0 => 256 blocks)
 *   bits [16..31] : stride in bytes between consecutive blocks */
static inline uint32_t altivec_dst_control(uint32_t block_size_qwords,
                                           uint32_t block_count,
                                           uint32_t stride_bytes) {
    return ((block_size_qwords & 0x1Fu) << 24) |
           ((block_count & 0xFFu) << 16) |
           (stride_bytes & 0xFFFFu);
}

/* ============================================================================
 * BACKEND_ALTIVEC (PowerPC G4, Big-Endian, 16-byte aligned vec_ld/vec_st)
 * ============================================================================ */

#ifdef __ALTIVEC__
#include <altivec.h>
#undef vector
#undef pixel
#undef bool

#define PPC_LLM_HAS_ALTIVEC_MATMUL 1
#define PPC_LLM_HAS_ALTIVEC 1

/* Horizontal sum of 4 signed 32-bit lanes.
 * Big-Endian lane layout: lane 0 = bits 127..96, lane 3 = bits 31..0. */
static inline int32_t altivec_hsum_s32(__vector signed int v) {
    int32_t tmp[4] __attribute__((aligned(16)));
    vec_st(v, 0, tmp);
    return tmp[0] + tmp[1] + tmp[2] + tmp[3];
}

/* Horizontal sum of 4 float32 lanes (Big-Endian: lane 0 = bits 127..96). */
static inline float altivec_hsum_f32(__vector float v) {
    float tmp[4] __attribute__((aligned(16)));
    vec_st(v, 0, tmp);
    return tmp[0] + tmp[1] + tmp[2] + tmp[3];
}

/* Horizontal max of 4 float32 lanes (Big-Endian: lane 0 = bits 127..96). */
static inline float altivec_hmax_f32(__vector float v) {
    float tmp[4] __attribute__((aligned(16)));
    vec_st(v, 0, tmp);
    float m = tmp[0];
    if (tmp[1] > m) m = tmp[1];
    if (tmp[2] > m) m = tmp[2];
    if (tmp[3] > m) m = tmp[3];
    return m;
}

/* Broadcast a scalar float32 to all 4 lanes via 16-byte aligned stack load. */
static inline __vector float altivec_splat_f32(float val) {
    float tmp[4] __attribute__((aligned(16))) = {val, val, val, val};
    return vec_ld(0, tmp);
}

/* Quantize 16 floats (4 vectors) into 16 clamped int8 values in [-127, 127].
 * Big-Endian lane layout: lane 0 (bits 127..120) = element 0, lane 15 = element 15. */
static inline __vector signed char altivec_quant16_f32_to_s8(
    const float *xb, __vector float v_inv, __vector float v_zero_f,
    __vector signed int v_m127, __vector signed int v_127) {
    __vector float f0 = vec_ld(0, xb);
    __vector float f1 = vec_ld(16, xb);
    __vector float f2 = vec_ld(32, xb);
    __vector float f3 = vec_ld(48, xb);

    __vector signed int q0 = vec_cts(vec_round(vec_madd(f0, v_inv, v_zero_f)), 0);
    __vector signed int q1 = vec_cts(vec_round(vec_madd(f1, v_inv, v_zero_f)), 0);
    __vector signed int q2 = vec_cts(vec_round(vec_madd(f2, v_inv, v_zero_f)), 0);
    __vector signed int q3 = vec_cts(vec_round(vec_madd(f3, v_inv, v_zero_f)), 0);

    q0 = vec_max(vec_min(q0, v_127), v_m127);
    q1 = vec_max(vec_min(q1, v_127), v_m127);
    q2 = vec_max(vec_min(q2, v_127), v_m127);
    q3 = vec_max(vec_min(q3, v_127), v_m127);

    __vector signed short s01 = vec_packs(q0, q1);
    __vector signed short s23 = vec_packs(q2, q3);
    return vec_packs(s01, s23);
}

void quantize_row_q8_altivec(const float *x, int8_t *xq, float *xs,
                             int32_t *x_sum_block, int n) {
    int n_blocks = n / G4LM_BLOCK_SIZE;
    const __vector float v_zero_f = (__vector float){0.0f, 0.0f, 0.0f, 0.0f};
    const __vector signed int v_127 = (__vector signed int){127, 127, 127, 127};
    const __vector signed int v_m127 = (__vector signed int){-127, -127, -127, -127};
    const __vector signed int v_zero_i = vec_splat_s32(0);

    for (int b = 0; b < n_blocks; b++) {
        const float *xb = x + b * G4LM_BLOCK_SIZE;
        int8_t *qb = xq + b * G4LM_BLOCK_SIZE;

        /* 8x 16-byte aligned loads covering 32 floats */
        __vector float vmax = vec_abs(vec_ld(0, xb));
        vmax = vec_max(vmax, vec_abs(vec_ld(16, xb)));
        vmax = vec_max(vmax, vec_abs(vec_ld(32, xb)));
        vmax = vec_max(vmax, vec_abs(vec_ld(48, xb)));
        vmax = vec_max(vmax, vec_abs(vec_ld(64, xb)));
        vmax = vec_max(vmax, vec_abs(vec_ld(80, xb)));
        vmax = vec_max(vmax, vec_abs(vec_ld(96, xb)));
        vmax = vec_max(vmax, vec_abs(vec_ld(112, xb)));

        float amax = altivec_hmax_f32(vmax);
        float scale = amax / 127.0f;
        float inv_scale = scale > 0.0f ? (1.0f / scale) : 0.0f;
        xs[b] = scale;

        __vector float v_inv = altivec_splat_f32(inv_scale);

        __vector signed char q_lo = altivec_quant16_f32_to_s8(
            xb, v_inv, v_zero_f, v_m127, v_127);
        __vector signed char q_hi = altivec_quant16_f32_to_s8(
            xb + 16, v_inv, v_zero_f, v_m127, v_127);

        vec_st(q_lo, 0, qb);
        vec_st(q_hi, 16, qb);

        /* Block sum for Q4_G4 zero-point correction (-8 * sum(x_q)) */
        __vector signed int bsum_v = vec_sum4s(q_lo, v_zero_i);
        bsum_v = vec_sum4s(q_hi, bsum_v);
        x_sum_block[b] = altivec_hsum_s32(bsum_v);
    }
}

/* Pack lane 3 (the vec_sums result) of four __vector signed int vectors (a, b, c, d)
 * into a single __vector signed int { a[3], b[3], c[3], d[3] } without touching memory.
 * Big-Endian lane indices: 0, 1, 2, 3 (bytes 12..15 = lane 3). */
static inline __vector signed int altivec_pack_lane3_s32(
    __vector signed int a, __vector signed int b,
    __vector signed int c, __vector signed int d) {
    /* vec_mergel({a0,a1,a2,a3}, {b0,b1,b2,b3}) = {a2, b2, a3, b3} */
    __vector signed int ab = vec_mergel(a, b);
    __vector signed int cd = vec_mergel(c, d);
    /* Permute bytes 8..15 of ab ({a3, b3}) and bytes 8..15 of cd ({c3, d3}) */
    const __vector unsigned char perm = (__vector unsigned char){
        8, 9, 10, 11, 12, 13, 14, 15,
        24, 25, 26, 27, 28, 29, 30, 31
    };
    return vec_perm(ab, cd, perm);
}

/* Dot product of one 32-element Q4_G4 block (16 packed nibble bytes, 16-byte aligned)
 * with preloaded int8 activations x_lo (0..15) and x_hi (16..31).
 * Returns vec_sums result with the 32-element int32 sum in lane 3 (zero memory traffic). */
static inline __vector signed int altivec_q4_block_sumv(
    const uint8_t *qptr, __vector signed char x_lo, __vector signed char x_hi,
    __vector unsigned char v_mask, __vector unsigned char v_shift4,
    __vector signed int v_zero) {
    __vector unsigned char w_raw = vec_ld(0, qptr);
    __vector unsigned char w_lo = vec_and(w_raw, v_mask);
    __vector unsigned char w_hi = vec_sr(w_raw, v_shift4);
    __vector signed int acc = vec_msum(x_lo, w_lo, v_zero);
    acc = vec_msum(x_hi, w_hi, acc);
    return vec_sums(acc, v_zero);
}

void matmul_q4_g4_altivec(float *xout, const int8_t *xq, const float *xs,
                          const int32_t *x_sum_block, const uint8_t *w,
                          int n, int d) {
    int n_blocks = n / G4LM_BLOCK_SIZE;
    if (d <= 0 || n_blocks <= 0) return;

    size_t scales_padded = soa_scales_padded(n);
    size_t row_bytes = scales_padded + (size_t)n_blocks * 16;

    uint32_t row_qwords = (uint32_t)(row_bytes / 16);
    uint32_t dst_bsize = row_qwords < 32 ? row_qwords : 0u;
    uint32_t dst_stride = row_bytes <= 65535 ? (uint32_t)row_bytes : 0u;

    const __vector unsigned char v_mask = vec_splat_u8(15);
    const __vector unsigned char v_shift4 = vec_splat_u8(4);
    const __vector signed int v_zero = vec_splat_s32(0);
    const __vector float v_zero_f = (__vector float){0.0f, 0.0f, 0.0f, 0.0f};

    int i = 0;
    for (; i + 4 <= d; i += 4) {
        /* Re-issue vec_dst every 256 rows so hardware prefetch never stops on large matrices. */
        if ((i & 255) == 0) {
            int rem = d - i;
            uint32_t ctrl = altivec_dst_control(dst_bsize, (uint32_t)(rem < 256 ? rem : 0), dst_stride);
            vec_dst(w + (size_t)i * row_bytes, (int)ctrl, 0);
        }

        const uint8_t *s0 = w + (size_t)(i + 0) * row_bytes;
        const uint8_t *s1 = w + (size_t)(i + 1) * row_bytes;
        const uint8_t *s2 = w + (size_t)(i + 2) * row_bytes;
        const uint8_t *s3 = w + (size_t)(i + 3) * row_bytes;
        const uint8_t *q0 = s0 + scales_padded;
        const uint8_t *q1 = s1 + scales_padded;
        const uint8_t *q2 = s2 + scales_padded;
        const uint8_t *q3 = s3 + scales_padded;

        __vector float v_acc = v_zero_f;

        for (int b = 0; b < n_blocks; b++) {
            const int8_t *xb = xq + (size_t)b * G4LM_BLOCK_SIZE;
            __vector signed char x_lo = vec_ld(0, xb);
            __vector signed char x_hi = vec_ld(16, xb);
            size_t qoff = (size_t)b * 16;
            size_t soff = (size_t)b * 4;

            __vector signed int r0 = altivec_q4_block_sumv(q0 + qoff, x_lo, x_hi, v_mask, v_shift4, v_zero);
            __vector signed int r1 = altivec_q4_block_sumv(q1 + qoff, x_lo, x_hi, v_mask, v_shift4, v_zero);
            __vector signed int r2 = altivec_q4_block_sumv(q2 + qoff, x_lo, x_hi, v_mask, v_shift4, v_zero);
            __vector signed int r3 = altivec_q4_block_sumv(q3 + qoff, x_lo, x_hi, v_mask, v_shift4, v_zero);

            __vector signed int v_dots = altivec_pack_lane3_s32(r0, r1, r2, r3);
            int32_t zp_corr = 8 * x_sum_block[b];
            __vector signed int v_zp = (__vector signed int){zp_corr, zp_corr, zp_corr, zp_corr};
            __vector float v_f = vec_ctf(vec_sub(v_dots, v_zp), 0);

            float x_s = xs[b];
            __vector float v_scales = (__vector float){
                READ_BEF32(s0 + soff) * x_s,
                READ_BEF32(s1 + soff) * x_s,
                READ_BEF32(s2 + soff) * x_s,
                READ_BEF32(s3 + soff) * x_s
            };
            v_acc = vec_madd(v_f, v_scales, v_acc);
        }

        if ((((uintptr_t)(xout + i)) & 15u) == 0u) {
            vec_st(v_acc, 0, xout + i);
        } else {
            float tmp[4] __attribute__((aligned(16)));
            vec_st(v_acc, 0, tmp);
            xout[i + 0] = tmp[0];
            xout[i + 1] = tmp[1];
            xout[i + 2] = tmp[2];
            xout[i + 3] = tmp[3];
        }
    }

    for (; i < d; i++) {
        const uint8_t *rs = w + (size_t)i * row_bytes;
        const uint8_t *rq = rs + scales_padded;
        float acc = 0.0f;

        for (int b = 0; b < n_blocks; b++) {
            const int8_t *xb = xq + (size_t)b * G4LM_BLOCK_SIZE;
            __vector signed char x_lo = vec_ld(0, xb);
            __vector signed char x_hi = vec_ld(16, xb);
            __vector signed int sv = altivec_q4_block_sumv(rq + (size_t)b * 16, x_lo, x_hi,
                                                           v_mask, v_shift4, v_zero);
            int32_t tmp[4] __attribute__((aligned(16)));
            vec_st(sv, 0, tmp);
            int32_t isum = tmp[3] - 8 * x_sum_block[b];
            acc += (float)isum * (READ_BEF32(rs + (size_t)b * 4) * xs[b]);
        }
        xout[i] = acc;
    }

    vec_dss(0);
}

void matmul_q4x4_altivec(float *xout, const int8_t *xq, const float *xs,
                         const int32_t *x_sum_block, const uint8_t *w, int n, int d) {
    int n_blocks = n / G4LM_BLOCK_SIZE;
    const uint8_t *p = w;
    const __vector unsigned char v_mask = vec_splat_u8(15);
    const __vector unsigned char v_shift4 = vec_splat_u8(4);
    const __vector unsigned int v_three = vec_splat_u32(3);
    const __vector signed int v_zero = vec_splat_s32(0);
    const __vector float v_zero_f = (__vector float){0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = 0; i + 4 <= d; i += 4) {
        __vector float v_acc = v_zero_f;
        for (int b = 0; b < n_blocks; b++, p += Q4X4_BLOCK_BYTES) {
            __asm__ volatile("dcbt 0,%0" : : "r"(p + 160));
            __asm__ volatile("dcbt 0,%0" : : "r"(p + 192));
            __asm__ volatile("dcbt 0,%0" : : "r"(p + 224));
            const int8_t *xb = xq + (size_t)b * G4LM_BLOCK_SIZE;
            __vector signed char x_lo = vec_ld(0, xb);
            __vector signed char x_hi = vec_ld(16, xb);
            __vector signed int r0 = altivec_q4_block_sumv(p + 16, x_lo, x_hi, v_mask, v_shift4, v_zero);
            __vector signed int r1 = altivec_q4_block_sumv(p + 32, x_lo, x_hi, v_mask, v_shift4, v_zero);
            __vector signed int r2 = altivec_q4_block_sumv(p + 48, x_lo, x_hi, v_mask, v_shift4, v_zero);
            __vector signed int r3 = altivec_q4_block_sumv(p + 64, x_lo, x_hi, v_mask, v_shift4, v_zero);
            __vector signed int v_dots = altivec_pack_lane3_s32(r0, r1, r2, r3);
            __vector signed int v_zp = vec_lde(0, x_sum_block + b);
            v_zp = vec_splat(vec_perm(v_zp, v_zp, vec_lvsl(0, x_sum_block + b)), 0);
            __vector float v_xs = vec_lde(0, xs + b);
            v_xs = vec_splat(vec_perm(v_xs, v_xs, vec_lvsl(0, xs + b)), 0);
            __vector float v_f = vec_ctf(vec_sub(v_dots, vec_sl(v_zp, v_three)), 0);
            v_acc = vec_madd(vec_madd(v_f, v_xs, v_zero_f), vec_ld(0, (const float *)p), v_acc);
        }
        if ((((uintptr_t)(xout + i)) & 15u) == 0u) {
            vec_st(v_acc, 0, xout + i);
        } else {
            float tmp[4] __attribute__((aligned(16)));
            vec_st(v_acc, 0, tmp);
            for (int r = 0; r < 4; r++) xout[i + r] = tmp[r];
        }
    }
}

/* Dot product of one 32-element Q8_0 block (signed int8 x signed int8 -> int32).
 * Returns vec_sums result with the 32-element int32 sum in lane 3. */
static inline __vector signed int altivec_q8_block_sumv(
    const int8_t *wptr, __vector signed short x0h, __vector signed short x0l,
    __vector signed short x1h, __vector signed short x1l,
    __vector signed int v_zero) {
    __vector signed char w0 = vec_ld(0, wptr);
    __vector signed char w1 = vec_ld(16, wptr);
    __vector signed int sum_v = vec_msum(vec_unpackh(w0), x0h, v_zero);
    sum_v = vec_msum(vec_unpackl(w0), x0l, sum_v);
    sum_v = vec_msum(vec_unpackh(w1), x1h, sum_v);
    sum_v = vec_msum(vec_unpackl(w1), x1l, sum_v);
    return vec_sums(sum_v, v_zero);
}

/* 4-row unrolled Q8_0 matmul keeping all block accumulation in AltiVec registers. */
void matmul_q8_0_altivec(float *xout, const int8_t *xq, const float *xs,
                         const uint8_t *w, int n, int d) {
    int n_blocks = n / G4LM_BLOCK_SIZE;
    if (d <= 0 || n_blocks <= 0) return;

    size_t scales_padded = soa_scales_padded(n);
    size_t row_bytes = scales_padded + (size_t)n;

    uint32_t row_qwords = (uint32_t)(row_bytes / 16);
    uint32_t dst_bsize = row_qwords < 32 ? row_qwords : 0u;
    uint32_t dst_stride = row_bytes <= 65535 ? (uint32_t)row_bytes : 0u;

    const __vector signed int v_zero = vec_splat_s32(0);
    const __vector float v_zero_f = (__vector float){0.0f, 0.0f, 0.0f, 0.0f};

    int i = 0;
    for (; i + 4 <= d; i += 4) {
        if ((i & 255) == 0) {
            int rem = d - i;
            uint32_t ctrl = altivec_dst_control(dst_bsize, (uint32_t)(rem < 256 ? rem : 0), dst_stride);
            vec_dst(w + (size_t)i * row_bytes, (int)ctrl, 0);
        }

        const uint8_t *s0 = w + (size_t)(i + 0) * row_bytes;
        const uint8_t *s1 = w + (size_t)(i + 1) * row_bytes;
        const uint8_t *s2 = w + (size_t)(i + 2) * row_bytes;
        const uint8_t *s3 = w + (size_t)(i + 3) * row_bytes;
        const int8_t *q0 = (const int8_t *)(s0 + scales_padded);
        const int8_t *q1 = (const int8_t *)(s1 + scales_padded);
        const int8_t *q2 = (const int8_t *)(s2 + scales_padded);
        const int8_t *q3 = (const int8_t *)(s3 + scales_padded);

        __vector float v_acc = v_zero_f;

        for (int b = 0; b < n_blocks; b++) {
            const int8_t *xptr = xq + (size_t)b * G4LM_BLOCK_SIZE;
            __vector signed char x0 = vec_ld(0, xptr);
            __vector signed char x1 = vec_ld(16, xptr);
            __vector signed short x0h = vec_unpackh(x0);
            __vector signed short x0l = vec_unpackl(x0);
            __vector signed short x1h = vec_unpackh(x1);
            __vector signed short x1l = vec_unpackl(x1);

            size_t qoff = (size_t)b * G4LM_BLOCK_SIZE;
            size_t soff = (size_t)b * 4;

            __vector signed int r0 = altivec_q8_block_sumv(q0 + qoff, x0h, x0l, x1h, x1l, v_zero);
            __vector signed int r1 = altivec_q8_block_sumv(q1 + qoff, x0h, x0l, x1h, x1l, v_zero);
            __vector signed int r2 = altivec_q8_block_sumv(q2 + qoff, x0h, x0l, x1h, x1l, v_zero);
            __vector signed int r3 = altivec_q8_block_sumv(q3 + qoff, x0h, x0l, x1h, x1l, v_zero);

            __vector signed int v_dots = altivec_pack_lane3_s32(r0, r1, r2, r3);
            __vector float v_f = vec_ctf(v_dots, 0);

            float x_s = xs[b];
            __vector float v_scales = (__vector float){
                READ_BEF32(s0 + soff) * x_s,
                READ_BEF32(s1 + soff) * x_s,
                READ_BEF32(s2 + soff) * x_s,
                READ_BEF32(s3 + soff) * x_s
            };
            v_acc = vec_madd(v_f, v_scales, v_acc);
        }

        if ((((uintptr_t)(xout + i)) & 15u) == 0u) {
            vec_st(v_acc, 0, xout + i);
        } else {
            float tmp[4] __attribute__((aligned(16)));
            vec_st(v_acc, 0, tmp);
            xout[i + 0] = tmp[0];
            xout[i + 1] = tmp[1];
            xout[i + 2] = tmp[2];
            xout[i + 3] = tmp[3];
        }
    }

    for (; i < d; i++) {
        const uint8_t *rs = w + (size_t)i * row_bytes;
        const int8_t *rq = (const int8_t *)(rs + scales_padded);
        float acc = 0.0f;

        for (int b = 0; b < n_blocks; b++) {
            const int8_t *xptr = xq + (size_t)b * G4LM_BLOCK_SIZE;
            __vector signed char x0 = vec_ld(0, xptr);
            __vector signed char x1 = vec_ld(16, xptr);
            __vector signed int sv = altivec_q8_block_sumv(
                rq + (size_t)b * G4LM_BLOCK_SIZE,
                vec_unpackh(x0), vec_unpackl(x0),
                vec_unpackh(x1), vec_unpackl(x1), v_zero);
            int32_t tmp[4] __attribute__((aligned(16)));
            vec_st(sv, 0, tmp);
            acc += (float)tmp[3] * (READ_BEF32(rs + (size_t)b * 4) * xs[b]);
        }
        xout[i] = acc;
    }

    vec_dss(0);
}

/* RMSNorm using vec_madd sum of squares and vec_rsqrte + 1 Newton-Raphson step:
 *   y = y * (1.5 - 0.5 * x * y^2)
 * Inputs o, x, weight must be 16-byte aligned. */
void rmsnorm_altivec(float *o, const float *x, const float *weight,
                     int size, float eps) {
    if (size <= 0) return;

    const __vector float v_zero = (__vector float){0.0f, 0.0f, 0.0f, 0.0f};
    __vector float v_ss = v_zero;
    int i = 0;
    for (; i + 4 <= size; i += 4) {
        __vector float vx = vec_ld(0, x + i);
        v_ss = vec_madd(vx, vx, v_ss);
    }
    float ss = altivec_hsum_f32(v_ss);
    for (; i < size; i++) {
        ss += x[i] * x[i];
    }

    float mean_ss = ss / (float)size + eps;
    __vector float v_val = altivec_splat_f32(mean_ss);
    __vector float v_est = vec_rsqrte(v_val);
    const __vector float v_half = (__vector float){0.5f, 0.5f, 0.5f, 0.5f};
    const __vector float v_1p5  = (__vector float){1.5f, 1.5f, 1.5f, 1.5f};
    /* 1 Newton-Raphson refinement: v_inv = v_est * (1.5 - 0.5 * v_val * v_est^2) */
    __vector float v_y2 = vec_madd(v_est, v_est, v_zero);
    __vector float v_half_x = vec_madd(v_half, v_val, v_zero);
    __vector float v_term = vec_nmsub(v_half_x, v_y2, v_1p5);
    __vector float v_inv = vec_madd(v_est, v_term, v_zero);

    i = 0;
    for (; i + 4 <= size; i += 4) {
        __vector float vx = vec_ld(0, x + i);
        __vector float vw = vec_ld(0, weight + i);
        __vector float v_scaled = vec_madd(vx, v_inv, v_zero);
        vec_st(vec_madd(vw, v_scaled, v_zero), 0, o + i);
    }
    if (i < size) {
        float inv_lanes[4] __attribute__((aligned(16)));
        vec_st(v_inv, 0, inv_lanes);
        float inv = inv_lanes[0];
        for (; i < size; i++) {
            o[i] = weight[i] * (x[i] * inv);
        }
    }
}

/* Find max of a 16-byte-aligned float array (size >= 4) using vec_max. */
static inline float altivec_max_f32(const float *x, int size) {
    __vector float v_max = vec_ld(0, x);
    int i = 4;
    for (; i + 4 <= size; i += 4) {
        v_max = vec_max(v_max, vec_ld(0, x + i));
    }
    float max_val = altivec_hmax_f32(v_max);
    for (; i < size; i++) {
        if (x[i] > max_val) max_val = x[i];
    }
    return max_val;
}

/* 2^x for x in [-126, 127]: exact power of two times a degree-5 polynomial on the
 * fractional part. vec_expte alone is only a coarse estimate on real G4 hardware. */
static inline __vector float altivec_exp2_f32(__vector float x) {
    const __vector float c0 = (__vector float){1.0f, 1.0f, 1.0f, 1.0f}; /* exact at integers */
    const __vector float c1 = (__vector float){6.9315308e-1f, 6.9315308e-1f, 6.9315308e-1f, 6.9315308e-1f};
    const __vector float c2 = (__vector float){2.4015361e-1f, 2.4015361e-1f, 2.4015361e-1f, 2.4015361e-1f};
    const __vector float c3 = (__vector float){5.5826318e-2f, 5.5826318e-2f, 5.5826318e-2f, 5.5826318e-2f};
    const __vector float c4 = (__vector float){8.9893397e-3f, 8.9893397e-3f, 8.9893397e-3f, 8.9893397e-3f};
    const __vector float c5 = (__vector float){1.8775767e-3f, 1.8775767e-3f, 1.8775767e-3f, 1.8775767e-3f};
    const __vector signed int bias = (__vector signed int){127, 127, 127, 127};
    const __vector unsigned int shift = (__vector unsigned int){23, 23, 23, 23};
    const __vector float zero = (__vector float){0.0f, 0.0f, 0.0f, 0.0f};
    __vector float fl = vec_floor(x);
    __vector float f = vec_sub(x, fl);
    __vector float p = vec_madd(c5, f, c4);
    p = vec_madd(p, f, c3);
    p = vec_madd(p, f, c2);
    p = vec_madd(p, f, c1);
    p = vec_madd(p, f, c0);
    __vector float pow2 = (__vector float)vec_sl(vec_add(vec_cts(fl, 0), bias), shift);
    return vec_madd(p, pow2, zero);
}

/* Softmax using vec_max and altivec_exp2_f32 (2^(z * log2(e))).
 * Falls back to scalar for unaligned pointers or size < 4. */
void softmax_altivec(float *x, int size) {
    if (size <= 0) return;
    if ((((uintptr_t)x & 15u) != 0) || size < 4) {
        softmax_scalar(x, size);
        return;
    }

    float max_val = altivec_max_f32(x, size);
    const __vector float v_zero = (__vector float){0.0f, 0.0f, 0.0f, 0.0f};
    const __vector float v_log2e = (__vector float){
        1.44269504f, 1.44269504f, 1.44269504f, 1.44269504f
    };
    const __vector float v_min_exp = (__vector float){
        -126.0f, -126.0f, -126.0f, -126.0f
    };
    __vector float v_max_splat = altivec_splat_f32(max_val);
    __vector float v_sum = v_zero;

    int i = 0;
    for (; i + 4 <= size; i += 4) {
        __vector float vx = vec_sub(vec_ld(0, x + i), v_max_splat);
        __vector float varg = vec_max(vec_madd(vx, v_log2e, v_zero), v_min_exp);
        __vector float ve = altivec_exp2_f32(varg);
        vec_st(ve, 0, x + i);
        v_sum = vec_add(v_sum, ve);
    }
    float sum = altivec_hsum_f32(v_sum);
    for (; i < size; i++) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }

    float inv_sum = 1.0f / sum;
    __vector float v_inv = altivec_splat_f32(inv_sum);
    i = 0;
    for (; i + 4 <= size; i += 4) {
        vec_st(vec_madd(vec_ld(0, x + i), v_inv, v_zero), 0, x + i);
    }
    for (; i < size; i++) {
        x[i] *= inv_sum;
    }
}

#define G4LM_DCBT(p) __asm__ volatile("dcbt 0,%0" : : "r"(p))
#define G4LM_ALIGNED16(p) ((((uintptr_t)(p)) & 15u) == 0u)

static inline __vector float altivec_dot_sumv(const float *q, const float *k, int dim) {
    __vector float a0 = (__vector float){0.0f, 0.0f, 0.0f, 0.0f};
    __vector float a1 = a0, a2 = a0, a3 = a0;
    int i = 0;
    for (; i + 16 <= dim; i += 16) {
        G4LM_DCBT(k + i + 64);
        G4LM_DCBT(k + i + 72);
        a0 = vec_madd(vec_ld(0, q + i), vec_ld(0, k + i), a0);
        a1 = vec_madd(vec_ld(16, q + i), vec_ld(16, k + i), a1);
        a2 = vec_madd(vec_ld(32, q + i), vec_ld(32, k + i), a2);
        a3 = vec_madd(vec_ld(48, q + i), vec_ld(48, k + i), a3);
    }
    for (; i < dim; i += 4) a0 = vec_madd(vec_ld(0, q + i), vec_ld(0, k + i), a0);
    return vec_add(vec_add(a0, a1), vec_add(a2, a3));
}

void attn_scores_altivec(float *att, const float *q, const float *keys, int dim, int count, float scale) {
    if ((dim & 3) || !G4LM_ALIGNED16(att) || !G4LM_ALIGNED16(q) || !G4LM_ALIGNED16(keys)) {
        attn_scores_scalar(att, q, keys, dim, count, scale);
        return;
    }
    const __vector float v_zero = (__vector float){0.0f, 0.0f, 0.0f, 0.0f};
    __vector float v_scale = altivec_splat_f32(scale);
    int t = 0;
    for (; t + 4 <= count; t += 4) {
        const float *k = keys + (size_t)t * dim;
        __vector float s0 = altivec_dot_sumv(q, k, dim);
        __vector float s1 = altivec_dot_sumv(q, k + dim, dim);
        __vector float s2 = altivec_dot_sumv(q, k + 2 * dim, dim);
        __vector float s3 = altivec_dot_sumv(q, k + 3 * dim, dim);
        /* 4x4 transpose-and-add: lane r = horizontal sum of s_r */
        __vector float h02 = vec_add(vec_mergeh(s0, s2), vec_mergel(s0, s2));
        __vector float h13 = vec_add(vec_mergeh(s1, s3), vec_mergel(s1, s3));
        __vector float sum = vec_add(vec_mergeh(h02, h13), vec_mergel(h02, h13));
        vec_st(vec_madd(sum, v_scale, v_zero), 0, att + t);
    }
    for (; t < count; t++) {
        att[t] = altivec_hsum_f32(altivec_dot_sumv(q, keys + (size_t)t * dim, dim)) * scale;
    }
}

void attn_mix_altivec(float *out, const float *att, const float *vals, int dim, int count) {
    if ((dim & 15) || !G4LM_ALIGNED16(out) || !G4LM_ALIGNED16(vals)) {
        attn_mix_scalar(out, att, vals, dim, count);
        return;
    }
    int t = 0;
    for (; t + 4 <= count; t += 4) {
        const float *v0 = vals + (size_t)t * dim;
        const float *v1 = v0 + dim, *v2 = v1 + dim, *v3 = v2 + dim;
        size_t ahead = (size_t)dim * 4;
        __vector float w0 = altivec_splat_f32(att[t]), w1 = altivec_splat_f32(att[t + 1]);
        __vector float w2 = altivec_splat_f32(att[t + 2]), w3 = altivec_splat_f32(att[t + 3]);
        for (int i = 0; i < dim; i += 16) {
            G4LM_DCBT(v0 + i + ahead); G4LM_DCBT(v0 + i + ahead + 8);
            G4LM_DCBT(v1 + i + ahead); G4LM_DCBT(v1 + i + ahead + 8);
            G4LM_DCBT(v2 + i + ahead); G4LM_DCBT(v2 + i + ahead + 8);
            G4LM_DCBT(v3 + i + ahead); G4LM_DCBT(v3 + i + ahead + 8);
            __vector float o0 = vec_ld(0, out + i), o1 = vec_ld(16, out + i);
            __vector float o2 = vec_ld(32, out + i), o3 = vec_ld(48, out + i);
#define G4LM_MIX(w, v) \
            o0 = vec_madd(w, vec_ld(0, v + i), o0); o1 = vec_madd(w, vec_ld(16, v + i), o1); \
            o2 = vec_madd(w, vec_ld(32, v + i), o2); o3 = vec_madd(w, vec_ld(48, v + i), o3);
            G4LM_MIX(w0, v0) G4LM_MIX(w1, v1) G4LM_MIX(w2, v2) G4LM_MIX(w3, v3)
            vec_st(o0, 0, out + i); vec_st(o1, 16, out + i);
            vec_st(o2, 32, out + i); vec_st(o3, 48, out + i);
        }
    }
    for (; t < count; t++) {
        const float *v = vals + (size_t)t * dim;
        __vector float w = altivec_splat_f32(att[t]);
        for (int i = 0; i < dim; i += 4) {
            vec_st(vec_madd(w, vec_ld(0, v + i), vec_ld(0, out + i)), 0, out + i);
        }
    }
}

void rope_altivec(float *vec, int n_heads, int head_dim, const float *cos_row, const float *sin_row) {
    int half = head_dim / 2;
    if ((half & 3) || !G4LM_ALIGNED16(vec) || !G4LM_ALIGNED16(cos_row) || !G4LM_ALIGNED16(sin_row)) {
        rope_scalar(vec, n_heads, head_dim, cos_row, sin_row);
        return;
    }
    const __vector float v_zero = (__vector float){0.0f, 0.0f, 0.0f, 0.0f};
    for (int h = 0; h < n_heads; h++) {
        float *a = vec + (size_t)h * head_dim;
        float *b = a + half;
        for (int i = 0; i < half; i += 4) {
            __vector float x0 = vec_ld(0, a + i), x1 = vec_ld(0, b + i);
            __vector float c = vec_ld(0, cos_row + i), s = vec_ld(0, sin_row + i);
            vec_st(vec_nmsub(x1, s, vec_madd(x0, c, v_zero)), 0, a + i);
            vec_st(vec_madd(x0, s, vec_madd(x1, c, v_zero)), 0, b + i);
        }
    }
}

/* out = gate * sigmoid(gate) * up, with a refined reciprocal estimate. */
void silu_mul_altivec(float *out, const float *gate, const float *up, int size) {
    if ((size & 3) || !G4LM_ALIGNED16(out) || !G4LM_ALIGNED16(gate) || !G4LM_ALIGNED16(up)) {
        silu_mul_scalar(out, gate, up, size);
        return;
    }
    const __vector float v_zero = (__vector float){0.0f, 0.0f, 0.0f, 0.0f};
    const __vector float v_one = (__vector float){1.0f, 1.0f, 1.0f, 1.0f};
    const __vector float v_nlog2e = (__vector float){-1.44269504f, -1.44269504f, -1.44269504f, -1.44269504f};
    const __vector float v_hi = (__vector float){120.0f, 120.0f, 120.0f, 120.0f};
    const __vector float v_lo = (__vector float){-120.0f, -120.0f, -120.0f, -120.0f};
    for (int i = 0; i < size; i += 4) {
        __vector float g = vec_ld(0, gate + i);
        __vector float e = vec_madd(g, v_nlog2e, v_zero);
        e = altivec_exp2_f32(vec_max(vec_min(e, v_hi), v_lo));
        __vector float den = vec_add(v_one, e);
        __vector float r = vec_re(den);
        r = vec_madd(r, vec_nmsub(den, r, v_one), r);
        r = vec_madd(r, vec_nmsub(den, r, v_one), r);
        vec_st(vec_madd(vec_madd(g, r, v_zero), vec_ld(0, up + i), v_zero), 0, out + i);
    }
}

int argmax_altivec(const float *v, int n) {
    if (n < 8 || !G4LM_ALIGNED16(v)) return argmax_scalar(v, n);
    float m = altivec_max_f32(v, n);
    __vector float vm = altivec_splat_f32(m);
    int i = 0;
    for (; i + 4 <= n; i += 4) if (vec_any_eq(vec_ld(0, v + i), vm)) break;
    for (; i < n; i++) if (v[i] == m) return i;
    return argmax_scalar(v, n);
}

#endif /* __ALTIVEC__ */

/* ============================================================================
 * Backend Dispatch (AltiVec on PowerPC G4, Scalar on reference hosts)
 * ============================================================================ */

static inline void quantize_row_q8(const float *x, int8_t *xq, float *xs,
                                   int32_t *x_sum_block, int n) {
#ifdef __ALTIVEC__
    quantize_row_q8_altivec(x, xq, xs, x_sum_block, n);
#else
    quantize_row_q8_scalar(x, xq, xs, x_sum_block, n);
#endif
}

static inline void matmul_q4_g4(float *xout, const int8_t *xq, const float *xs,
                                const int32_t *x_sum_block, const uint8_t *w,
                                int n, int d) {
#ifdef __ALTIVEC__
    matmul_q4_g4_altivec(xout, xq, xs, x_sum_block, w, n, d);
#else
    matmul_q4_g4_scalar(xout, xq, xs, x_sum_block, w, n, d);
#endif
}

static inline void matmul_q4x4(float *xout, const int8_t *xq, const float *xs,
                               const int32_t *x_sum_block, const uint8_t *w, int n, int d) {
#ifdef __ALTIVEC__
    matmul_q4x4_altivec(xout, xq, xs, x_sum_block, w, n, d);
#else
    matmul_q4x4_scalar(xout, xq, xs, x_sum_block, w, n, d);
#endif
}

static inline void attn_scores(float *att, const float *q, const float *keys, int dim, int count, float scale) {
#ifdef __ALTIVEC__
    attn_scores_altivec(att, q, keys, dim, count, scale);
#else
    attn_scores_scalar(att, q, keys, dim, count, scale);
#endif
}

static inline void attn_mix(float *out, const float *att, const float *vals, int dim, int count) {
#ifdef __ALTIVEC__
    attn_mix_altivec(out, att, vals, dim, count);
#else
    attn_mix_scalar(out, att, vals, dim, count);
#endif
}

static inline void rope(float *vec, int n_heads, int head_dim, const float *cos_row, const float *sin_row) {
#ifdef __ALTIVEC__
    rope_altivec(vec, n_heads, head_dim, cos_row, sin_row);
#else
    rope_scalar(vec, n_heads, head_dim, cos_row, sin_row);
#endif
}

static inline void silu_mul(float *out, const float *gate, const float *up, int size) {
#ifdef __ALTIVEC__
    silu_mul_altivec(out, gate, up, size);
#else
    silu_mul_scalar(out, gate, up, size);
#endif
}

static inline int argmax(const float *v, int n) {
#ifdef __ALTIVEC__
    return argmax_altivec(v, n);
#else
    return argmax_scalar(v, n);
#endif
}

static inline void matmul_q8_0(float *xout, const int8_t *xq, const float *xs,
                               const uint8_t *w, int n, int d) {
#ifdef __ALTIVEC__
    matmul_q8_0_altivec(xout, xq, xs, w, n, d);
#else
    matmul_q8_0_scalar(xout, xq, xs, w, n, d);
#endif
}

static inline void rmsnorm(float *o, const float *x, const float *weight,
                           int size, float eps) {
#ifdef __ALTIVEC__
    rmsnorm_altivec(o, x, weight, size, eps);
#else
    rmsnorm_scalar(o, x, weight, size, eps);
#endif
}

static inline void softmax(float *x, int size) {
#ifdef __ALTIVEC__
    softmax_altivec(x, size);
#else
    softmax_scalar(x, size);
#endif
}

#endif /* G4LM_KERNELS_H */
