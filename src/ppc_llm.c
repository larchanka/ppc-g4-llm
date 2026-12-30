/*
 * ppc_llm.c - Zero-dependency C11 LLM inference engine for PowerPC G4 (AltiVec)
 * and Little-Endian reference hosts (Apple Silicon / x86_64).
 */

#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>

/* ============================================================================
 * 1. Endianness helpers (.g4lm is always Big-Endian)
 * ============================================================================ */

#if defined(__BIG_ENDIAN__) || (defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
#define G4LM_HOST_BIG_ENDIAN 1
#else
#define G4LM_HOST_BIG_ENDIAN 0
#endif

static inline uint16_t read_be16(const void *ptr) {
    uint16_t v;
    memcpy(&v, ptr, sizeof(v));
#if G4LM_HOST_BIG_ENDIAN
    return v;
#else
    return __builtin_bswap16(v);
#endif
}

static inline uint32_t read_be32(const void *ptr) {
    uint32_t v;
    memcpy(&v, ptr, sizeof(v));
#if G4LM_HOST_BIG_ENDIAN
    return v;
#else
    return __builtin_bswap32(v);
#endif
}

static inline float read_bef32(const void *ptr) {
    uint32_t bits = read_be32(ptr);
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

#define READ_BE16(ptr)  read_be16((ptr))
#define READ_BE32(ptr)  read_be32((ptr))
#define READ_BEF32(ptr) read_bef32((ptr))

/* ============================================================================
 * 2. G4LM Header (64 bytes, Big-Endian) & Byte-Level BPE Tokenizer
 * ============================================================================ */

#define G4LM_HEADER_SIZE 64

typedef struct {
    uint32_t version;
    uint32_t arch_type;
    uint32_t dim;
    uint32_t hidden_dim;
    uint32_t n_layers;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t vocab_size;
    uint32_t seq_len;
    float rope_theta;
    float rms_norm_eps;
    uint32_t flags;
    uint32_t head_dim; /* 0 in legacy files => dim / n_heads */
} G4LMHeader;

static inline uint32_t g4lm_head_dim(const G4LMHeader *h) {
    return h->head_dim ? h->head_dim : (h->dim / h->n_heads);
}

static int parse_g4lm_header(const uint8_t *buf, size_t size, G4LMHeader *hdr) {
    if (size < G4LM_HEADER_SIZE) return -1;
    if (memcmp(buf, "G4LM", 4) != 0) return -1;
    hdr->version      = READ_BE32(buf + 4);
    hdr->arch_type    = READ_BE32(buf + 8);
    hdr->dim          = READ_BE32(buf + 12);
    hdr->hidden_dim   = READ_BE32(buf + 16);
    hdr->n_layers     = READ_BE32(buf + 20);
    hdr->n_heads      = READ_BE32(buf + 24);
    hdr->n_kv_heads   = READ_BE32(buf + 28);
    hdr->vocab_size   = READ_BE32(buf + 32);
    hdr->seq_len      = READ_BE32(buf + 36);
    hdr->rope_theta   = READ_BEF32(buf + 40);
    hdr->rms_norm_eps = READ_BEF32(buf + 44);
    hdr->flags        = READ_BE32(buf + 48);
    hdr->head_dim     = READ_BE32(buf + 52);
    return (hdr->version == 1) ? 0 : -1;
}

#include "g4lm_tokenizer.h"

/* ============================================================================
 * 3. Memory Alignment & G4LM Model Loader (mmap)
 * ============================================================================ */

#define G4LM_BLOCK_SIZE   32
#define G4LM_ROW_ALIGN    16
#define G4LM_TENSOR_ALIGN 32

#define G4LM_FLAG_HAS_QKV_BIAS    (1u << 0)
#define G4LM_FLAG_TIED_EMBEDDINGS (1u << 1)
#define G4LM_FLAG_HAS_QK_NORM     (1u << 2)
#define G4LM_FLAG_EMBED_Q4        (1u << 3)

static inline size_t align_up_size(size_t value, size_t alignment) {
    size_t rem = value % alignment;
    return rem == 0 ? value : value + (alignment - rem);
}

static inline size_t soa_scales_padded(int cols) {
    size_t n_blocks = (size_t)(cols / G4LM_BLOCK_SIZE);
    return align_up_size(n_blocks * sizeof(float), G4LM_ROW_ALIGN);
}

static inline size_t q4_g4_row_bytes(int cols) {
    size_t n_blocks = (size_t)(cols / G4LM_BLOCK_SIZE);
    return soa_scales_padded(cols) + n_blocks * 16;
}

static inline size_t q8_0_row_bytes(int cols) {
    return soa_scales_padded(cols) + (size_t)cols;
}

/* GCC 4.0 on Tiger does not define the version macro at all. */
#if defined(__APPLE__) && (!defined(__ENVIRONMENT_MAC_OS_X_VERSION_MIN_REQUIRED__) || \
    __ENVIRONMENT_MAC_OS_X_VERSION_MIN_REQUIRED__ < 1060)
#define G4LM_NO_POSIX_MEMALIGN 1
#endif

void *alloc_aligned32(size_t size) {
    size_t alloc_size = size == 0 ? 32 : align_up_size(size, 32);
#ifdef G4LM_NO_POSIX_MEMALIGN
    /* Mac OS X 10.5 Leopard lacks posix_memalign (introduced in 10.6). */
    void *raw = malloc(alloc_size + 32 + sizeof(void *));
    if (!raw) return NULL;
    uintptr_t addr = ((uintptr_t)raw + sizeof(void *) + 31U) & ~(uintptr_t)31U;
    ((void **)addr)[-1] = raw;
    memset((void *)addr, 0, alloc_size);
    return (void *)addr;
#else
    void *ptr = NULL;
    if (posix_memalign(&ptr, 32, alloc_size) != 0) {
        return NULL;
    }
    memset(ptr, 0, alloc_size);
    return ptr;
#endif
}

void free_aligned32(void *ptr) {
    if (!ptr) return;
#ifdef G4LM_NO_POSIX_MEMALIGN
    free(((void **)ptr)[-1]);
#else
    free(ptr);
#endif
}

/* Convert a Big-Endian float32 vector in mmap to a native 32-byte-aligned float*
 * on Little-Endian hosts; on Big-Endian (PowerPC G4), return a direct pointer. */
static const float *load_f32_vec(const uint8_t *be_ptr, size_t count, float **owned_out) {
#if G4LM_HOST_BIG_ENDIAN
    (void)count;
    *owned_out = NULL;
    return (const float *)be_ptr;
#else
    float *buf = (float *)alloc_aligned32(count * sizeof(float));
    if (!buf) {
        *owned_out = NULL;
        return NULL;
    }
    for (size_t i = 0; i < count; i++) {
        buf[i] = READ_BEF32(be_ptr + i * 4);
    }
    *owned_out = buf;
    return buf;
#endif
}

typedef struct {
    const float *rms_att_weight;   /* [dim] */
    const uint8_t *wqkv;           /* Q4_G4 [q_dim + 2 * kv_dim, dim] */
    const float *bqkv;             /* [q_dim + 2 * kv_dim] or NULL */
    const float *q_norm;           /* [head_dim] or NULL (Qwen3 QK-Norm) */
    const float *k_norm;           /* [head_dim] or NULL (Qwen3 QK-Norm) */
    const uint8_t *wo;             /* Q4_G4 [dim, q_dim] */
    const float *rms_ffn_weight;   /* [dim] */
    const uint8_t *w_gate_up;      /* Q4_G4 [2 * hidden_dim, dim] */
    const uint8_t *w_down;         /* Q4_G4 [dim, hidden_dim] */

    /* Owned native float32 copies on Little-Endian hosts (NULL on PowerPC G4). */
    float *rms_att_owned;
    float *bqkv_owned;
    float *q_norm_owned;
    float *k_norm_owned;
    float *rms_ffn_owned;
    int q4x4; /* weights repacked to Q4_G4x4 */
} LayerWeights;

typedef struct {
    const uint8_t *mmap_base;
    size_t mmap_size;
    G4LMHeader header;
    Tokenizer tokenizer;

    const uint8_t *token_embedding_table; /* Q8_0 [vocab_size, dim] */
    LayerWeights *layers;                 /* [n_layers] */
    const float *rms_final_weight;        /* [dim] */
    float *rms_final_owned;
    const uint8_t *wcls;                  /* Q4_G4 [vocab_size, dim] or NULL if tied */
    int q4x4;                             /* embedding/wcls repacked to Q4_G4x4 */
} G4LMModel;

static const uint8_t *mmap_take_tensor(const uint8_t *base, size_t total_size,
                                       size_t *offset, size_t nbytes) {
    size_t start = align_up_size(*offset, G4LM_TENSOR_ALIGN);
    if (start > total_size || nbytes > total_size - start) {
        return NULL;
    }
    *offset = align_up_size(start + nbytes, G4LM_TENSOR_ALIGN);
    return base + start;
}

void g4lm_free(G4LMModel *m) {
    if (!m) return;
    if (m->layers) {
        for (uint32_t l = 0; l < m->header.n_layers; l++) {
            free_aligned32(m->layers[l].rms_att_owned);
            free_aligned32(m->layers[l].bqkv_owned);
            free_aligned32(m->layers[l].q_norm_owned);
            free_aligned32(m->layers[l].k_norm_owned);
            free_aligned32(m->layers[l].rms_ffn_owned);
        }
        free(m->layers);
    }
    free_aligned32(m->rms_final_owned);
    tokenizer_free(&m->tokenizer);
    if (m->mmap_base && m->mmap_size > 0) {
        munmap((void *)m->mmap_base, m->mmap_size);
    }
    memset(m, 0, sizeof(*m));
}

static int g4lm_validate_header(const G4LMHeader *h) {
    if (h->dim == 0 || (h->dim % G4LM_BLOCK_SIZE) != 0) return -1;
    if (h->hidden_dim == 0 || (h->hidden_dim % G4LM_BLOCK_SIZE) != 0) return -1;
    if (h->n_heads == 0 || h->n_kv_heads == 0) return -1;
    if ((h->n_heads % h->n_kv_heads) != 0) return -1;
    if (h->head_dim == 0 && (h->dim % h->n_heads) != 0) return -1;
    uint32_t head_dim = g4lm_head_dim(h);
    uint32_t q_dim = head_dim * h->n_heads;
    if (head_dim == 0 || (head_dim % 2) != 0 || (q_dim % G4LM_BLOCK_SIZE) != 0) return -1;
    if (h->vocab_size == 0 || h->seq_len == 0) return -1;
    return 0;
}

static int g4lm_map_layer(G4LMModel *m, uint32_t l, size_t *offset) {
    const G4LMHeader *h = &m->header;
    int dim = (int)h->dim;
    int hidden_dim = (int)h->hidden_dim;
    int head_dim = (int)g4lm_head_dim(h);
    int q_dim = head_dim * (int)h->n_heads;
    int kv_dim = head_dim * (int)h->n_kv_heads;
    int qkv_dim = q_dim + 2 * kv_dim;
    int has_bias = (h->flags & G4LM_FLAG_HAS_QKV_BIAS) != 0;
    int has_qk_norm = (h->flags & G4LM_FLAG_HAS_QK_NORM) != 0;

    LayerWeights *lw = &m->layers[l];
    const uint8_t *p = mmap_take_tensor(m->mmap_base, m->mmap_size, offset, (size_t)dim * 4);
    if (!p) return -1;
    lw->rms_att_weight = load_f32_vec(p, (size_t)dim, &lw->rms_att_owned);
    if (!lw->rms_att_weight) return -1;

    lw->wqkv = mmap_take_tensor(m->mmap_base, m->mmap_size, offset,
                                (size_t)qkv_dim * q4_g4_row_bytes(dim));
    if (!lw->wqkv) return -1;

    if (has_bias) {
        p = mmap_take_tensor(m->mmap_base, m->mmap_size, offset, (size_t)qkv_dim * 4);
        if (!p) return -1;
        lw->bqkv = load_f32_vec(p, (size_t)qkv_dim, &lw->bqkv_owned);
        if (!lw->bqkv) return -1;
    }

    if (has_qk_norm) {
        p = mmap_take_tensor(m->mmap_base, m->mmap_size, offset, (size_t)head_dim * 4);
        if (!p) return -1;
        lw->q_norm = load_f32_vec(p, (size_t)head_dim, &lw->q_norm_owned);
        if (!lw->q_norm) return -1;

        p = mmap_take_tensor(m->mmap_base, m->mmap_size, offset, (size_t)head_dim * 4);
        if (!p) return -1;
        lw->k_norm = load_f32_vec(p, (size_t)head_dim, &lw->k_norm_owned);
        if (!lw->k_norm) return -1;
    }

    lw->wo = mmap_take_tensor(m->mmap_base, m->mmap_size, offset,
                              (size_t)dim * q4_g4_row_bytes(q_dim));
    if (!lw->wo) return -1;

    p = mmap_take_tensor(m->mmap_base, m->mmap_size, offset, (size_t)dim * 4);
    if (!p) return -1;
    lw->rms_ffn_weight = load_f32_vec(p, (size_t)dim, &lw->rms_ffn_owned);
    if (!lw->rms_ffn_weight) return -1;

    lw->w_gate_up = mmap_take_tensor(m->mmap_base, m->mmap_size, offset,
                                     (size_t)(2 * hidden_dim) * q4_g4_row_bytes(dim));
    if (!lw->w_gate_up) return -1;

    lw->w_down = mmap_take_tensor(m->mmap_base, m->mmap_size, offset,
                                  (size_t)dim * q4_g4_row_bytes(hidden_dim));
    return lw->w_down ? 0 : -1;
}

int g4lm_load(G4LMModel *m, const char *path) {
    memset(m, 0, sizeof(*m));
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < G4LM_HEADER_SIZE + 4) {
        close(fd);
        return -1;
    }
    m->mmap_size = (size_t)st.st_size;
    m->mmap_base = (const uint8_t *)mmap(NULL, m->mmap_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (m->mmap_base == MAP_FAILED) {
        m->mmap_base = NULL;
        return -1;
    }

    if (parse_g4lm_header(m->mmap_base, m->mmap_size, &m->header) != 0 ||
        g4lm_validate_header(&m->header) != 0) {
        g4lm_free(m);
        return -1;
    }
    const G4LMHeader *h = &m->header;

    size_t offset = G4LM_HEADER_SIZE;
    uint32_t tok_len = READ_BE32(m->mmap_base + offset);
    const uint8_t *tok_sec = mmap_take_tensor(m->mmap_base, m->mmap_size, &offset, 4 + (size_t)tok_len);
    if (!tok_sec || tokenizer_init(&m->tokenizer, tok_sec + 4, tok_len) != 0 ||
        m->tokenizer.vocab_size != h->vocab_size) {
        g4lm_free(m);
        return -1;
    }

    size_t embed_row_bytes = (h->flags & G4LM_FLAG_EMBED_Q4)
        ? q4_g4_row_bytes((int)h->dim)
        : q8_0_row_bytes((int)h->dim);
    m->token_embedding_table = mmap_take_tensor(
        m->mmap_base, m->mmap_size, &offset,
        (size_t)h->vocab_size * embed_row_bytes);
    if (!m->token_embedding_table) {
        g4lm_free(m);
        return -1;
    }

    m->layers = (LayerWeights *)calloc(h->n_layers, sizeof(LayerWeights));
    if (!m->layers) {
        g4lm_free(m);
        return -1;
    }
    for (uint32_t l = 0; l < h->n_layers; l++) {
        if (g4lm_map_layer(m, l, &offset) != 0) {
            g4lm_free(m);
            return -1;
        }
    }

    const uint8_t *rms_f = mmap_take_tensor(m->mmap_base, m->mmap_size, &offset, (size_t)h->dim * 4);
    if (!rms_f) {
        g4lm_free(m);
        return -1;
    }
    m->rms_final_weight = load_f32_vec(rms_f, h->dim, &m->rms_final_owned);
    if (!m->rms_final_weight) {
        g4lm_free(m);
        return -1;
    }

    if ((h->flags & G4LM_FLAG_TIED_EMBEDDINGS) == 0) {
        m->wcls = mmap_take_tensor(m->mmap_base, m->mmap_size, &offset,
                                   (size_t)h->vocab_size * q4_g4_row_bytes((int)h->dim));
        if (!m->wcls) {
            g4lm_free(m);
            return -1;
        }
    }
    return 0;
}

/* ============================================================================
 * 4. Aligned Runtime State (RunState) & RoPE Precomputation
 * ============================================================================ */

typedef struct {
    float prob;
    int index;
} ProbIndex;

typedef struct {
    float *x;           /* [dim] */
    float *xb;          /* [dim] */
    float *xb2;         /* [dim] */
    float *qkv;         /* [dim + 2 * kv_dim] */
    float *gate_up;     /* [2 * hidden_dim] */
    float *hb;          /* [hidden_dim] */
    float *att;         /* [n_heads * seq_len] */
    float *logits;      /* [vocab_size] */

    /* Quantized activation scratch buffer (sized for max(dim, hidden_dim)) */
    int8_t *xq;         /* [max_dim] */
    float *x_scales;    /* [max_dim / 32] */
    int32_t *x_sum_blk; /* [max_dim / 32] */

    /* KV cache: [n_layers, n_kv_heads, seq_len, head_dim] */
    float *key_cache;
    float *value_cache;

    /* Precomputed RoPE tables: [seq_len, head_dim / 2] */
    float *rope_cos;
    float *rope_sin;

    /* Preallocated sampler scratch buffer: [vocab_size] */
    ProbIndex *prob_buf;
} RunState;

void rope_precompute(float *cos_table, float *sin_table,
                     int seq_len, int head_dim, float theta) {
    int half = head_dim / 2;
    for (int pos = 0; pos < seq_len; pos++) {
        float *c_row = cos_table + (size_t)pos * half;
        float *s_row = sin_table + (size_t)pos * half;
        for (int i = 0; i < half; i++) {
            float freq = 1.0f / powf(theta, (float)(2 * i) / (float)head_dim);
            float angle = (float)pos * freq;
            c_row[i] = cosf(angle);
            s_row[i] = sinf(angle);
        }
    }
}

void run_state_free(RunState *s) {
    if (!s) return;
    free_aligned32(s->x);
    free_aligned32(s->xb);
    free_aligned32(s->xb2);
    free_aligned32(s->qkv);
    free_aligned32(s->gate_up);
    free_aligned32(s->hb);
    free_aligned32(s->att);
    free_aligned32(s->logits);
    free_aligned32(s->xq);
    free_aligned32(s->x_scales);
    free_aligned32(s->x_sum_blk);
    free_aligned32(s->key_cache);
    free_aligned32(s->value_cache);
    free_aligned32(s->rope_cos);
    free_aligned32(s->rope_sin);
    free_aligned32(s->prob_buf);
    memset(s, 0, sizeof(*s));
}

int run_state_init(RunState *s, const G4LMHeader *h) {
    memset(s, 0, sizeof(*s));
    size_t dim = h->dim;
    size_t hidden_dim = h->hidden_dim;
    size_t head_dim = g4lm_head_dim(h);
    size_t q_dim = head_dim * h->n_heads;
    size_t kv_dim = head_dim * h->n_kv_heads;
    size_t qkv_dim = q_dim + 2 * kv_dim;
    size_t max_dim = dim > hidden_dim ? dim : hidden_dim;
    if (q_dim > max_dim) max_dim = q_dim;
    size_t max_blocks = max_dim / G4LM_BLOCK_SIZE;
    size_t kv_total = (size_t)h->n_layers * h->seq_len * kv_dim;
    size_t rope_elems = (size_t)h->seq_len * (head_dim / 2);

    s->x           = (float *)alloc_aligned32(dim * sizeof(float));
    s->xb          = (float *)alloc_aligned32((q_dim > dim ? q_dim : dim) * sizeof(float));
    s->xb2         = (float *)alloc_aligned32(dim * sizeof(float));
    s->qkv         = (float *)alloc_aligned32(qkv_dim * sizeof(float));
    s->gate_up     = (float *)alloc_aligned32(2 * hidden_dim * sizeof(float));
    s->hb          = (float *)alloc_aligned32(hidden_dim * sizeof(float));
    s->att         = (float *)alloc_aligned32((size_t)h->n_heads * h->seq_len * sizeof(float));
    s->logits      = (float *)alloc_aligned32((size_t)h->vocab_size * sizeof(float));
    s->xq          = (int8_t *)alloc_aligned32(max_dim * sizeof(int8_t));
    s->x_scales    = (float *)alloc_aligned32(max_blocks * sizeof(float));
    s->x_sum_blk   = (int32_t *)alloc_aligned32(max_blocks * sizeof(int32_t));
    s->key_cache   = (float *)alloc_aligned32(kv_total * sizeof(float));
    s->value_cache = (float *)alloc_aligned32(kv_total * sizeof(float));
    s->rope_cos    = (float *)alloc_aligned32(rope_elems * sizeof(float));
    s->rope_sin    = (float *)alloc_aligned32(rope_elems * sizeof(float));
    s->prob_buf    = (ProbIndex *)alloc_aligned32((size_t)h->vocab_size * sizeof(ProbIndex));

    if (!s->x || !s->xb || !s->xb2 || !s->qkv || !s->gate_up || !s->hb ||
        !s->att || !s->logits || !s->xq || !s->x_scales || !s->x_sum_blk ||
        !s->key_cache || !s->value_cache || !s->rope_cos || !s->rope_sin ||
        !s->prob_buf) {
        run_state_free(s);
        return -1;
    }

    rope_precompute(s->rope_cos, s->rope_sin, (int)h->seq_len, (int)head_dim, h->rope_theta);
    return 0;
}

/* ============================================================================
 * 5. Math Kernels (BACKEND_SCALAR / BACKEND_ALTIVEC)
 * ============================================================================ */

#include "g4lm_kernels.h"

/* ============================================================================
 * 6. Sampler (Greedy, Temperature, Top-P)
 * ============================================================================ */

static float rng_next_f32(uint64_t *state) {
    uint64_t x = *state;
    if (x == 0) x = 0x9e3779b97f4a7c15ULL;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return (float)((x * 0x2545F4914F6CDD1DULL) >> 40) / 16777216.0f;
}

static int argmax_f32(const float *v, int n) {
    return argmax(v, n);
}

/* Max-heap on probability: only the top-p nucleus is ever ordered, not every candidate. */
static void prob_sift_down(ProbIndex *h, int n, int i) {
    ProbIndex x = h[i];
    for (;;) {
        int c = 2 * i + 1;
        if (c >= n) break;
        if (c + 1 < n && h[c + 1].prob > h[c].prob) c++;
        if (h[c].prob <= x.prob) break;
        h[i] = h[c];
        i = c;
    }
    h[i] = x;
}

static int sample_topp(const float *probs, int n, float topp, float coin,
                       ProbIndex *scratch) {
    if (n <= 1) return 0;
    ProbIndex *items = scratch ? scratch : (ProbIndex *)malloc((size_t)n * sizeof(ProbIndex));
    if (!items) return argmax_f32(probs, n);

    float cutoff = (1.0f - topp) / (float)(n - 1);
    int n0 = 0;
    for (int i = 0; i < n; i++) {
        if (probs[i] >= cutoff) {
            items[n0].index = i;
            items[n0].prob = probs[i];
            n0++;
        }
    }
    if (n0 == 0) {
        if (!scratch) free(items);
        return argmax_f32(probs, n);
    }
    for (int i = n0 / 2 - 1; i >= 0; i--) prob_sift_down(items, n0, i);

    /* Pop in descending order; popped items are stored from the end of the array. */
    float cum = 0.0f;
    int popped = 0;
    while (popped < n0) {
        ProbIndex top = items[0];
        int last = n0 - 1 - popped;
        items[0] = items[last];
        items[last] = top;
        popped++;
        if (last > 1) prob_sift_down(items, last, 0);
        cum += top.prob;
        if (cum > topp) break;
    }

    float r = coin * cum;
    float cdf = 0.0f;
    int selected = items[n0 - popped].index;
    for (int i = 0; i < popped; i++) {
        cdf += items[n0 - 1 - i].prob;
        if (r < cdf) {
            selected = items[n0 - 1 - i].index;
            break;
        }
    }
    if (!scratch) free(items);
    return selected;
}

int sample_token_buf(float *logits, int vocab_size, float temperature,
                     float topp, uint64_t *rng_state, ProbIndex *scratch) {
    if (vocab_size <= 0) return 0;
    if (temperature <= 0.0f) {
        return argmax_f32(logits, vocab_size);
    }
    float inv_t = 1.0f / temperature;
    for (int i = 0; i < vocab_size; i++) {
        logits[i] *= inv_t;
    }
    softmax(logits, vocab_size);
    float coin = rng_next_f32(rng_state);
    if (topp > 0.0f && topp < 1.0f) {
        return sample_topp(logits, vocab_size, topp, coin, scratch);
    }
    float cdf = 0.0f;
    for (int i = 0; i < vocab_size; i++) {
        cdf += logits[i];
        if (coin < cdf) return i;
    }
    return vocab_size - 1;
}

int sample_token(float *logits, int vocab_size, float temperature,
                 float topp, uint64_t *rng_state) {
    return sample_token_buf(logits, vocab_size, temperature, topp, rng_state, NULL);
}

/* ============================================================================
 * 7. Transformer Forward Pass (GQA + KV Cache + SwiGLU)
 * ============================================================================ */

/* Q4 matmul on either the file layout or the interleaved layout. */
static inline void matmul_q4(int q4x4, float *xout, const RunState *s, const uint8_t *w, int n, int d) {
    if (q4x4) matmul_q4x4(xout, s->xq, s->x_scales, s->x_sum_blk, w, n, d);
    else matmul_q4_g4(xout, s->xq, s->x_scales, s->x_sum_blk, w, n, d);
}

/* Repack all Q4 tensors in place (copy-on-write private mapping; the file is untouched). */
int g4lm_interleave(G4LMModel *m) {
    const G4LMHeader *h = &m->header;
    int dim = (int)h->dim, hidden = (int)h->hidden_dim, vocab = (int)h->vocab_size;
    int q_dim = (int)(g4lm_head_dim(h) * h->n_heads);
    int qkv_dim = q_dim + 2 * (int)(g4lm_head_dim(h) * h->n_kv_heads);
    const uint8_t *head = m->wcls ? m->wcls
        : ((h->flags & G4LM_FLAG_EMBED_Q4) ? m->token_embedding_table : NULL);
    int embed_q4 = (h->flags & G4LM_FLAG_EMBED_Q4) != 0;
    if ((dim | hidden | qkv_dim) % 4 != 0 || ((head || embed_q4) && vocab % 4 != 0)) return -1;
    if (mprotect((void *)m->mmap_base, m->mmap_size, PROT_READ | PROT_WRITE) != 0) return -1;
    for (uint32_t l = 0; l < h->n_layers; l++) {
        LayerWeights *lw = &m->layers[l];
        if (q4x4_pack_inplace((uint8_t *)lw->wqkv, dim, qkv_dim) != 0 ||
            q4x4_pack_inplace((uint8_t *)lw->wo, q_dim, dim) != 0 ||
            q4x4_pack_inplace((uint8_t *)lw->w_gate_up, dim, 2 * hidden) != 0 ||
            q4x4_pack_inplace((uint8_t *)lw->w_down, hidden, dim) != 0) return -2;
        lw->q4x4 = 1;
    }
    if (embed_q4 && q4x4_pack_inplace((uint8_t *)m->token_embedding_table, dim, vocab) != 0) return -2;
    if (m->wcls && q4x4_pack_inplace((uint8_t *)m->wcls, dim, vocab) != 0) return -2;
    m->q4x4 = 1;
    return mprotect((void *)m->mmap_base, m->mmap_size, PROT_READ) == 0 ? 0 : -2;
}

static void gqa_attention_layer(const G4LMHeader *h, const LayerWeights *lw,
                                RunState *s, int layer_idx, int pos) {
    int dim = (int)h->dim;
    int n_heads = (int)h->n_heads;
    int n_kv_heads = (int)h->n_kv_heads;
    int head_dim = (int)g4lm_head_dim(h);
    int q_dim = head_dim * n_heads;
    int kv_dim = head_dim * n_kv_heads;
    int qkv_dim = q_dim + 2 * kv_dim;

    rmsnorm(s->xb, s->x, lw->rms_att_weight, dim, h->rms_norm_eps);
    quantize_row_q8(s->xb, s->xq, s->x_scales, s->x_sum_blk, dim);
    matmul_q4(lw->q4x4, s->qkv, s, lw->wqkv, dim, qkv_dim);
    if (lw->bqkv) {
        for (int i = 0; i < qkv_dim; i++) s->qkv[i] += lw->bqkv[i];
    }

    float *q = s->qkv;
    float *k = s->qkv + q_dim;
    float *v = s->qkv + q_dim + kv_dim;

    if (lw->q_norm) {
        for (int hd = 0; hd < n_heads; hd++) {
            float *qh = q + (size_t)hd * head_dim;
            rmsnorm(qh, qh, lw->q_norm, head_dim, h->rms_norm_eps);
        }
    }
    if (lw->k_norm) {
        for (int kvh = 0; kvh < n_kv_heads; kvh++) {
            float *kh = k + (size_t)kvh * head_dim;
            rmsnorm(kh, kh, lw->k_norm, head_dim, h->rms_norm_eps);
        }
    }

    const float *cos_row = s->rope_cos + (size_t)pos * (size_t)(head_dim / 2);
    const float *sin_row = s->rope_sin + (size_t)pos * (size_t)(head_dim / 2);
    rope(q, n_heads, head_dim, cos_row, sin_row);
    rope(k, n_kv_heads, head_dim, cos_row, sin_row);

    /* KV cache layout: [layer][kv_head][seq_len][head_dim], contiguous per head. */
    size_t head_span = (size_t)h->seq_len * (size_t)head_dim;
    size_t loff = (size_t)layer_idx * head_span * (size_t)n_kv_heads;
    for (int kvh = 0; kvh < n_kv_heads; kvh++) {
        size_t o = loff + (size_t)kvh * head_span + (size_t)pos * (size_t)head_dim;
        memcpy(s->key_cache + o, k + (size_t)kvh * head_dim, (size_t)head_dim * sizeof(float));
        memcpy(s->value_cache + o, v + (size_t)kvh * head_dim, (size_t)head_dim * sizeof(float));
    }

    /* Query heads sharing a KV head walk its keys/values together in 16 KB tiles, so each
     * tile is read from RAM once and then served from L1. */
    float inv_sqrt_hd = 1.0f / sqrtf((float)head_dim);
    int n_rep = n_heads / n_kv_heads;
    int count = pos + 1;
    int tile = (4096 / head_dim) & ~3;
    if (tile < 4) tile = 4;
    memset(s->xb, 0, (size_t)q_dim * sizeof(float));
    for (int kvh = 0; kvh < n_kv_heads; kvh++) {
        const float *keys = s->key_cache + loff + (size_t)kvh * head_span;
        const float *vals = s->value_cache + loff + (size_t)kvh * head_span;
        int hd0 = kvh * n_rep;
        for (int t = 0; t < count; t += tile) {
            int n = count - t < tile ? count - t : tile;
            for (int hd = hd0; hd < hd0 + n_rep; hd++) {
                attn_scores(s->att + (size_t)hd * h->seq_len + t, q + (size_t)hd * head_dim,
                            keys + (size_t)t * head_dim, head_dim, n, inv_sqrt_hd);
            }
        }
        for (int hd = hd0; hd < hd0 + n_rep; hd++) softmax(s->att + (size_t)hd * h->seq_len, count);
        for (int t = 0; t < count; t += tile) {
            int n = count - t < tile ? count - t : tile;
            for (int hd = hd0; hd < hd0 + n_rep; hd++) {
                attn_mix(s->xb + (size_t)hd * head_dim, s->att + (size_t)hd * h->seq_len + t,
                         vals + (size_t)t * head_dim, head_dim, n);
            }
        }
    }

    quantize_row_q8(s->xb, s->xq, s->x_scales, s->x_sum_blk, q_dim);
    matmul_q4(lw->q4x4, s->xb2, s, lw->wo, q_dim, dim);
    for (int i = 0; i < dim; i++) s->x[i] += s->xb2[i];
}

static void swiglu_ffn_layer(const G4LMHeader *h, const LayerWeights *lw, RunState *s) {
    int dim = (int)h->dim;
    int hidden_dim = (int)h->hidden_dim;

    rmsnorm(s->xb, s->x, lw->rms_ffn_weight, dim, h->rms_norm_eps);
    quantize_row_q8(s->xb, s->xq, s->x_scales, s->x_sum_blk, dim);
    matmul_q4(lw->q4x4, s->gate_up, s, lw->w_gate_up, dim, 2 * hidden_dim);
    silu_mul(s->hb, s->gate_up, s->gate_up + hidden_dim, hidden_dim);
    quantize_row_q8(s->hb, s->xq, s->x_scales, s->x_sum_blk, hidden_dim);
    matmul_q4(lw->q4x4, s->xb, s, lw->w_down, hidden_dim, dim);
    for (int i = 0; i < dim; i++) s->x[i] += s->xb[i];
}

static void dequantize_q4_g4_row(float *out, const uint8_t *w, int row, int dim) {
    int n_blocks = dim / G4LM_BLOCK_SIZE;
    size_t scales_padded = soa_scales_padded(dim);
    size_t row_bytes = scales_padded + (size_t)n_blocks * 16;
    const uint8_t *rs = w + (size_t)row * row_bytes;
    const uint8_t *rq = rs + scales_padded;
    for (int b = 0; b < n_blocks; b++) {
        float s = READ_BEF32(rs + (size_t)b * 4);
        const uint8_t *qb = rq + (size_t)b * 16;
        float *ob = out + (size_t)b * G4LM_BLOCK_SIZE;
        for (int j = 0; j < 16; j++) {
            uint8_t byte = qb[j];
            ob[j]      = (float)((int)(byte & 0x0Fu) - 8) * s;
            ob[j + 16] = (float)((int)(byte >> 4)    - 8) * s;
        }
    }
}

float *transformer_forward(const G4LMModel *m, RunState *s, int token, int pos) {
    const G4LMHeader *h = &m->header;
    int dim = (int)h->dim;
    int vocab_size = (int)h->vocab_size;
    int embed_q4 = (h->flags & G4LM_FLAG_EMBED_Q4) != 0;

    if (embed_q4 && m->q4x4) {
        dequantize_q4x4_row(s->x, m->token_embedding_table, token, dim);
    } else if (embed_q4) {
        dequantize_q4_g4_row(s->x, m->token_embedding_table, token, dim);
    } else {
        dequantize_q8_0_row(s->x, m->token_embedding_table, token, dim);
    }

    for (uint32_t l = 0; l < h->n_layers; l++) {
        gqa_attention_layer(h, &m->layers[l], s, (int)l, pos);
        swiglu_ffn_layer(h, &m->layers[l], s);
    }

    rmsnorm(s->xb, s->x, m->rms_final_weight, dim, h->rms_norm_eps);
    quantize_row_q8(s->xb, s->xq, s->x_scales, s->x_sum_blk, dim);
    if (m->wcls) {
        matmul_q4(m->q4x4, s->logits, s, m->wcls, dim, vocab_size);
    } else if (embed_q4) {
        matmul_q4(m->q4x4, s->logits, s, m->token_embedding_table, dim, vocab_size);
    } else {
        matmul_q8_0(s->logits, s->xq, s->x_scales,
                    m->token_embedding_table, dim, vocab_size);
    }
    return s->logits;
}

/* ============================================================================
 * 8. ChatML Helpers (Formatting & Stop-Token Detection)
 * ============================================================================ */

#include "g4lm_chat.h"

/* ============================================================================
 * 9. CLI Entrypoint (--tokenize, single-prompt generation, -m chat)
 * ============================================================================ */

#ifndef PPC_LLM_NO_MAIN

static double time_in_sec(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (double)tv.tv_sec + (double)tv.tv_usec * 1e-6;
}

static void print_usage(const char *prog) {
    fprintf(stderr,
            "Usage:\n"
            "  %s <model.g4lm> [-m generate|chat] [-p <prompt>] [-s <system>]\n"
            "                  [-n <steps>] [-t <temp>] [--top-p <p>] [--seed <n>] [--interleave]\n"
            "  %s <model.g4lm> --tokenize <text>\n",
            prog, prog);
}

static int run_tokenize_cli(const G4LMModel *m, const char *text) {
    int max_tokens = (int)strlen(text) + 16;
    int *tokens = (int *)malloc((size_t)max_tokens * sizeof(int));
    if (!tokens) {
        fprintf(stderr, "Out of memory\n");
        return 1;
    }
    int n_tokens = tokenizer_encode(&m->tokenizer, text, tokens, max_tokens);
    if (n_tokens < 0) {
        fprintf(stderr, "Tokenization failed\n");
        free(tokens);
        return 1;
    }

    printf("TOKENS:");
    for (int i = 0; i < n_tokens; i++) printf(" %d", tokens[i]);
    printf("\nDECODED:");
    for (int i = 0; i < n_tokens; i++) {
        size_t piece_len = 0;
        const char *piece = tokenizer_decode(&m->tokenizer, tokens[i], &piece_len);
        fwrite(piece, 1, piece_len, stdout);
    }
    printf("\n");
    free(tokens);
    return 0;
}

typedef struct {
    const char *mode;
    const char *prompt;
    const char *system_prompt;
    int steps;
    float temperature;
    float top_p;
    uint64_t seed;
} GenerateConfig;

static int run_generate_cli(const G4LMModel *m, const GenerateConfig *cfg) {
    RunState state;
    if (run_state_init(&state, &m->header) != 0) {
        fprintf(stderr, "Failed to allocate RunState\n");
        return 1;
    }

    int seq_len = (int)m->header.seq_len;
    int *prompt_tokens = (int *)malloc((size_t)seq_len * sizeof(int));
    if (!prompt_tokens) {
        fprintf(stderr, "Out of memory\n");
        run_state_free(&state);
        return 1;
    }

    int n_prompt = 0;
    if (cfg->prompt && cfg->prompt[0] != '\0') {
        n_prompt = tokenizer_encode(&m->tokenizer, cfg->prompt, prompt_tokens, seq_len - 1);
        if (n_prompt < 0) {
            fprintf(stderr, "Prompt tokenization failed\n");
            free(prompt_tokens);
            run_state_free(&state);
            return 1;
        }
    }
    if (n_prompt == 0) {
        prompt_tokens[0] = (m->tokenizer.bos_id < m->header.vocab_size) ? (int)m->tokenizer.bos_id : 0;
        n_prompt = 1;
    }

    if (cfg->prompt && cfg->prompt[0] != '\0') {
        fputs(cfg->prompt, stdout);
        fflush(stdout);
    }

    uint64_t rng = cfg->seed;
    int vocab_size = (int)m->header.vocab_size;
    int eos_id = (int)m->tokenizer.eos_id;
    int pos = 0;
    float *logits = NULL;

    for (int i = 0; i < n_prompt - 1; i++) {
        transformer_forward(m, &state, prompt_tokens[i], pos++);
    }

    /* Start decode timer before the last prompt token so each generated token
     * corresponds 1-to-1 with a timed transformer_forward pass. */
    double t_start = time_in_sec();
    logits = transformer_forward(m, &state, prompt_tokens[n_prompt - 1], pos++);
    int generated = 0;
    int next_tok = sample_token_buf(logits, vocab_size, cfg->temperature,
                                    cfg->top_p, &rng, state.prob_buf);

    while (generated < cfg->steps && pos < seq_len) {
        if (next_tok == eos_id) break;
        size_t piece_len = 0;
        const char *piece = tokenizer_decode(&m->tokenizer, next_tok, &piece_len);
        fwrite(piece, 1, piece_len, stdout);
        fflush(stdout);
        generated++;

        if (generated >= cfg->steps || pos >= seq_len) break;
        logits = transformer_forward(m, &state, next_tok, pos++);
        next_tok = sample_token_buf(logits, vocab_size, cfg->temperature,
                                    cfg->top_p, &rng, state.prob_buf);
    }

    double elapsed = time_in_sec() - t_start;
    printf("\n");
    if (generated > 0 && elapsed > 0.0) {
        fprintf(stderr, "[generated %d tokens in %.2f s (%.2f tok/s)]\n",
                generated, elapsed, (double)generated / elapsed);
    }

    free(prompt_tokens);
    run_state_free(&state);
    return 0;
}

static void chat_strip_newline(char *s) {
    size_t len = strlen(s);
    while (len > 0 && (s[len - 1] == '\n' || s[len - 1] == '\r')) {
        s[--len] = '\0';
    }
}

static int run_chat_turn(const G4LMModel *m, RunState *state,
                         const GenerateConfig *cfg, int *tokens,
                         int n_turn, int *pos, int im_end_id, uint64_t *rng) {
    int seq_len = (int)m->header.seq_len;
    int vocab_size = (int)m->header.vocab_size;
    int eos_id = (int)m->tokenizer.eos_id;

    for (int i = 0; i < n_turn - 1; i++) {
        transformer_forward(m, state, tokens[i], (*pos)++);
    }

    double t_start = time_in_sec();
    float *logits = transformer_forward(m, state, tokens[n_turn - 1], (*pos)++);
    int next_tok = sample_token_buf(logits, vocab_size, cfg->temperature,
                                    cfg->top_p, rng, state->prob_buf);
    int generated = 0;

    while (generated < cfg->steps && *pos < seq_len) {
        if (chatml_is_stop_token(next_tok, eos_id, im_end_id)) break;
        size_t piece_len = 0;
        const char *piece = tokenizer_decode(&m->tokenizer, next_tok, &piece_len);
        fwrite(piece, 1, piece_len, stdout);
        fflush(stdout);
        generated++;

        if (generated >= cfg->steps || *pos >= seq_len) break;
        logits = transformer_forward(m, state, next_tok, (*pos)++);
        next_tok = sample_token_buf(logits, vocab_size, cfg->temperature,
                                    cfg->top_p, rng, state->prob_buf);
    }

    double elapsed = time_in_sec() - t_start;
    printf("\n");
    fflush(stdout);
    if (generated > 0 && elapsed > 0.0) {
        fprintf(stderr, "[%d tok, %.2f tok/s, ctx %d/%d]\n",
                generated, (double)generated / elapsed, *pos, seq_len);
    }
    return 0;
}

static int run_chat_cli(const G4LMModel *m, const GenerateConfig *cfg) {
    RunState state;
    if (run_state_init(&state, &m->header) != 0) {
        fprintf(stderr, "Failed to allocate RunState\n");
        return 1;
    }

    int seq_len = (int)m->header.seq_len;
    int *tokens = (int *)malloc((size_t)seq_len * sizeof(int));
    char *line = (char *)malloc(4096);
    char *formatted = (char *)malloc(8192);
    if (!tokens || !line || !formatted) {
        fprintf(stderr, "Out of memory\n");
        free(tokens); free(line); free(formatted);
        run_state_free(&state);
        return 1;
    }

    int im_end_id = tokenizer_find_token(&m->tokenizer, "<|im_end|>");
    uint64_t rng = cfg->seed;
    int pos = 0;

    fprintf(stderr, "ChatML mode (type /quit or Ctrl-D to exit, seq_len=%d)\n", seq_len);
    for (;;) {
        fprintf(stderr, "> ");
        fflush(stderr);
        if (!fgets(line, 4096, stdin)) break;
        chat_strip_newline(line);
        if (line[0] == '\0') continue;
        if (strcmp(line, "/quit") == 0 || strcmp(line, "/exit") == 0) break;

        if (chatml_format_turn(formatted, 8192, cfg->system_prompt, line, pos == 0) < 0) {
            fprintf(stderr, "Input too long\n");
            continue;
        }
        int n_turn = tokenizer_encode(&m->tokenizer, formatted, tokens, seq_len - 1);
        if (n_turn <= 0) continue;

        /* Prevent KV-cache / seq_len overflow by resetting context cleanly */
        if (pos + n_turn >= seq_len - 1) {
            fprintf(stderr, "[context full (%d/%d), resetting conversation]\n", pos, seq_len);
            pos = 0;
            if (chatml_format_turn(formatted, 8192, cfg->system_prompt, line, 1) < 0) continue;
            n_turn = tokenizer_encode(&m->tokenizer, formatted, tokens, seq_len - 1);
            if (n_turn <= 0 || n_turn >= seq_len - 1) {
                fprintf(stderr, "Prompt exceeds seq_len (%d)\n", seq_len);
                continue;
            }
        }
        run_chat_turn(m, &state, cfg, tokens, n_turn, &pos, im_end_id, &rng);
    }

    free(tokens);
    free(line);
    free(formatted);
    run_state_free(&state);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }

    const char *model_path = argv[1];
    G4LMModel model;
    if (g4lm_load(&model, model_path) != 0) {
        fprintf(stderr, "Failed to load model: %s\n", model_path);
        return 1;
    }

    if (argc >= 4 && strcmp(argv[2], "--tokenize") == 0) {
        int rc = run_tokenize_cli(&model, argv[3]);
        g4lm_free(&model);
        return rc;
    }

    int interleave = 0;
    GenerateConfig cfg = { "generate", "", NULL, 64, 0.0f, 0.9f, 42ULL };
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "-m") == 0 && i + 1 < argc) {
            cfg.mode = argv[++i];
        } else if (strcmp(argv[i], "-p") == 0 && i + 1 < argc) {
            cfg.prompt = argv[++i];
        } else if (strcmp(argv[i], "-s") == 0 && i + 1 < argc) {
            cfg.system_prompt = argv[++i];
        } else if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            cfg.steps = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-t") == 0 && i + 1 < argc) {
            cfg.temperature = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) {
            cfg.top_p = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            cfg.seed = (uint64_t)strtoull(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--interleave") == 0) {
            interleave = 1;
        } else {
            print_usage(argv[0]);
            g4lm_free(&model);
            return 1;
        }
    }

    if (interleave) {
        double t0 = time_in_sec();
        if (g4lm_interleave(&model) != 0) {
            fprintf(stderr, "Failed to interleave weights\n");
            g4lm_free(&model);
            return 1;
        }
        fprintf(stderr, "[weights interleaved in %.2f s]\n", time_in_sec() - t0);
    }

    int rc = 0;
    if (strcmp(cfg.mode, "chat") == 0) {
        rc = run_chat_cli(&model, &cfg);
    } else if (strcmp(cfg.mode, "generate") == 0) {
        rc = run_generate_cli(&model, &cfg);
    } else {
        fprintf(stderr, "Unknown mode: %s (expected 'generate' or 'chat')\n", cfg.mode);
        rc = 1;
    }
    g4lm_free(&model);
    return rc;
}
#endif
