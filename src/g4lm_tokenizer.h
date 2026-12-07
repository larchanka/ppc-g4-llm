/*
 * g4lm_tokenizer.h - Byte-Level BPE tokenizer loader, encoder, and decoder.
 * Included by src/ppc_llm.c after READ_BE16/READ_BE32 endianness helpers.
 */

#ifndef G4LM_TOKENIZER_H
#define G4LM_TOKENIZER_H

typedef struct {
    uint32_t vocab_size;
    uint32_t n_merges;
    uint32_t bos_id;
    uint32_t eos_id;
    uint32_t n_special;

    const uint8_t **vocab_bytes;
    uint16_t *vocab_lens;
    int32_t byte_to_id[256];
    uint32_t *special_ids;

    uint32_t merge_cap;
    uint64_t *merge_keys;
    uint32_t *merge_rank;
    uint32_t *merge_out;
} Tokenizer;

static inline uint32_t hash_pair(uint64_t key, uint32_t mask) {
    key ^= key >> 33;
    key *= 0xff51afd7ed558ccdULL;
    key ^= key >> 33;
    key *= 0xc4ceb9fe1a85ec53ULL;
    key ^= key >> 33;
    return (uint32_t)key & mask;
}

static void merge_table_insert(Tokenizer *tok, uint32_t left, uint32_t right,
                               uint32_t rank, uint32_t out_id) {
    uint64_t key = ((uint64_t)left << 32) | (uint64_t)right;
    uint32_t mask = tok->merge_cap - 1;
    uint32_t slot = hash_pair(key, mask);
    while (tok->merge_keys[slot] != UINT64_MAX && tok->merge_keys[slot] != key) {
        slot = (slot + 1) & mask;
    }
    if (tok->merge_keys[slot] == UINT64_MAX) {
        tok->merge_keys[slot] = key;
        tok->merge_rank[slot] = rank;
        tok->merge_out[slot] = out_id;
    }
}

static int merge_table_lookup(const Tokenizer *tok, uint32_t left, uint32_t right,
                              uint32_t *out_rank, uint32_t *out_id) {
    uint64_t key = ((uint64_t)left << 32) | (uint64_t)right;
    uint32_t mask = tok->merge_cap - 1;
    uint32_t slot = hash_pair(key, mask);
    while (tok->merge_keys[slot] != UINT64_MAX) {
        if (tok->merge_keys[slot] == key) {
            *out_rank = tok->merge_rank[slot];
            *out_id = tok->merge_out[slot];
            return 1;
        }
        slot = (slot + 1) & mask;
    }
    return 0;
}

static void tokenizer_free(Tokenizer *tok) {
    free(tok->vocab_bytes);
    free(tok->vocab_lens);
    free(tok->special_ids);
    free(tok->merge_keys);
    free(tok->merge_rank);
    free(tok->merge_out);
    memset(tok, 0, sizeof(*tok));
}

static int tokenizer_init(Tokenizer *tok, const uint8_t *data, size_t len) {
    memset(tok, 0, sizeof(*tok));
    if (len < 20) return -1;

    tok->vocab_size = READ_BE32(data + 0);
    tok->n_merges   = READ_BE32(data + 4);
    tok->bos_id     = READ_BE32(data + 8);
    tok->eos_id     = READ_BE32(data + 12);
    tok->n_special  = READ_BE32(data + 16);

    for (int i = 0; i < 256; i++) tok->byte_to_id[i] = -1;

    tok->vocab_bytes = (const uint8_t **)calloc(tok->vocab_size, sizeof(uint8_t *));
    tok->vocab_lens  = (uint16_t *)calloc(tok->vocab_size, sizeof(uint16_t));
    if (!tok->vocab_bytes || !tok->vocab_lens) {
        tokenizer_free(tok);
        return -1;
    }

    size_t pos = 20;
    for (uint32_t i = 0; i < tok->vocab_size; i++) {
        if (pos + 2 > len) { tokenizer_free(tok); return -1; }
        uint16_t blen = READ_BE16(data + pos);
        pos += 2;
        if (pos + blen > len) { tokenizer_free(tok); return -1; }
        tok->vocab_bytes[i] = data + pos;
        tok->vocab_lens[i] = blen;
        if (blen == 1 && tok->byte_to_id[data[pos]] < 0) {
            tok->byte_to_id[data[pos]] = (int32_t)i;
        }
        pos += blen;
    }

    if (tok->n_merges > (len - pos) / 12) { tokenizer_free(tok); return -1; }
    uint64_t min_cap = (uint64_t)tok->n_merges * 2ULL + 16ULL;
    if (min_cap > (1ULL << 30)) { tokenizer_free(tok); return -1; }
    uint32_t cap = 16;
    while ((uint64_t)cap < min_cap) cap <<= 1;
    tok->merge_cap  = cap;
    tok->merge_keys = (uint64_t *)malloc(cap * sizeof(uint64_t));
    tok->merge_rank = (uint32_t *)malloc(cap * sizeof(uint32_t));
    tok->merge_out  = (uint32_t *)malloc(cap * sizeof(uint32_t));
    if (!tok->merge_keys || !tok->merge_rank || !tok->merge_out) {
        tokenizer_free(tok);
        return -1;
    }
    for (uint32_t i = 0; i < cap; i++) tok->merge_keys[i] = UINT64_MAX;

    for (uint32_t r = 0; r < tok->n_merges; r++) {
        uint32_t left   = READ_BE32(data + pos + 0);
        uint32_t right  = READ_BE32(data + pos + 4);
        uint32_t merged = READ_BE32(data + pos + 8);
        pos += 12;
        if (left >= tok->vocab_size || right >= tok->vocab_size || merged >= tok->vocab_size) {
            tokenizer_free(tok);
            return -1;
        }
        merge_table_insert(tok, left, right, r, merged);
    }

    if (tok->n_special > 0) {
        if (tok->n_special > (len - pos) / 4) { tokenizer_free(tok); return -1; }
        tok->special_ids = (uint32_t *)malloc(tok->n_special * sizeof(uint32_t));
        if (!tok->special_ids) { tokenizer_free(tok); return -1; }
        for (uint32_t i = 0; i < tok->n_special; i++) {
            uint32_t sid = READ_BE32(data + pos);
            pos += 4;
            if (sid >= tok->vocab_size) { tokenizer_free(tok); return -1; }
            tok->special_ids[i] = sid;
        }
    }
    return 0;
}

const char *tokenizer_decode(const Tokenizer *tok, int token_id, size_t *out_len) {
    if (token_id < 0 || (uint32_t)token_id >= tok->vocab_size) {
        if (out_len) *out_len = 0;
        return "";
    }
    if (out_len) *out_len = tok->vocab_lens[token_id];
    return (const char *)tok->vocab_bytes[token_id];
}

/* --- UTF-8 codepoint classification for GPT-2 ByteLevel pre-tokenization --- */

static size_t utf8_next_cp(const uint8_t *s, size_t len, uint32_t *cp) {
    if (len == 0) return 0;
    uint8_t c = s[0];
    if (c < 0x80) { *cp = c; return 1; }
    if ((c & 0xE0) == 0xC0 && len >= 2) {
        *cp = ((uint32_t)(c & 0x1F) << 6) | (s[1] & 0x3F);
        return 2;
    }
    if ((c & 0xF0) == 0xE0 && len >= 3) {
        *cp = ((uint32_t)(c & 0x0F) << 12) | ((uint32_t)(s[1] & 0x3F) << 6) | (s[2] & 0x3F);
        return 3;
    }
    if ((c & 0xF8) == 0xF0 && len >= 4) {
        *cp = ((uint32_t)(c & 0x07) << 18) | ((uint32_t)(s[1] & 0x3F) << 12) |
              ((uint32_t)(s[2] & 0x3F) << 6) | (s[3] & 0x3F);
        return 4;
    }
    *cp = c;
    return 1;
}

static int cp_is_space(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' || cp == '\v';
}

static int cp_is_digit(uint32_t cp) {
    return cp >= '0' && cp <= '9';
}

static int cp_is_letter(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return 1;
    /* Latin-1 Supplement letters, Latin Extended, Greek, Cyrillic, CJK */
    if ((cp >= 0x00C0 && cp <= 0x024F && cp != 0x00D7 && cp != 0x00F7)) return 1;
    if (cp >= 0x0370 && cp <= 0x052F) return 1;
    if (cp >= 0x4E00 && cp <= 0x9FFF) return 1;
    return 0;
}

static size_t match_contraction(const uint8_t *s, size_t len) {
    if (len < 2 || s[0] != '\'') return 0;
    uint8_t c1 = s[1];
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    if (len >= 3) {
        uint8_t c2 = s[2];
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
            return 3;
        }
    }
    return 0;
}

static size_t scan_while(const uint8_t *s, size_t len, int (*pred)(uint32_t)) {
    size_t i = 0;
    while (i < len) {
        uint32_t cp = 0;
        size_t step = utf8_next_cp(s + i, len - i, &cp);
        if (!pred(cp)) break;
        i += step;
    }
    return i;
}

static int cp_is_other(uint32_t cp) {
    return !cp_is_space(cp) && !cp_is_letter(cp) && !cp_is_digit(cp);
}

/* Match next GPT-2 ByteLevel regex chunk in s[0..len). */
static size_t next_pretok_chunk(const uint8_t *s, size_t len) {
    size_t c_len = match_contraction(s, len);
    if (c_len > 0) return c_len;

    size_t start = (s[0] == ' ' && len > 1) ? 1 : 0;
    uint32_t cp = 0;
    utf8_next_cp(s + start, len - start, &cp);

    if (cp_is_letter(cp)) return start + scan_while(s + start, len - start, cp_is_letter);
    if (cp_is_digit(cp))  return start + scan_while(s + start, len - start, cp_is_digit);
    if (cp_is_other(cp))  return start + scan_while(s + start, len - start, cp_is_other);

    /* Whitespace run: \s+(?!\S)|\s+ */
    size_t ws = scan_while(s, len, cp_is_space);
    if (ws > 1 && ws < len) return ws - 1;
    return ws > 0 ? ws : 1;
}

static int match_special_token(const Tokenizer *tok, const uint8_t *s, size_t len,
                               uint32_t *out_id, size_t *out_len) {
    size_t best_len = 0;
    uint32_t best_id = 0;
    for (uint32_t i = 0; i < tok->n_special; i++) {
        uint32_t sid = tok->special_ids[i];
        size_t slen = tok->vocab_lens[sid];
        if (slen > best_len && slen <= len && memcmp(s, tok->vocab_bytes[sid], slen) == 0) {
            best_len = slen;
            best_id = sid;
        }
    }
    if (best_len > 0) {
        *out_id = best_id;
        *out_len = best_len;
        return 1;
    }
    return 0;
}

static int bpe_encode_chunk(const Tokenizer *tok, const uint8_t *chunk, size_t chunk_len,
                            int *out_tokens, int max_tokens) {
    if (chunk_len == 0) return 0;
    uint32_t *ids = (uint32_t *)malloc(chunk_len * sizeof(uint32_t));
    if (!ids) return -1;

    size_t n = 0;
    for (size_t i = 0; i < chunk_len; i++) {
        int32_t tid = tok->byte_to_id[chunk[i]];
        if (tid >= 0) ids[n++] = (uint32_t)tid;
    }

    while (n >= 2) {
        uint32_t best_rank = UINT32_MAX;
        uint32_t best_merged = 0;
        size_t best_idx = SIZE_MAX;

        for (size_t i = 0; i + 1 < n; i++) {
            uint32_t rank = 0, merged = 0;
            if (merge_table_lookup(tok, ids[i], ids[i + 1], &rank, &merged) && rank < best_rank) {
                best_rank = rank;
                best_merged = merged;
                best_idx = i;
            }
        }
        if (best_idx == SIZE_MAX) break;
        ids[best_idx] = best_merged;
        memmove(ids + best_idx + 1, ids + best_idx + 2, (n - best_idx - 2) * sizeof(uint32_t));
        n--;
    }

    int count = (int)n;
    if (count > max_tokens) count = max_tokens;
    for (int i = 0; i < count; i++) out_tokens[i] = (int)ids[i];
    free(ids);
    return count;
}

int tokenizer_encode(const Tokenizer *tok, const char *text,
                     int *out_tokens, int max_tokens) {
    const uint8_t *s = (const uint8_t *)text;
    size_t len = strlen(text);
    size_t pos = 0;
    int total = 0;

    while (pos < len && total < max_tokens) {
        uint32_t sid = 0;
        size_t slen = 0;
        if (match_special_token(tok, s + pos, len - pos, &sid, &slen)) {
            out_tokens[total++] = (int)sid;
            pos += slen;
            continue;
        }
        /* Find distance to next special token so pre-tokenizer doesn't cross it */
        size_t seg_end = pos + 1;
        while (seg_end < len) {
            uint32_t tmp_id = 0;
            size_t tmp_len = 0;
            if (match_special_token(tok, s + seg_end, len - seg_end, &tmp_id, &tmp_len)) break;
            seg_end++;
        }
        while (pos < seg_end && total < max_tokens) {
            size_t clen = next_pretok_chunk(s + pos, seg_end - pos);
            int added = bpe_encode_chunk(tok, s + pos, clen, out_tokens + total, max_tokens - total);
            if (added < 0) return -1;
            total += added;
            pos += clen;
        }
    }
    return total;
}

#endif /* G4LM_TOKENIZER_H */
