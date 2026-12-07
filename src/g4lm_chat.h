/*
 * g4lm_chat.h — ChatML formatting & stop-token helpers for ppc-g4-llm.
 * Included by src/ppc_llm.c.
 */

#ifndef G4LM_CHAT_H
#define G4LM_CHAT_H

static inline int tokenizer_find_token(const Tokenizer *t, const char *str) {
    size_t slen = strlen(str);
    for (uint32_t i = 0; i < t->vocab_size; i++) {
        size_t piece_len = 0;
        const char *piece = tokenizer_decode(t, (int)i, &piece_len);
        if (piece_len == slen && memcmp(piece, str, slen) == 0) {
            return (int)i;
        }
    }
    return -1;
}

static int chatml_format_turn(char *out, size_t out_cap, const char *system_prompt,
                              const char *user_msg, int is_first_turn) {
    int n = 0;
    if (is_first_turn) {
        if (system_prompt && system_prompt[0] != '\0') {
            n = snprintf(out, out_cap,
                         "<|im_start|>system\n%s<|im_end|>\n"
                         "<|im_start|>user\n%s<|im_end|>\n"
                         "<|im_start|>assistant\n",
                         system_prompt, user_msg);
        } else {
            n = snprintf(out, out_cap,
                         "<|im_start|>user\n%s<|im_end|>\n"
                         "<|im_start|>assistant\n",
                         user_msg);
        }
    } else {
        n = snprintf(out, out_cap,
                     "<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n"
                     "<|im_start|>assistant\n",
                     user_msg);
    }
    if (n < 0 || (size_t)n >= out_cap) return -1;
    return n;
}

static int chatml_is_stop_token(int tok, int eos_id, int im_end_id) {
    return (tok == eos_id || (im_end_id >= 0 && tok == im_end_id)) ? 1 : 0;
}

#endif /* G4LM_CHAT_H */
