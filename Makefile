HOST_CC ?= clang
HOST_CFLAGS ?= -O2 -std=c11 -Wall -Wextra -DHOST_LITTLE_ENDIAN

G4_CC ?= gcc-mp-12
G4_CFLAGS ?= -O3 -std=c11 -mcpu=7450 -mtune=7450 -maltivec -mabi=altivec -fno-math-errno

LDLIBS := -lm
BUILD_DIR := build

.PHONY: host test g4 test_g4 test_g4_scalar check_altivec clean

host:
	@mkdir -p $(BUILD_DIR)
	$(HOST_CC) $(HOST_CFLAGS) src/ppc_llm.c $(LDLIBS) -o $(BUILD_DIR)/ppc_llm_host

test:
	@mkdir -p $(BUILD_DIR)
	$(HOST_CC) $(HOST_CFLAGS) -DPPC_LLM_NO_MAIN tests/test_kernels.c $(LDLIBS) -o $(BUILD_DIR)/test_kernels
	./$(BUILD_DIR)/test_kernels

g4:
	@mkdir -p $(BUILD_DIR)
	$(G4_CC) $(G4_CFLAGS) src/ppc_llm.c $(LDLIBS) -o $(BUILD_DIR)/ppc_llm_g4

test_g4:
	@mkdir -p $(BUILD_DIR)
	$(G4_CC) $(G4_CFLAGS) -DPPC_LLM_NO_MAIN tests/test_kernels.c $(LDLIBS) -o $(BUILD_DIR)/test_kernels_g4
	./$(BUILD_DIR)/test_kernels_g4

# Apple GCC enables AltiVec from -mcpu=7450 alone, so it must be disabled explicitly.
test_g4_scalar:
	@mkdir -p $(BUILD_DIR)
	$(G4_CC) $(filter-out -maltivec -mabi=altivec,$(G4_CFLAGS)) -mno-altivec -DPPC_LLM_NO_MAIN tests/test_kernels.c $(LDLIBS) -o $(BUILD_DIR)/test_kernels_g4_scalar
	./$(BUILD_DIR)/test_kernels_g4_scalar

check_altivec:
	@printf '%s\n' \
	  '#include <stdint.h>' \
	  '#include <stddef.h>' \
	  '#include <stdbool.h>' \
	  'float fabsf(float); float roundf(float); float sqrtf(float);' \
	  'float expf(float); float cosf(float); float sinf(float);' \
	  'void *malloc(size_t); void free(void *);' \
	  'void *memcpy(void *, const void *, size_t); void *memset(void *, int, size_t);' \
	  '#define G4LM_BLOCK_SIZE 32' \
	  'static inline float READ_BEF32(const uint8_t *p) { float f; __builtin_memcpy(&f, p, 4); return f; }' \
	  'static inline size_t soa_scales_padded(int n) { size_t s = (size_t)(n / G4LM_BLOCK_SIZE) * 4; return (s + 15u) & ~15u; }' \
	  '#include "src/g4lm_kernels.h"' \
	  '#if !defined(__ALTIVEC__) || !defined(PPC_LLM_HAS_ALTIVEC) || !defined(__BIG_ENDIAN__)' \
	  '#error "AltiVec or Big-Endian was not enabled"' \
	  '#endif' \
	| $(HOST_CC) --target=powerpc-unknown-linux-gnu -mcpu=7450 -maltivec -O3 -std=c11 -Wall -Wextra -fsyntax-only -x c -
	@echo "PASS check_altivec (PowerPC 7450 Big-Endian + AltiVec Sema)"

clean:
	rm -rf $(BUILD_DIR)/*
