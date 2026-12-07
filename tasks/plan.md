# Implementation Plan: `ppc-g4-llm`

## Overview
Build `ppc-g4-llm` from scratch: a zero-dependency C11 LLM inference engine targeting **PowerPC G4 (MPC7447/7447A, Mac OS X 10.5 Leopard, Big-Endian, AltiVec)** with a companion Python exporter (`tools/export.py`) that converts HuggingFace Llama/SmolLM2/Qwen2.5 models into a single 32-byte-aligned, Big-Endian `.g4lm` binary file. We will build bottom-up and verify on Apple Silicon (`BACKEND_SCALAR`) against PyTorch first, then implement and verify `BACKEND_ALTIVEC` natively on the iBook G4.

## Architecture Decisions
- **Token embedding table (`Q8_0`):** Stored in `Q8_0` (block size 32, SoA per row: `float scales[n_blocks]` + `int8_t qs[dim]`, 16-byte aligned). Keeps `SmolLM2-135M` (~49,152 × 576) at ~29 MB instead of ~113 MB and supports fast row lookup as well as tied `wcls` matmul over the 133 MHz bus.
- **Weight quantization (`Q4_G4`):** Block size 32, unsigned 4-bit `[0..15]` with zero-point `8` (`w ≈ d * (q - 8)`), stored as row-wise Structure of Arrays (`float scales[n_blocks]` + `uint8_t qs[n_blocks * 16]`, 16-byte aligned) so `vec_ld` is always 16-byte aligned.
- **Endianness:** `.g4lm` is strictly Big-Endian (`>I`, `>f`). C code uses `READ_BE32` / `READ_BEF32` macros (no-op on `__BIG_ENDIAN__`, `__builtin_bswap32` on Little-Endian hosts).
- **Single-file engine (`src/ppc_llm.c`):** Pure C11, standard libc + `<altivec.h>` guarded by `#ifdef __ALTIVEC__`. Every `BACKEND_ALTIVEC` kernel has an exact `BACKEND_SCALAR` reference.
- **Verification strategy:** Synthetic unit tests (`tests/test_kernels.c`) + PyTorch greedy-decoding parity on Apple Silicon host, followed by native GCC compilation and parity/benchmarking on the iBook G4.
- **CLI progression:** Single-prompt completion CLI (`-p`, `-n`, `-t`) in Core Features; interactive ChatML chat mode and Qwen2.5 (`arch_type=2`, QKV-bias) support in Polish.

---

## Dependency Graph

```
Task 1: Project scaffold, Makefile & Python venv
   │
   ├── Task 2: .g4lm binary format spec + Q4_G4 / Q8_0 quantization (export.py)
   │      │
   │      └── Task 3: BPE tokenizer packing in export.py & loader/decoder in C
   │
   └── Task 4: C engine foundation (BE macros, mmap loader, aligned buffers, scalar kernels)
          │
          ├── Task 5: Kernel unit tests (tests/test_kernels.c)
          │
          └── Task 6: Scalar Transformer forward pass + single-prompt CLI (SmolLM2-135M)
                 │
                 ├── Task 7: PyTorch greedy-decoding parity check on Apple Silicon
                 │
                 └── Task 8: AltiVec kernels (quantize_row_q8, matmul_q4_g4, matmul_q8_0, vec_dst)
                        │
                        ├── Task 9: AltiVec nonlinearities (RMSNorm, Softmax, SiLU)
                        │
                        └── Task 10: Native iBook G4 build, test_kernels & SmolLM2-135M parity/benchmark
                               │
                               └── Task 11: Interactive ChatML CLI + Qwen2.5 (QKV bias) support
```

---

## Detailed Task Breakdown

### Phase 1: Foundation & Binary Format

## Task 1: Project scaffold, build targets, and Python environment
**Description:** Set up the directory layout (`src/`, `tools/`, `tests/`, `build/`), a `Makefile` with host (`clang -O2 -DHOST_LITTLE_ENDIAN`) and iBook G4 (`gcc-mp-12 -O3 -mcpu=7450 -maltivec -mabi=altivec`) targets, `.gitignore`, and the local Python `.venv` for `tools/export.py`.

**Acceptance criteria:**
- [ ] `src/`, `tools/`, `tests/`, `build/` directories exist; `.gitignore` ignores `build/`, `.venv/`, `*.g4lm`.
- [ ] `Makefile` defines `host`, `test`, `g4`, and `clean` targets matching `docs/instructions.md`.
- [ ] `.venv` is created with `torch`, `safetensors`, `transformers`, and `numpy` installed.

**Verification:**
- [ ] `.venv/bin/python -c "import torch, safetensors, transformers, numpy"` exits 0.
- [ ] `make -n host` and `make -n g4` print the expected compiler commands.

**Dependencies:** None
**Files likely touched:** `Makefile`, `.gitignore`
**Estimated scope:** Small (2 files)

---

## Task 2: Model exporter (`tools/export.py`) — header, Q4_G4, and Q8_0 weights
**Description:** Implement `tools/export.py` to download/load a HuggingFace Llama/SmolLM2 model, validate/pad inner dimensions to multiples of 32, fuse `q/k/v` into `wqkv` and `gate/up` into `w_gate_up`, quantize `token_embedding_table` to `Q8_0` (SoA) and linear weights to `Q4_G4` (SoA), and write the 64-byte Big-Endian `G4LMHeader` plus 32-byte-aligned tensor sections.

**Acceptance criteria:**
- [ ] Exports `HuggingFaceTB/SmolLM2-135M-Instruct` to `build/smollm2-135m.g4lm` without errors.
- [ ] All header fields, scales, and `float32` tensors are written in Big-Endian (`>I`, `>f`, `>f4`).
- [ ] Every section and tensor starts at a 32-byte-aligned file offset (zero-padded).
- [ ] Includes a `--verify` or standalone sanity check confirming magic `"G4LM"`, alignment, and reconstruction error of `Q4_G4` / `Q8_0` blocks.

**Verification:**
- [ ] `.venv/bin/python tools/export.py --model HuggingFaceTB/SmolLM2-135M-Instruct --out build/smollm2-135m.g4lm --seq-len 1024` succeeds and outputs a ~75–95 MB `.g4lm` file.
- [ ] Python verification script confirms header fields and 32-byte alignment of all offsets.

**Dependencies:** Task 1
**Files likely touched:** `tools/export.py`, `docs/arch.md` (document exact `Q8_0` SoA layout), `docs/changes.md`
**Estimated scope:** Medium (3 files)

---

## Task 3: BPE tokenizer packing (`export.py`) and C tokenizer (encode/decode)
**Description:** Define the Big-Endian tokenizer section in `.g4lm` supporting byte-level BPE (SmolLM2 / Qwen2.5 vocab + merge ranks + special tokens), write it in `tools/export.py`, and implement the matching C loader, UTF-8/byte-level BPE encoder, and token decoder in `src/ppc_llm.c`.

**Acceptance criteria:**
- [ ] `tools/export.py` writes the Big-Endian BPE vocabulary and merge table into the 32-byte-aligned tokenizer section.
- [ ] `src/ppc_llm.c` loads the tokenizer from `mmap` using `READ_BE32`/`READ_BEF32` and encodes/decodes prompts accurately.
- [ ] Token IDs produced by C `encode("The capital of France is")` match HuggingFace `AutoTokenizer` output exactly.

**Verification:**
- [ ] Build `make host` with a tokenizer smoke-test flag or test harness and compare encoded token IDs against `.venv/bin/python` `AutoTokenizer` on 3 test strings (ASCII, punctuation, multi-byte UTF-8).

**Dependencies:** Task 2
**Files likely touched:** `tools/export.py`, `src/ppc_llm.c`, `docs/arch.md`, `docs/changes.md`
**Estimated scope:** Medium (4 files)

---

### Checkpoint: Foundation (After Tasks 1–3)
- [ ] `build/smollm2-135m.g4lm` exports cleanly and passes alignment/header checks.
- [ ] C tokenizer matches HuggingFace `AutoTokenizer` on test prompts.
- [ ] `docs/arch.md` and `docs/changes.md` reflect the finalized `.g4lm` binary layout.

---

### Phase 2: Scalar Reference Engine & Host Verification

## Task 4: C engine foundation — `mmap` loader, aligned buffers, and `BACKEND_SCALAR` math kernels
**Description:** Implement the core data structures and `BACKEND_SCALAR` kernels in `src/ppc_llm.c`: Big-Endian readers (`READ_BE32`, `READ_BEF32`), 32-byte-aligned workspace allocation (`posix_memalign(&ptr, 32, size)`), `mmap` weight pointer mapping, `quantize_row_q8_scalar` (computing `x_sum_block`), `matmul_q4_g4_scalar`, `matmul_q8_0_scalar`, `rmsnorm_scalar`, `softmax_scalar`, `rope_scalar` (with precomputed `cos`/`sin` tables), and `silu_mul_scalar`.

**Acceptance criteria:**
- [ ] Compiles cleanly with `clang -O2 -std=c11 -Wall -Wextra -DHOST_LITTLE_ENDIAN` (zero warnings).
- [ ] All runtime buffers are 32-byte aligned via `posix_memalign`.
- [ ] No external dependencies beyond libc and `-lm`.

**Verification:**
- [ ] `make host` succeeds with 0 warnings.

**Dependencies:** Task 3
**Files likely touched:** `src/ppc_llm.c`, `docs/changes.md`
**Estimated scope:** Small (2 files)

---

## Task 5: Kernel unit test suite (`tests/test_kernels.c`)
**Description:** Create `tests/test_kernels.c` to test every math kernel in isolation on synthetic matrices and vectors: `Q4_G4` pack/unpack, `quantize_row_q8` + `x_sum_block` zero-point correction, `matmul_q4_g4` vs float32 reference, `matmul_q8_0`, `rmsnorm`, `softmax`, `RoPE`, and GQA attention head mapping. Structure the test suite so it automatically compares `BACKEND_ALTIVEC` against `BACKEND_SCALAR` (tolerance `<= 1e-3`) when compiled with `__ALTIVEC__`.

**Acceptance criteria:**
- [ ] Tests cover `Q4_G4` matmul, `Q8_0` matmul, `RMSNorm`, `Softmax`, `RoPE`, and GQA indexing.
- [ ] Runs and passes on Apple Silicon host (`BACKEND_SCALAR` vs exact `float32` reference).
- [ ] Ready to compile and run on PowerPC G4 to verify `BACKEND_ALTIVEC` vs `BACKEND_SCALAR` within `1e-3`.

**Verification:**
- [ ] `make test` compiles with 0 warnings and all assertions pass.

**Dependencies:** Task 4
**Files likely touched:** `tests/test_kernels.c`, `src/ppc_llm.c` (expose kernel headers/guard `main` via `#ifndef PPC_LLM_NO_MAIN`), `Makefile`
**Estimated scope:** Medium (3 files)

---

## Task 6: Transformer forward pass, KV cache, sampler, and single-prompt CLI
**Description:** Implement the full autoregressive Transformer forward pass in `src/ppc_llm.c` (embedding lookup from `Q8_0`, GQA multi-head attention with KV cache, fused `wqkv` and `w_gate_up` SwiGLU FFN, tied or untied `wcls` head), greedy + temperature/top-p sampling, and the CLI (`-p <prompt>`, `-n <steps>`, `-t <temp>`, tok/s timing).

**Acceptance criteria:**
- [ ] `./build/ppc_llm_host build/smollm2-135m.g4lm -n 64 -t 0.0 -p "The capital of France is"` runs end-to-end without crashes or memory leaks.
- [ ] Prints generated text incrementally and reports tokens/sec.

**Verification:**
- [ ] Run `./build/ppc_llm_host` on `"The capital of France is"` and `"Explain what a microprocessor is in two sentences."` and verify coherent output.

**Dependencies:** Task 5
**Files likely touched:** `src/ppc_llm.c`, `docs/changes.md`
**Estimated scope:** Small (2 files)

---

## Task 7: PyTorch greedy-decoding parity verification on Apple Silicon
**Description:** Write a small verification script (`tools/verify_parity.py`) that runs `HuggingFaceTB/SmolLM2-135M-Instruct` in PyTorch with greedy decoding (`do_sample=False`) on `"The capital of France is"` and compares the generated token sequence against `./build/ppc_llm_host ... -t 0.0`. Debug any discrepancies (RoPE layout, RMSNorm eps, GQA head grouping, BPE edge cases) until greedy output matches.

**Acceptance criteria:**
- [ ] `tools/verify_parity.py` confirms greedy token output of `ppc_llm_host` matches PyTorch reference on `"The capital of France is"`.
- [ ] `tests/test_kernels.c` continues to pass.

**Verification:**
- [ ] `.venv/bin/python tools/verify_parity.py` exits 0 with matching token sequences.

**Dependencies:** Task 6
**Files likely touched:** `tools/verify_parity.py`, `src/ppc_llm.c` (if fixes needed), `docs/changes.md`
**Estimated scope:** Small (2–3 files)

---

### Checkpoint: Scalar Engine Verified (After Tasks 4–7)
- [ ] `make test` passes all kernel unit tests on Apple Silicon.
- [ ] `ppc_llm_host` matches PyTorch greedy decoding on `SmolLM2-135M-Instruct`.
- [ ] Ready to implement AltiVec kernels and test on iBook G4.

---

### Phase 3: PowerPC G4 AltiVec Backend

## Task 8: AltiVec quantization & matmul kernels (`quantize_row_q8`, `matmul_q4_g4`, `matmul_q8_0`)
**Description:** Implement the `#ifdef __ALTIVEC__` backend in `src/ppc_llm.c` using `__vector` syntax (avoiding `<altivec.h>` keyword conflicts):
- `quantize_row_q8_altivec`: vector abs/max (`vec_abs`, `vec_max`), int8 quantization, and block sum `x_sum_block`.
- `matmul_q4_g4_altivec`: 4-row unrolled inner loop using `vec_ld`, nibble unpack (`vec_and`/`vec_sr`), `vec_msum` (`vmsummbm`), scalar `-8 * x_sum_block` correction, and `vec_dst`/`vec_dss(0)` stream prefetching.
- `matmul_q8_0_altivec`: AltiVec dot product for `Q8_0` tied `wcls` head with `vec_dst`/`vec_dss(0)`.
Document all Big-Endian 128-bit lane layouts in comments per `AGENTS.md`.

**Acceptance criteria:**
- [ ] Uses `__vector` and clean `#ifdef __ALTIVEC__` guards so host `clang` build remains unaffected.
- [ ] Every `vec_dst` has a matching `vec_dss` on all exit paths.
- [ ] All `vec_ld` pointers are provably 16-byte aligned.

**Verification:**
- [ ] `make host` and `make test` still pass on Apple Silicon.
- [ ] Code review against `AGENTS.md` invariants 2, 3, 4.

**Dependencies:** Task 7
**Files likely touched:** `src/ppc_llm.c`, `docs/changes.md`
**Estimated scope:** Small (2 files)

---

## Task 9: AltiVec nonlinearities (`rmsnorm_altivec`, `softmax_altivec`)
**Description:** Implement `rmsnorm_altivec` (`vec_madd` sum of squares + `vec_rsqrte` with 1 Newton-Raphson step) and `softmax_altivec` (`vec_max` + `vec_expte` scaled by $\log_2 e$) inside `#ifdef __ALTIVEC__` in `src/ppc_llm.c`.

**Acceptance criteria:**
- [ ] `rmsnorm_altivec` and `softmax_altivec` match scalar counterparts within `1e-3`.
- [ ] No NaN/Inf issues under `-O3 -mcpu=7450 -mtune=7450 -maltivec -mabi=altivec -fno-math-errno`.

**Verification:**
- [ ] `make host` and `make test` still pass on Apple Silicon.

**Dependencies:** Task 8
**Files likely touched:** `src/ppc_llm.c`, `docs/changes.md`
**Estimated scope:** Small (2 files)

---

## Task 10: Native iBook G4 build, AltiVec verification, and `SmolLM2-135M` benchmark
**Description:** Copy `src/ppc_llm.c`, `tests/test_kernels.c`, `Makefile`, and `build/smollm2-135m.g4lm` to the iBook G4, compile natively with GCC (`-mcpu=7450 -maltivec -mabi=altivec`), run `test_kernels` (verifying `BACKEND_ALTIVEC` vs `BACKEND_SCALAR` diff `<= 1e-3`), verify word-for-word greedy parity with `ppc_llm_host`, and benchmark tokens/sec.

**Acceptance criteria:**
- [ ] `test_kernels` passes on iBook G4 with max error `<= 1e-3` between AltiVec and Scalar.
- [ ] Greedy output (`-t 0.0`) on iBook G4 matches `ppc_llm_host` word-for-word.
- [ ] Throughput on `SmolLM2-135M-Instruct` is measured and logged in `docs/changes.md` (target >= 5 tok/s).

**Verification:**
- [ ] Manual run on iBook G4: `./test_kernels` exits 0; `./ppc_llm_g4 smollm2-135m.g4lm -n 64 -t 0.0 -p "The capital of France is"` matches host output.

**Dependencies:** Task 9
**Files likely touched:** `src/ppc_llm.c` (any G4-specific fixes), `docs/changes.md`, `docs/instructions.md`
**Estimated scope:** Small (2–3 files)

---

### Checkpoint: iBook G4 AltiVec Verified (After Tasks 8–10)
- [ ] `test_kernels` passes on real PowerPC G4 hardware.
- [ ] Greedy decoding matches Apple Silicon host word-for-word.
- [ ] Benchmark recorded.

---

### Phase 4: Polish & Extended Models

## Task 11: Interactive ChatML mode and Qwen2.5 (`arch_type=2`, QKV-bias) support
**Description:** Add interactive multi-turn chat mode (`-m chat`) with ChatML formatting (`<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n`) and stop-token handling, plus full `arch_type=2` (`bqkv` QKV bias) support in both `tools/export.py` and `src/ppc_llm.c` so `Qwen/Qwen2.5-0.5B-Instruct` and `SmolLM2-360M-Instruct` run out of the box.

**Acceptance criteria:**
- [ ] Interactive chat mode works on host and iBook G4 without overflowing `seq_len`.
- [ ] `bqkv` bias is exported when present (`flags & 1`) and applied in `src/ppc_llm.c`.
- [ ] `docs/instructions.md` and `docs/changes.md` document chat mode and Qwen2.5 usage.

**Verification:**
- [ ] Interactive session test on `SmolLM2-135M-Instruct`.
- [ ] Export and greedy smoke test on `Qwen/Qwen2.5-0.5B-Instruct` (or synthetic QKV-bias unit test in `test_kernels.c`).

**Dependencies:** Task 10
**Files likely touched:** `src/ppc_llm.c`, `tools/export.py`, `tests/test_kernels.c`, `docs/instructions.md`, `docs/changes.md`
**Estimated scope:** Medium (5 files)

---

### Checkpoint: Complete
- [ ] All acceptance criteria met on both Apple Silicon host and iBook G4.
- [ ] Documentation (`docs/arch.md`, `docs/instructions.md`, `docs/changes.md`) is up to date.

---

## Risks and Mitigations
| Risk | Impact | Mitigation |
|---|---|---|
| Byte-level BPE mismatch between HuggingFace `tokenizers` and C implementation | High | Verify C `encode()`/`decode()` against `AutoTokenizer` in Task 3 before building the Transformer |
| `<altivec.h>` keyword collisions (`bool`, `vector`, `pixel`) on GCC 10+/12 | Medium | Use `__vector` syntax and include `<altivec.h>` carefully with `#undef bool` if needed |
| `vec_msum` signedness / Big-Endian lane ordering bugs in `matmul_q4_g4_altivec` | High | Document lane `0..15` mapping explicitly and test against `BACKEND_SCALAR` in `tests/test_kernels.c` on G4 |
| `vec_expte` / `vec_rsqrte` precision drift causing greedy token divergence | Medium | Use 1 Newton-Raphson step for `vec_rsqrte`; keep `<= 1e-3` assertion in `test_kernels.c` and verify greedy parity on G4 |
| 133 MHz bus saturation limiting tok/s below 5 tok/s | Medium | Use `Q8_0` for tied embeddings, `Q4_G4` SoA for weights, 4-row unrolling, and `vec_dst` stream prefetching |
