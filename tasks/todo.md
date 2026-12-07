# Todo List: `ppc-g4-llm`

## Phase 1: Foundation & Binary Format
- [x] **Task 1:** Project scaffold, `Makefile`, `.gitignore`, and Python `.venv`
- [x] **Task 2:** `tools/export.py` — Big-Endian `G4LMHeader`, 32-byte alignment, `Q4_G4` & `Q8_0` SoA quantization
- [x] **Task 3:** BPE tokenizer packing in `tools/export.py` and C encode/decode in `src/ppc_llm.c`

### Checkpoint: Foundation
- [x] `build/smollm2-135m.g4lm` exports cleanly with verified header & 32-byte alignment
- [x] C tokenizer matches HuggingFace `AutoTokenizer` on test prompts
- [x] `docs/arch.md` and `docs/changes.md` updated

## Phase 2: Scalar Reference Engine & Host Verification
- [x] **Task 4:** C engine foundation — BE macros, `mmap` loader, 32-byte aligned buffers, `BACKEND_SCALAR` kernels
- [x] **Task 5:** Kernel unit test suite (`tests/test_kernels.c`)
- [x] **Task 6:** Transformer forward pass, KV cache, sampler, and single-prompt CLI
- [x] **Task 7:** PyTorch greedy-decoding parity verification (`tools/verify_parity.py`) on Apple Silicon

### Checkpoint: Scalar Engine Verified
- [x] `make test` passes all kernel unit tests on Apple Silicon
- [x] `ppc_llm_host` matches PyTorch greedy decoding on `SmolLM2-135M-Instruct`

## Phase 3: PowerPC G4 AltiVec Backend
- [x] **Task 8:** AltiVec quantization & matmul kernels (`quantize_row_q8`, `matmul_q4_g4`, `matmul_q8_0`, `vec_dst`/`vec_dss`)
- [x] **Task 9:** AltiVec nonlinearities (`rmsnorm_altivec`, `softmax_altivec`)
- [ ] **Task 10:** Native iBook G4 build, `test_kernels` AltiVec vs Scalar check (`<= 1e-3`), and `SmolLM2-135M` parity/benchmark

### Checkpoint: iBook G4 AltiVec Verified
- [ ] `test_kernels` passes on real PowerPC G4 hardware
- [ ] Greedy output matches Apple Silicon host word-for-word
- [ ] Throughput benchmark recorded in `docs/changes.md`

## Phase 4: Polish & Extended Models
- [x] **Task 11:** Interactive ChatML CLI (`-m chat`) and Qwen2.5 (`arch_type=2`, `bqkv` bias) support

### Checkpoint: Complete
- [ ] All acceptance criteria met on host and iBook G4
- [x] `docs/arch.md`, `docs/instructions.md`, and `docs/changes.md` up to date
