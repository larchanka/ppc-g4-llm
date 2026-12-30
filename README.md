# `ppc-g4-llm`

A pure C11 LLM inference engine with **AltiVec** vector acceleration targeting **PowerPC G4** (iBook G4 2004, MPC7447/7447A, Mac OS X 10.5 Leopard, Big-Endian), with a portable scalar backend for development and verification on Apple Silicon / x86.

## Features

- **Zero external C dependencies** — pure C11 (`src/ppc_llm.c`, `src/g4lm_kernels.h`, `src/g4lm_tokenizer.h`, `src/g4lm_chat.h`) using only standard C/POSIX headers and `<altivec.h>` under `#ifdef __ALTIVEC__`.
- **Big-Endian `.g4lm` binary format** — 64-byte header, 32-byte aligned tensors (MPC7447 cache line), and `Q4_G4` / `Q8_0` Structure-of-Arrays (SoA) quantization for 16-byte aligned `vec_ld` loads.
- **AltiVec backend (`BACKEND_ALTIVEC`)** — 4-row unrolled `matmul_q4_g4` using `vec_msum` (`vmsummbm`) with `-8 * x_sum_block` zero-point correction, `vec_dst`/`vec_dss` stream prefetching, and vectorized `rmsnorm` (`vec_rsqrte` + Newton-Raphson) and `softmax` (`vec_expte`).
- **Built-in Byte-Level BPE tokenizer** — supports SmolLM2 (`arch_type=1`) and Qwen2.5 (`arch_type=2`, with `bqkv` bias), with both single-prompt generation and interactive multi-turn ChatML mode (`-m chat`).

## Quick Start (Host — Apple Silicon / x86)

1. **Set up Python environment & export a model:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install torch safetensors transformers numpy

   python3 tools/export.py \
     --model HuggingFaceTB/SmolLM2-135M-Instruct \
     --out build/smollm2-135m.g4lm \
     --seq-len 1024 --verify
   ```

2. **Build and run tests:**
   ```bash
   make host
   make test
   make check_altivec
   .venv/bin/python -m unittest discover -s tests
   ```

3. **Run inference:**
   ```bash
   # Single-prompt generation (greedy)
   ./build/ppc_llm_host build/smollm2-135m.g4lm -n 64 -t 0.0 -p "The capital of France is"

   # Interactive ChatML mode
   ./build/ppc_llm_host build/smollm2-135m.g4lm -m chat -n 128 -t 0.7
   ```

4. **Verify greedy parity against PyTorch:**
   ```bash
   .venv/bin/python tools/verify_parity.py
   ```

## Building on iBook G4 (Mac OS X 10.5 Leopard)

Copy the repository and `build/smollm2-135m.g4lm` to the iBook G4 and run:

```sh
sh tools/g4_verify.sh
```

Or build manually with MacPorts / Tigerbrew GCC:

```sh
make g4
make test_g4
./build/ppc_llm_g4 build/smollm2-135m.g4lm -n 64 -t 0.0 -p "The capital of France is"
```

### Interleaved weights (`--interleave`)

Add `--interleave` to repack the Q4 tensors in RAM at startup, in groups of 4 rows, so that the matmul reads memory sequentially. The `.g4lm` file is not modified. Use it with models exported with `--embed-q4`, otherwise the Q8_0 output layer keeps the original layout.

### Mac OS X 10.4 Tiger (Xcode 2.5, GCC 4.0.1)

```sh
make g4 G4_CC=gcc G4_CFLAGS="-O3 -std=gnu99 -mcpu=7450 -mtune=7450 -maltivec -mabi=altivec -fno-math-errno"
```

## Documentation

- [docs/arch.md](docs/arch.md) — `.g4lm` binary format, `Q4_G4` quantization, and AltiVec pipeline architecture
- [docs/instructions.md](docs/instructions.md) — build, export, and verification instructions
- [docs/changes.md](docs/changes.md) — changelog and architectural decisions
