#!/bin/sh
# Native iBook G4 (Mac OS X 10.5 Leopard / PowerPC MPC7447) build, test, parity & benchmark script.
# Usage:
#   sh tools/g4_verify.sh [model_path] [gcc_binary]
# Example:
#   sh tools/g4_verify.sh build/smollm2-135m.g4lm gcc-mp-12

set -eu

MODEL="${1:-build/smollm2-135m.g4lm}"
G4_CC="${2:-gcc-mp-12}"
PROMPT="The capital of France is"
STEPS=64

echo "=== [1/3] Building ppc_llm_g4 and test_kernels_g4 with ${G4_CC} ==="
make G4_CC="${G4_CC}" g4
make G4_CC="${G4_CC}" test_g4

echo ""
echo "=== [2/3] Running greedy parity & benchmark on ${MODEL} ==="
if [ ! -f "${MODEL}" ]; then
    echo "ERROR: Model file not found: ${MODEL}" >&2
    exit 1
fi

TMP_OUT="$(mktemp /tmp/ppc_llm_g4_out.XXXXXX)"
trap 'rm -f "${TMP_OUT}"' EXIT

./build/ppc_llm_g4 "${MODEL}" -n "${STEPS}" -t 0.0 -p "${PROMPT}" | tee "${TMP_OUT}"

echo ""
echo "=== [3/3] Checking greedy output parity against Apple Silicon host reference ==="
EXPECTED="The capital of France is the City of Light, a place of great beauty and grandeur. It is the heart of the city, and its people are the most refined and cultured in the land.

The city is divided into several neighborhoods, each with its unique charm and attractions. The Place des Vallés, the Place des Vall"

ACTUAL="$(sed '/^\[generated /d' "${TMP_OUT}")"

if [ "${ACTUAL}" = "${EXPECTED}" ]; then
    echo "PASS: iBook G4 greedy output matches Apple Silicon host word-for-word!"
else
    echo "FAIL: Greedy output mismatch!" >&2
    echo "--- Expected ---" >&2
    printf '%s\n' "${EXPECTED}" >&2
    echo "--- Actual ---" >&2
    printf '%s\n' "${ACTUAL}" >&2
    exit 1
fi
