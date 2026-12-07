#!/usr/bin/env python3
"""Verify greedy-decoding parity between ppc_llm_host and PyTorch reference."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import subprocess
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BLOCK_SIZE = 32


@dataclass(frozen=True)
class ParityResult:
    matched: bool
    ppc_text: str
    pytorch_text: str
    ppc_tokens: list[int]
    pytorch_tokens: list[int]
    first_mismatch_idx: int | None


def _dequantize_blocks(
    weight: torch.Tensor, max_q: float, zero_point: float, q_min: float, q_max: float
) -> torch.Tensor:
    arr = weight.detach().cpu().numpy().astype(np.float32)
    rows, cols = arr.shape
    blocks = arr.reshape(rows, cols // BLOCK_SIZE, BLOCK_SIZE)
    amax = np.max(np.abs(blocks), axis=2, keepdims=True)
    scale = amax / max_q
    inv_scale = np.divide(1.0, scale, out=np.zeros_like(scale), where=scale > 0.0)
    q = np.clip(np.round(blocks * inv_scale) + zero_point, q_min, q_max)
    dequant = ((q - zero_point) * scale).reshape(rows, cols).astype(np.float32)
    return torch.from_numpy(dequant)


def dequantize_q4_g4_tensor(weight: torch.Tensor) -> torch.Tensor:
    return _dequantize_blocks(weight, max_q=7.0, zero_point=8.0, q_min=0.0, q_max=15.0)


def dequantize_q8_0_tensor(weight: torch.Tensor) -> torch.Tensor:
    return _dequantize_blocks(
        weight, max_q=127.0, zero_point=0.0, q_min=-127.0, q_max=127.0
    )


def quantize_model_in_place(model: AutoModelForCausalLM) -> None:
    with torch.no_grad():
        embed = model.model.embed_tokens.weight
        embed.copy_(dequantize_q8_0_tensor(embed))
        for layer in model.model.layers:
            projs = (
                layer.self_attn.q_proj,
                layer.self_attn.k_proj,
                layer.self_attn.v_proj,
                layer.self_attn.o_proj,
                layer.mlp.gate_proj,
                layer.mlp.up_proj,
                layer.mlp.down_proj,
            )
            for proj in projs:
                proj.weight.copy_(dequantize_q4_g4_tensor(proj.weight))
        if model.lm_head.weight.data_ptr() != embed.data_ptr():
            model.lm_head.weight.copy_(dequantize_q4_g4_tensor(model.lm_head.weight))


def run_ppc_llm(binary_path: str, g4lm_path: str, prompt: str, steps: int) -> str:
    cmd = [binary_path, g4lm_path, "-p", prompt, "-n", str(steps), "-t", "0.0"]
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return proc.stdout.rstrip("\n")


def run_pytorch_greedy(
    model_id: str, prompt: str, steps: int, quantize: bool = True
) -> tuple[str, list[int], AutoTokenizer]:
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32)
    model.eval()
    if quantize:
        quantize_model_in_place(model)
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=steps, do_sample=False)
    tokens = out[0].tolist()
    return tokenizer.decode(tokens), tokens, tokenizer


def compare_outputs(
    ppc_text: str,
    pytorch_text: str,
    ppc_tokens: list[int],
    pytorch_tokens: list[int],
) -> ParityResult:
    if ppc_text == pytorch_text and ppc_tokens == pytorch_tokens:
        return ParityResult(True, ppc_text, pytorch_text, ppc_tokens, pytorch_tokens, None)
    mismatch = min(len(ppc_tokens), len(pytorch_tokens))
    for i, (a, b) in enumerate(zip(ppc_tokens, pytorch_tokens)):
        if a != b:
            mismatch = i
            break
    return ParityResult(False, ppc_text, pytorch_text, ppc_tokens, pytorch_tokens, mismatch)


def verify_parity(
    binary_path: str,
    g4lm_path: str,
    model_id: str,
    prompt: str,
    steps: int,
    quantize: bool = True,
) -> ParityResult:
    ppc_text = run_ppc_llm(binary_path, g4lm_path, prompt, steps)
    pytorch_text, pytorch_tokens, tokenizer = run_pytorch_greedy(
        model_id, prompt, steps, quantize=quantize
    )
    ppc_tokens = tokenizer.encode(ppc_text, add_special_tokens=False)
    return compare_outputs(ppc_text, pytorch_text, ppc_tokens, pytorch_tokens)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify greedy-decoding parity between ppc_llm_host and PyTorch."
    )
    parser.add_argument("--binary", default="build/ppc_llm_host")
    parser.add_argument("--g4lm", default="build/smollm2-135m.g4lm")
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument(
        "--fp32",
        action="store_true",
        help="Compare against unquantized float32 PyTorch instead of Q4_G4/Q8_0 simulated weights.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    result = verify_parity(
        binary_path=args.binary,
        g4lm_path=args.g4lm,
        model_id=args.model,
        prompt=args.prompt,
        steps=args.steps,
        quantize=not args.fp32,
    )
    mode = "fp32" if args.fp32 else "Q4_G4+Q8_0"
    print(f"Mode:    PyTorch ({mode}) vs {args.binary}")
    print(f"Prompt:  {args.prompt!r} (steps={args.steps})")
    print(f"ppc_llm: {result.ppc_text!r}")
    print(f"PyTorch: {result.pytorch_text!r}")
    if result.matched:
        print(f"PASS: exact greedy parity ({len(result.ppc_tokens)} tokens)")
        return 0
    print(f"FAIL: first mismatch at token index {result.first_mismatch_idx}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
