#!/usr/bin/env python3
"""Export HuggingFace Llama/SmolLM2/Qwen2.5 models to Big-Endian .g4lm format."""

import argparse
import json
import os
import struct
import numpy as np

G4LM_MAGIC = b"G4LM"
G4LM_VERSION = 1
HEADER_FMT = ">4s9I2f2I8x"
HEADER_SIZE = struct.calcsize(HEADER_FMT)

FLAG_HAS_QKV_BIAS = 1 << 0
FLAG_TIED_EMBEDDINGS = 1 << 1
FLAG_HAS_QK_NORM = 1 << 2
FLAG_EMBED_Q4 = 1 << 3

BLOCK_SIZE = 32
ROW_ALIGN = 16
TENSOR_ALIGN = 32


def pack_header(cfg: dict) -> bytes:
    """Pack a 64-byte Big-Endian G4LMHeader."""
    return struct.pack(
        HEADER_FMT,
        G4LM_MAGIC,
        G4LM_VERSION,
        int(cfg["arch_type"]),
        int(cfg["dim"]),
        int(cfg["hidden_dim"]),
        int(cfg["n_layers"]),
        int(cfg["n_heads"]),
        int(cfg["n_kv_heads"]),
        int(cfg["vocab_size"]),
        int(cfg["seq_len"]),
        float(cfg["rope_theta"]),
        float(cfg["rms_norm_eps"]),
        int(cfg["flags"]),
        int(cfg.get("head_dim", 0)),
    )


def unpack_header(data: bytes) -> dict:
    """Unpack a 64-byte Big-Endian G4LMHeader."""
    if len(data) < HEADER_SIZE:
        raise ValueError(f"Header too short: {len(data)} < {HEADER_SIZE}")
    fields = struct.unpack(HEADER_FMT, data[:HEADER_SIZE])
    if fields[0] != G4LM_MAGIC:
        raise ValueError(f"Invalid magic: {fields[0]!r}")
    return {
        "magic": fields[0],
        "version": fields[1],
        "arch_type": fields[2],
        "dim": fields[3],
        "hidden_dim": fields[4],
        "n_layers": fields[5],
        "n_heads": fields[6],
        "n_kv_heads": fields[7],
        "vocab_size": fields[8],
        "seq_len": fields[9],
        "rope_theta": fields[10],
        "rms_norm_eps": fields[11],
        "flags": fields[12],
        "head_dim": fields[13],
    }


def align_up(value: int, alignment: int) -> int:
    """Round value up to the nearest multiple of alignment."""
    rem = value % alignment
    return value if rem == 0 else value + (alignment - rem)


def pad_to_multiple(arr: np.ndarray, axis: int, multiple: int = BLOCK_SIZE) -> np.ndarray:
    """Zero-pad arr along axis so its length is a multiple of multiple."""
    size = arr.shape[axis]
    target = align_up(size, multiple)
    if target == size:
        return arr
    pad_width = [(0, 0)] * arr.ndim
    pad_width[axis] = (0, target - size)
    return np.pad(arr, pad_width, mode="constant", constant_values=0)


def _pack_soa_rows(scales: np.ndarray, qs_bytes: np.ndarray) -> bytes:
    """Pack per-row Big-Endian scales (padded to 16B) followed by qs bytes."""
    rows, n_blocks = scales.shape
    scales_be = scales.astype(">f4").view(np.uint8).reshape(rows, n_blocks * 4)
    scales_padded_len = align_up(n_blocks * 4, ROW_ALIGN)
    pad_len = scales_padded_len - n_blocks * 4
    if pad_len > 0:
        pad = np.zeros((rows, pad_len), dtype=np.uint8)
        row_buf = np.concatenate([scales_be, pad, qs_bytes], axis=1)
    else:
        row_buf = np.concatenate([scales_be, qs_bytes], axis=1)
    return row_buf.tobytes()


def quantize_q4_g4(matrix: np.ndarray) -> bytes:
    """Quantize 2D float32 matrix [rows, cols] to Q4_G4 SoA (block=32, zp=8)."""
    w = np.ascontiguousarray(matrix, dtype=np.float32)
    rows, cols = w.shape
    if cols % BLOCK_SIZE != 0:
        raise ValueError(f"Q4_G4 cols ({cols}) must be a multiple of {BLOCK_SIZE}")
    n_blocks = cols // BLOCK_SIZE
    blocks = w.reshape(rows, n_blocks, BLOCK_SIZE)

    amax = np.max(np.abs(blocks), axis=2)
    scales = (amax / 7.0).astype(np.float32)
    inv_scales = np.divide(1.0, scales, out=np.zeros_like(scales), where=scales > 0.0)[..., np.newaxis]

    q = np.clip(np.rint(blocks * inv_scales) + 8.0, 0.0, 15.0).astype(np.uint8)
    # Low nibble: elements 0..15, high nibble: elements 16..31
    packed = (q[:, :, :16] & 0x0F) | ((q[:, :, 16:] & 0x0F) << 4)
    qs_bytes = packed.reshape(rows, n_blocks * 16)
    return _pack_soa_rows(scales, qs_bytes)


def dequantize_q4_g4(raw: bytes, rows: int, cols: int) -> np.ndarray:
    """Dequantize Q4_G4 SoA bytes back to float32 [rows, cols]."""
    n_blocks = cols // BLOCK_SIZE
    scales_padded = align_up(n_blocks * 4, ROW_ALIGN)
    qs_len = n_blocks * 16
    row_bytes = scales_padded + qs_len

    buf = np.frombuffer(raw, dtype=np.uint8).reshape(rows, row_bytes)
    scales = buf[:, : n_blocks * 4].copy().view(">f4").astype(np.float32)
    qs = buf[:, scales_padded : scales_padded + qs_len].reshape(rows, n_blocks, 16)

    q_lo = (qs & 0x0F).astype(np.float32) - 8.0
    q_hi = (qs >> 4).astype(np.float32) - 8.0
    q = np.concatenate([q_lo, q_hi], axis=2)
    return (q * scales[:, :, np.newaxis]).reshape(rows, cols)


def quantize_q8_0(matrix: np.ndarray) -> bytes:
    """Quantize 2D float32 matrix [rows, cols] to Q8_0 SoA (block=32)."""
    w = np.ascontiguousarray(matrix, dtype=np.float32)
    rows, cols = w.shape
    if cols % BLOCK_SIZE != 0:
        raise ValueError(f"Q8_0 cols ({cols}) must be a multiple of {BLOCK_SIZE}")
    n_blocks = cols // BLOCK_SIZE
    blocks = w.reshape(rows, n_blocks, BLOCK_SIZE)

    amax = np.max(np.abs(blocks), axis=2)
    scales = (amax / 127.0).astype(np.float32)
    inv_scales = np.divide(1.0, scales, out=np.zeros_like(scales), where=scales > 0.0)[..., np.newaxis]

    q = np.clip(np.rint(blocks * inv_scales), -127.0, 127.0).astype(np.int8)
    qs_bytes = q.view(np.uint8).reshape(rows, cols)
    return _pack_soa_rows(scales, qs_bytes)


def dequantize_q8_0(raw: bytes, rows: int, cols: int) -> np.ndarray:
    """Dequantize Q8_0 SoA bytes back to float32 [rows, cols]."""
    n_blocks = cols // BLOCK_SIZE
    scales_padded = align_up(n_blocks * 4, ROW_ALIGN)
    row_bytes = scales_padded + cols

    buf = np.frombuffer(raw, dtype=np.uint8).reshape(rows, row_bytes)
    scales = buf[:, : n_blocks * 4].copy().view(">f4").astype(np.float32)
    qs = buf[:, scales_padded : scales_padded + cols].view(np.int8).reshape(rows, n_blocks, BLOCK_SIZE)
    return (qs.astype(np.float32) * scales[:, :, np.newaxis]).reshape(rows, cols)


def q4_g4_tensor_bytes(rows: int, cols: int) -> int:
    n_blocks = cols // BLOCK_SIZE
    return rows * (align_up(n_blocks * 4, ROW_ALIGN) + n_blocks * 16)


def q8_0_tensor_bytes(rows: int, cols: int) -> int:
    n_blocks = cols // BLOCK_SIZE
    return rows * (align_up(n_blocks * 4, ROW_ALIGN) + cols)


def _gpt2_unicode_to_byte() -> dict[str, int]:
    """Return inverse of HuggingFace/GPT-2 ByteLevel bytes_to_unicode table."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def pack_tokenizer(
    vocab: list[bytes],
    merges: list[tuple[int, int, int]],
    bos_id: int,
    eos_id: int,
    special_ids: list[int],
) -> bytes:
    """Pack BPE tokenizer (raw-byte vocab, merge triples, special IDs) in Big-Endian."""
    parts = [struct.pack(">5I", len(vocab), len(merges), bos_id, eos_id, len(special_ids))]
    for tok_bytes in vocab:
        parts.append(struct.pack(">H", len(tok_bytes)))
        parts.append(tok_bytes)
    for left_id, right_id, merged_id in merges:
        parts.append(struct.pack(">3I", left_id, right_id, merged_id))
    for sid in special_ids:
        parts.append(struct.pack(">I", sid))
    return b"".join(parts)


def unpack_tokenizer(data: bytes) -> dict:
    """Unpack Big-Endian BPE tokenizer section."""
    vocab_size, n_merges, bos_id, eos_id, n_special = struct.unpack_from(">5I", data, 0)
    pos = 20
    vocab = []
    for _ in range(vocab_size):
        (blen,) = struct.unpack_from(">H", data, pos)
        pos += 2
        vocab.append(data[pos : pos + blen])
        pos += blen
    merges = []
    for _ in range(n_merges):
        merges.append(struct.unpack_from(">3I", data, pos))
        pos += 12
    special_ids = list(struct.unpack_from(f">{n_special}I", data, pos))
    return {
        "vocab": vocab,
        "merges": merges,
        "bos_id": bos_id,
        "eos_id": eos_id,
        "special_ids": special_ids,
    }


def extract_hf_tokenizer(model_id: str, vocab_size: int) -> bytes:
    """Extract ByteLevel BPE vocab, merges, and special tokens from a HuggingFace tokenizer."""
    from transformers import AutoTokenizer

    hf_tok = AutoTokenizer.from_pretrained(model_id)
    tok_json = json.loads(hf_tok.backend_tokenizer.to_str())
    model_vocab: dict[str, int] = tok_json["model"]["vocab"]
    u2b = _gpt2_unicode_to_byte()

    added_by_id = {tok_id: tok_str for tok_str, tok_id in hf_tok.added_tokens_encoder.items()}
    vocab: list[bytes] = [b""] * vocab_size
    for tok_str, tok_id in model_vocab.items():
        if tok_id < vocab_size:
            if tok_id in added_by_id:
                vocab[tok_id] = added_by_id[tok_id].encode("utf-8")
            else:
                vocab[tok_id] = bytes(u2b[ch] for ch in tok_str)
    for tok_id, tok_str in added_by_id.items():
        if tok_id < vocab_size:
            vocab[tok_id] = tok_str.encode("utf-8")

    merges: list[tuple[int, int, int]] = []
    for pair in tok_json["model"].get("merges", []):
        left_str, right_str = pair.split(" ", 1) if isinstance(pair, str) else (pair[0], pair[1])
        merged_str = left_str + right_str
        if left_str in model_vocab and right_str in model_vocab and merged_str in model_vocab:
            merges.append((model_vocab[left_str], model_vocab[right_str], model_vocab[merged_str]))

    bos_id = hf_tok.bos_token_id if hf_tok.bos_token_id is not None else 0
    eos_id = hf_tok.eos_token_id if hf_tok.eos_token_id is not None else 0
    special_ids = sorted(tid for tid in added_by_id if tid < vocab_size)
    return pack_tokenizer(vocab, merges, bos_id, eos_id, special_ids)


def _write_aligned(fp, data: bytes, alignment: int = TENSOR_ALIGN) -> int:
    """Write data at current offset and zero-pad to next alignment boundary."""
    pos = fp.tell()
    if pos % alignment != 0:
        fp.write(b"\x00" * (alignment - (pos % alignment)))
        pos = fp.tell()
    fp.write(data)
    rem = fp.tell() % alignment
    if rem != 0:
        fp.write(b"\x00" * (alignment - rem))
    return pos


def _to_f32_np(tensor) -> np.ndarray:
    """Convert a numpy array or torch.Tensor to contiguous float32 numpy array."""
    if hasattr(tensor, "detach"):
        return tensor.detach().to(dtype=__import__("torch").float32).cpu().numpy()
    return np.asarray(tensor, dtype=np.float32)


def _write_f32_be(fp, arr: np.ndarray) -> int:
    return _write_aligned(fp, np.ascontiguousarray(arr, dtype=">f4").tobytes())


def _export_layer(fp, sd: dict, layer_idx: int, has_qkv_bias: bool, has_qk_norm: bool) -> None:
    p = f"model.layers.{layer_idx}"
    rms_att = pad_to_multiple(_to_f32_np(sd[f"{p}.input_layernorm.weight"]), axis=0)
    _write_f32_be(fp, rms_att)

    wq = pad_to_multiple(_to_f32_np(sd[f"{p}.self_attn.q_proj.weight"]), axis=1)
    wk = pad_to_multiple(_to_f32_np(sd[f"{p}.self_attn.k_proj.weight"]), axis=1)
    wv = pad_to_multiple(_to_f32_np(sd[f"{p}.self_attn.v_proj.weight"]), axis=1)
    wqkv = np.concatenate([wq, wk, wv], axis=0)
    _write_aligned(fp, quantize_q4_g4(wqkv))

    if has_qkv_bias:
        bq = _to_f32_np(sd[f"{p}.self_attn.q_proj.bias"])
        bk = _to_f32_np(sd[f"{p}.self_attn.k_proj.bias"])
        bv = _to_f32_np(sd[f"{p}.self_attn.v_proj.bias"])
        _write_f32_be(fp, np.concatenate([bq, bk, bv], axis=0))

    if has_qk_norm:
        _write_f32_be(fp, _to_f32_np(sd[f"{p}.self_attn.q_norm.weight"]))
        _write_f32_be(fp, _to_f32_np(sd[f"{p}.self_attn.k_norm.weight"]))

    wo = pad_to_multiple(_to_f32_np(sd[f"{p}.self_attn.o_proj.weight"]), axis=1)
    _write_aligned(fp, quantize_q4_g4(wo))

    rms_ffn = pad_to_multiple(_to_f32_np(sd[f"{p}.post_attention_layernorm.weight"]), axis=0)
    _write_f32_be(fp, rms_ffn)

    w_gate = pad_to_multiple(pad_to_multiple(_to_f32_np(sd[f"{p}.mlp.gate_proj.weight"]), axis=0), axis=1)
    w_up = pad_to_multiple(pad_to_multiple(_to_f32_np(sd[f"{p}.mlp.up_proj.weight"]), axis=0), axis=1)
    _write_aligned(fp, quantize_q4_g4(np.concatenate([w_gate, w_up], axis=0)))

    w_down = pad_to_multiple(_to_f32_np(sd[f"{p}.mlp.down_proj.weight"]), axis=1)
    _write_aligned(fp, quantize_q4_g4(w_down))


def export_state_dict(cfg: dict, state_dict: dict, out_path: str, tokenizer_bytes: bytes = b"") -> dict:
    """Export a model config + state_dict to a 32-byte-aligned Big-Endian .g4lm file."""
    dim = int(cfg["dim"])
    if dim % BLOCK_SIZE != 0:
        raise ValueError(f"Model dim ({dim}) must be a multiple of {BLOCK_SIZE}")
    has_qkv_bias = "model.layers.0.self_attn.q_proj.bias" in state_dict
    has_qk_norm = "model.layers.0.self_attn.q_norm.weight" in state_dict
    tied = bool(cfg.get("tie_word_embeddings", True)) or ("lm_head.weight" not in state_dict)
    embed_q4 = bool(cfg.get("embed_q4", False))
    flags = (
        (FLAG_HAS_QKV_BIAS if has_qkv_bias else 0)
        | (FLAG_TIED_EMBEDDINGS if tied else 0)
        | (FLAG_HAS_QK_NORM if has_qk_norm else 0)
        | (FLAG_EMBED_Q4 if embed_q4 else 0)
    )
    head_dim = int(cfg.get("head_dim") or (dim // int(cfg["n_heads"])))

    header_cfg = {
        "arch_type": cfg.get("arch_type", 3 if has_qk_norm else (2 if has_qkv_bias else 1)),
        "dim": dim,
        "hidden_dim": align_up(int(cfg["hidden_dim"]), BLOCK_SIZE),
        "n_layers": int(cfg["n_layers"]),
        "n_heads": int(cfg["n_heads"]),
        "n_kv_heads": int(cfg["n_kv_heads"]),
        "vocab_size": int(cfg["vocab_size"]),
        "seq_len": int(cfg["seq_len"]),
        "rope_theta": float(cfg["rope_theta"]),
        "rms_norm_eps": float(cfg["rms_norm_eps"]),
        "flags": flags,
        "head_dim": head_dim,
    }

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as fp:
        fp.write(pack_header(header_cfg))
        tok_payload = struct.pack(">I", len(tokenizer_bytes)) + tokenizer_bytes
        _write_aligned(fp, tok_payload)

        embed = pad_to_multiple(_to_f32_np(state_dict["model.embed_tokens.weight"]), axis=1)
        _write_aligned(fp, quantize_q4_g4(embed) if embed_q4 else quantize_q8_0(embed))

        for layer_idx in range(header_cfg["n_layers"]):
            _export_layer(fp, state_dict, layer_idx, has_qkv_bias, has_qk_norm)

        rms_final = pad_to_multiple(_to_f32_np(state_dict["model.norm.weight"]), axis=0)
        _write_f32_be(fp, rms_final)

        if not tied:
            wcls = pad_to_multiple(_to_f32_np(state_dict["lm_head.weight"]), axis=1)
            _write_aligned(fp, quantize_q4_g4(wcls))

    return header_cfg


def _expected_tensor_layout(header: dict, tok_section_bytes: int) -> tuple[list, int]:
    """Compute expected (name, offset, size) entries for every section/tensor."""
    dim = header["dim"]
    hidden_dim = header["hidden_dim"]
    head_dim = header.get("head_dim") or (dim // header["n_heads"])
    q_dim = head_dim * header["n_heads"]
    kv_dim = head_dim * header["n_kv_heads"]
    qkv_dim = q_dim + 2 * kv_dim
    has_bias = bool(header["flags"] & FLAG_HAS_QKV_BIAS)
    has_qk_norm = bool(header["flags"] & FLAG_HAS_QK_NORM)
    embed_q4 = bool(header["flags"] & FLAG_EMBED_Q4)
    tied = bool(header["flags"] & FLAG_TIED_EMBEDDINGS)

    entries = []
    offset = HEADER_SIZE

    def add(name: str, nbytes: int):
        nonlocal offset
        offset = align_up(offset, TENSOR_ALIGN)
        entries.append((name, offset, nbytes))
        offset = align_up(offset + nbytes, TENSOR_ALIGN)

    add("tokenizer", tok_section_bytes)
    embed_bytes = (
        q4_g4_tensor_bytes(header["vocab_size"], dim)
        if embed_q4
        else q8_0_tensor_bytes(header["vocab_size"], dim)
    )
    add("token_embedding_table", embed_bytes)
    for i in range(header["n_layers"]):
        add(f"layer{i}.rms_att_weight", dim * 4)
        add(f"layer{i}.wqkv", q4_g4_tensor_bytes(qkv_dim, dim))
        if has_bias:
            add(f"layer{i}.bqkv", qkv_dim * 4)
        if has_qk_norm:
            add(f"layer{i}.q_norm", head_dim * 4)
            add(f"layer{i}.k_norm", head_dim * 4)
        add(f"layer{i}.wo", q4_g4_tensor_bytes(dim, q_dim))
        add(f"layer{i}.rms_ffn_weight", dim * 4)
        add(f"layer{i}.w_gate_up", q4_g4_tensor_bytes(2 * hidden_dim, dim))
        add(f"layer{i}.w_down", q4_g4_tensor_bytes(dim, hidden_dim))
    add("rms_final_weight", dim * 4)
    if not tied:
        add("wcls", q4_g4_tensor_bytes(header["vocab_size"], dim))
    return entries, offset


def verify_g4lm(path: str) -> dict:
    """Verify .g4lm header, 32-byte alignment of all offsets, and total file size."""
    file_size = os.path.getsize(path)
    with open(path, "rb") as fp:
        header = unpack_header(fp.read(HEADER_SIZE))
        tok_len = struct.unpack(">I", fp.read(4))[0]

    entries, expected_size = _expected_tensor_layout(header, 4 + tok_len)
    offsets = [(name, off) for name, off, _ in entries]
    all_aligned = all(off % TENSOR_ALIGN == 0 for _, off in offsets)
    ok = (
        header["magic"] == G4LM_MAGIC
        and header["version"] == G4LM_VERSION
        and all_aligned
        and file_size == expected_size
    )
    return {
        "ok": ok,
        "header": header,
        "offsets": offsets,
        "file_size": file_size,
        "expected_size": expected_size,
    }


def export_hf_model(model_id: str, out_path: str, seq_len: int = 1024, embed_q4: bool = False) -> dict:
    """Download/load a HuggingFace causal LM and export it to .g4lm."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    hf_cfg = AutoConfig.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32)
    sd = model.state_dict()

    rope_theta = getattr(hf_cfg, "rope_theta", None)
    if rope_theta is None and hasattr(hf_cfg, "rope_parameters") and isinstance(hf_cfg.rope_parameters, dict):
        rope_theta = hf_cfg.rope_parameters.get("rope_theta", 10000.0)
    if rope_theta is None:
        rope_theta = 10000.0

    model_type = getattr(hf_cfg, "model_type", "")
    arch_type = 3 if model_type == "qwen3" else (2 if model_type == "qwen2" else 1)
    cfg = {
        "arch_type": arch_type,
        "dim": hf_cfg.hidden_size,
        "hidden_dim": hf_cfg.intermediate_size,
        "n_layers": hf_cfg.num_hidden_layers,
        "n_heads": hf_cfg.num_attention_heads,
        "n_kv_heads": getattr(hf_cfg, "num_key_value_heads", hf_cfg.num_attention_heads),
        "head_dim": getattr(hf_cfg, "head_dim", hf_cfg.hidden_size // hf_cfg.num_attention_heads),
        "vocab_size": hf_cfg.vocab_size,
        "seq_len": min(seq_len, getattr(hf_cfg, "max_position_embeddings", seq_len)),
        "rope_theta": float(rope_theta),
        "rms_norm_eps": float(getattr(hf_cfg, "rms_norm_eps", 1e-5)),
        "tie_word_embeddings": bool(getattr(hf_cfg, "tie_word_embeddings", True)),
        "embed_q4": embed_q4,
    }
    tok_bytes = extract_hf_tokenizer(model_id, hf_cfg.vocab_size)
    return export_state_dict(cfg, sd, out_path, tokenizer_bytes=tok_bytes)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export HuggingFace LLM to Big-Endian .g4lm")
    parser.add_argument("--model", help="HuggingFace model ID or local path")
    parser.add_argument("--out", help="Output .g4lm file path")
    parser.add_argument("--seq-len", type=int, default=1024, help="Max sequence length")
    parser.add_argument("--embed-q4", action="store_true", help="Quantize token embeddings to Q4_G4 (smaller RAM & faster tied lm_head)")
    parser.add_argument("--verify", action="store_true", help="Verify output .g4lm file")
    args = parser.parse_args()

    if args.model:
        if not args.out:
            parser.error("--out is required when --model is specified")
        header = export_hf_model(args.model, args.out, seq_len=args.seq_len, embed_q4=args.embed_q4)
        size_mb = os.path.getsize(args.out) / (1024 * 1024)
        print(f"Exported {args.model} -> {args.out} ({size_mb:.2f} MB)")
        print(f"Header: dim={header['dim']} hidden_dim={header['hidden_dim']} layers={header['n_layers']} flags={header['flags']}")

    if args.verify:
        if not args.out:
            parser.error("--out is required with --verify")
        report = verify_g4lm(args.out)
        if not report["ok"]:
            raise SystemExit(f"Verification FAILED: {report}")
        print(f"Verified {args.out}: OK ({len(report['offsets'])} aligned sections/tensors, {report['file_size']} bytes)")


if __name__ == "__main__":
    main()
