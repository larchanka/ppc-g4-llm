import os
import struct
import tempfile
import unittest
import numpy as np

from tools.export import (
    FLAG_HAS_QKV_BIAS,
    FLAG_TIED_EMBEDDINGS,
    G4LM_MAGIC,
    G4LM_VERSION,
    HEADER_SIZE,
    dequantize_q4_g4,
    dequantize_q8_0,
    export_state_dict,
    pack_header,
    pack_tokenizer,
    pad_to_multiple,
    quantize_q4_g4,
    quantize_q8_0,
    unpack_header,
    unpack_tokenizer,
    verify_g4lm,
)


class TestHeader(unittest.TestCase):
    def test_pack_and_unpack_header_big_endian_64_bytes(self):
        cfg = {
            "arch_type": 1,
            "dim": 576,
            "hidden_dim": 1536,
            "n_layers": 30,
            "n_heads": 9,
            "n_kv_heads": 3,
            "vocab_size": 49152,
            "seq_len": 1024,
            "rope_theta": 100000.0,
            "rms_norm_eps": 1e-5,
            "flags": 2,
        }
        raw = pack_header(cfg)
        self.assertEqual(len(raw), HEADER_SIZE)
        self.assertEqual(len(raw), 64)
        self.assertEqual(raw[:4], b"G4LM")
        # Verify Big-Endian encoding of version (1) and dim (576 = 0x00000240)
        self.assertEqual(raw[4:8], b"\x00\x00\x00\x01")
        self.assertEqual(raw[12:16], b"\x00\x00\x02\x40")

        parsed = unpack_header(raw)
        self.assertEqual(parsed["magic"], G4LM_MAGIC)
        self.assertEqual(parsed["version"], G4LM_VERSION)
        self.assertEqual(parsed["dim"], 576)
        self.assertEqual(parsed["hidden_dim"], 1536)
        self.assertEqual(parsed["n_layers"], 30)
        self.assertEqual(parsed["n_heads"], 9)
        self.assertEqual(parsed["n_kv_heads"], 3)
        self.assertEqual(parsed["vocab_size"], 49152)
        self.assertEqual(parsed["seq_len"], 1024)
        self.assertAlmostEqual(parsed["rope_theta"], 100000.0, places=3)
        self.assertAlmostEqual(parsed["rms_norm_eps"], 1e-5, places=7)
        self.assertEqual(parsed["flags"], 2)


class TestQuantization(unittest.TestCase):
    def test_q4_g4_soa_layout_and_reconstruction(self):
        rng = np.random.default_rng(42)
        w = rng.uniform(-1.0, 1.0, size=(3, 64)).astype(np.float32)
        w[2, :32] = 0.0  # zero block edge case

        raw = quantize_q4_g4(w)
        # n_blocks = 2 -> scales = 8 bytes -> padded to 16 bytes; qs = 2*16 = 32 bytes -> 48 bytes/row
        self.assertEqual(len(raw), 3 * 48)
        # First scale of row 0 is Big-Endian float32 = max(|w[0, :32]|) / 7.0
        expected_scale0 = float(np.max(np.abs(w[0, :32])) / 7.0)
        actual_scale0 = struct.unpack(">f", raw[:4])[0]
        self.assertAlmostEqual(actual_scale0, expected_scale0, places=5)

        rec = dequantize_q4_g4(raw, 3, 64)
        self.assertEqual(rec.shape, (3, 64))
        max_err = float(np.max(np.abs(w - rec)))
        # Q4 step size is d = max/7 <= 1/7 ≈ 0.143, half-step <= 0.072
        self.assertLess(max_err, 0.08)
        self.assertTrue(np.allclose(rec[2, :32], 0.0))

    def test_q4_g4_nibble_packing_low_0_15_high_16_31(self):
        w = np.zeros((1, 32), dtype=np.float32)
        w[0, 0] = 7.0   # q[0] = 15 (0xF) -> low nibble of byte 0
        w[0, 16] = -7.0 # q[16] = 1 (0x1) -> high nibble of byte 0
        raw = quantize_q4_g4(w)
        # scales (4 bytes) padded to 16 bytes, so qs starts at offset 16
        byte0 = raw[16]
        self.assertEqual(byte0 & 0x0F, 15)
        self.assertEqual(byte0 >> 4, 1)

    def test_q8_0_soa_layout_and_reconstruction(self):
        rng = np.random.default_rng(7)
        w = rng.uniform(-2.0, 2.0, size=(2, 96)).astype(np.float32)
        w[1, 32:64] = 0.0

        raw = quantize_q8_0(w)
        # n_blocks = 3 -> scales = 12 bytes -> padded to 16 bytes; qs = 96 bytes -> 112 bytes/row
        self.assertEqual(len(raw), 2 * 112)
        rec = dequantize_q8_0(raw, 2, 96)
        self.assertEqual(rec.shape, (2, 96))
        max_err = float(np.max(np.abs(w - rec)))
        self.assertLess(max_err, 0.01)
        self.assertTrue(np.allclose(rec[1, 32:64], 0.0))

    def test_pad_to_multiple(self):
        arr = np.ones((5, 30), dtype=np.float32)
        padded = pad_to_multiple(arr, axis=1, multiple=32)
        self.assertEqual(padded.shape, (5, 32))
        self.assertTrue(np.all(padded[:, :30] == 1.0))
        self.assertTrue(np.all(padded[:, 30:] == 0.0))

        already = pad_to_multiple(padded, axis=1, multiple=32)
        self.assertEqual(already.shape, (5, 32))


class TestExportAndVerify(unittest.TestCase):
    def _make_tiny_state_dict(self, dim=64, hidden_dim=80, n_layers=2, n_heads=4, n_kv_heads=2, vocab_size=32, tied=True, qkv_bias=False):
        rng = np.random.default_rng(123)
        kv_dim = (dim // n_heads) * n_kv_heads
        sd = {
            "model.embed_tokens.weight": rng.uniform(-0.5, 0.5, (vocab_size, dim)).astype(np.float32),
            "model.norm.weight": np.ones(dim, dtype=np.float32),
        }
        if not tied:
            sd["lm_head.weight"] = rng.uniform(-0.5, 0.5, (vocab_size, dim)).astype(np.float32)
        for i in range(n_layers):
            p = f"model.layers.{i}"
            sd[f"{p}.input_layernorm.weight"] = np.ones(dim, dtype=np.float32)
            sd[f"{p}.self_attn.q_proj.weight"] = rng.uniform(-0.5, 0.5, (dim, dim)).astype(np.float32)
            sd[f"{p}.self_attn.k_proj.weight"] = rng.uniform(-0.5, 0.5, (kv_dim, dim)).astype(np.float32)
            sd[f"{p}.self_attn.v_proj.weight"] = rng.uniform(-0.5, 0.5, (kv_dim, dim)).astype(np.float32)
            if qkv_bias:
                sd[f"{p}.self_attn.q_proj.bias"] = rng.uniform(-0.1, 0.1, (dim,)).astype(np.float32)
                sd[f"{p}.self_attn.k_proj.bias"] = rng.uniform(-0.1, 0.1, (kv_dim,)).astype(np.float32)
                sd[f"{p}.self_attn.v_proj.bias"] = rng.uniform(-0.1, 0.1, (kv_dim,)).astype(np.float32)
            sd[f"{p}.self_attn.o_proj.weight"] = rng.uniform(-0.5, 0.5, (dim, dim)).astype(np.float32)
            sd[f"{p}.post_attention_layernorm.weight"] = np.ones(dim, dtype=np.float32)
            sd[f"{p}.mlp.gate_proj.weight"] = rng.uniform(-0.5, 0.5, (hidden_dim, dim)).astype(np.float32)
            sd[f"{p}.mlp.up_proj.weight"] = rng.uniform(-0.5, 0.5, (hidden_dim, dim)).astype(np.float32)
            sd[f"{p}.mlp.down_proj.weight"] = rng.uniform(-0.5, 0.5, (dim, hidden_dim)).astype(np.float32)
        cfg = {
            "arch_type": 2 if qkv_bias else 1,
            "dim": dim,
            "hidden_dim": hidden_dim,
            "n_layers": n_layers,
            "n_heads": n_heads,
            "n_kv_heads": n_kv_heads,
            "vocab_size": vocab_size,
            "seq_len": 256,
            "rope_theta": 10000.0,
            "rms_norm_eps": 1e-5,
            "tie_word_embeddings": tied,
        }
        return cfg, sd

    def test_export_and_verify_tied_with_hidden_padding(self):
        cfg, sd = self._make_tiny_state_dict(hidden_dim=80, tied=True, qkv_bias=False)
        with tempfile.TemporaryDirectory() as tmp:
            out_path = os.path.join(tmp, "tiny.g4lm")
            export_state_dict(cfg, sd, out_path)
            report = verify_g4lm(out_path)
            self.assertTrue(report["ok"])
            self.assertEqual(report["header"]["hidden_dim"], 96)  # 80 padded to 96
            self.assertEqual(report["header"]["flags"], FLAG_TIED_EMBEDDINGS)
            for name, offset in report["offsets"]:
                self.assertEqual(offset % 32, 0, f"{name} offset {offset} not 32-byte aligned")

    def test_export_and_verify_untied_with_qkv_bias(self):
        cfg, sd = self._make_tiny_state_dict(hidden_dim=64, tied=False, qkv_bias=True)
        with tempfile.TemporaryDirectory() as tmp:
            out_path = os.path.join(tmp, "tiny_bias.g4lm")
            export_state_dict(cfg, sd, out_path)
            report = verify_g4lm(out_path)
            self.assertTrue(report["ok"])
            self.assertEqual(report["header"]["flags"], FLAG_HAS_QKV_BIAS)
            tensor_names = [name for name, _ in report["offsets"]]
            self.assertIn("layer0.bqkv", tensor_names)
            self.assertIn("wcls", tensor_names)

    def test_export_rejects_dim_not_multiple_of_32(self):
        cfg, sd = self._make_tiny_state_dict(dim=48, hidden_dim=64, n_heads=4, n_kv_heads=2)
        with tempfile.TemporaryDirectory() as tmp:
            out_path = os.path.join(tmp, "bad_dim.g4lm")
            with self.assertRaises(ValueError):
                export_state_dict(cfg, sd, out_path)


class TestTokenizerPacking(unittest.TestCase):
    def test_pack_and_unpack_tokenizer_big_endian(self):
        vocab = [b"<|im_start|>", b"<|im_end|>", b"a", b"b", b"ab"]
        merges = [(2, 3, 4)]  # ("a", "b") -> "ab"
        raw = pack_tokenizer(vocab, merges, bos_id=0, eos_id=1, special_ids=[0, 1])

        # First 20 bytes: 5 Big-Endian uint32_t (vocab_size=5, n_merges=1, bos=0, eos=1, n_special=2)
        self.assertEqual(struct.unpack(">5I", raw[:20]), (5, 1, 0, 1, 2))

        parsed = unpack_tokenizer(raw)
        self.assertEqual(parsed["vocab"], vocab)
        self.assertEqual(parsed["merges"], merges)
        self.assertEqual(parsed["bos_id"], 0)
        self.assertEqual(parsed["eos_id"], 1)
        self.assertEqual(parsed["special_ids"], [0, 1])


if __name__ == "__main__":
    unittest.main()
