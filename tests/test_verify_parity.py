import unittest
import torch

from tools.verify_parity import (
    ParityResult,
    compare_outputs,
    dequantize_q4_g4_tensor,
    dequantize_q8_0_tensor,
)


class TestVerifyParity(unittest.TestCase):
    def test_dequantize_q4_g4_tensor_exact_values_and_zeros(self):
        row0 = torch.zeros(32, dtype=torch.float32)
        row0[0] = 7.0
        row0[1] = -7.0
        row0[2] = 3.0
        row1 = torch.zeros(32, dtype=torch.float32)
        w = torch.stack([row0, row1], dim=0)

        out = dequantize_q4_g4_tensor(w)
        self.assertEqual(out.shape, (2, 32))
        self.assertAlmostEqual(float(out[0, 0]), 7.0, places=5)
        self.assertAlmostEqual(float(out[0, 1]), -7.0, places=5)
        self.assertAlmostEqual(float(out[0, 2]), 3.0, places=5)
        self.assertTrue(torch.all(out[1] == 0.0))

    def test_dequantize_q8_0_tensor_exact_values_and_zeros(self):
        row0 = torch.zeros(32, dtype=torch.float32)
        row0[0] = 127.0
        row0[1] = -127.0
        row0[2] = 42.0
        row1 = torch.zeros(32, dtype=torch.float32)
        w = torch.stack([row0, row1], dim=0)

        out = dequantize_q8_0_tensor(w)
        self.assertEqual(out.shape, (2, 32))
        self.assertAlmostEqual(float(out[0, 0]), 127.0, places=5)
        self.assertAlmostEqual(float(out[0, 1]), -127.0, places=5)
        self.assertAlmostEqual(float(out[0, 2]), 42.0, places=5)
        self.assertTrue(torch.all(out[1] == 0.0))

    def test_compare_outputs_match_and_mismatch(self):
        ok = compare_outputs("hello world", "hello world", [1, 2], [1, 2])
        self.assertIsInstance(ok, ParityResult)
        self.assertTrue(ok.matched)
        self.assertIsNone(ok.first_mismatch_idx)

        bad = compare_outputs("hello there", "hello world", [1, 3], [1, 2])
        self.assertFalse(bad.matched)
        self.assertEqual(bad.first_mismatch_idx, 1)


if __name__ == "__main__":
    unittest.main()
