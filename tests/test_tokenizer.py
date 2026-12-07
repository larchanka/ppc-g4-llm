import subprocess
import unittest
from transformers import AutoTokenizer


MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
G4LM_PATH = "build/smollm2-135m.g4lm"
HOST_BIN = "build/ppc_llm_host"


class TestCTokenizerParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.run(["make", "host"], check=True)
        cls.hf_tok = AutoTokenizer.from_pretrained(MODEL_ID)

    def _run_c_tokenize(self, text: str) -> tuple[list[int], str]:
        proc = subprocess.run(
            [HOST_BIN, G4LM_PATH, "--tokenize", text],
            check=True,
            capture_output=True,
            text=True,
        )
        header, _, decoded_part = proc.stdout.partition("\nDECODED:")
        raw = header[len("TOKENS:") :].strip()
        tokens = [int(x) for x in raw.split()] if raw else []
        decoded = decoded_part[:-1] if decoded_part.endswith("\n") else decoded_part
        return tokens, decoded

    def test_ascii_prompt_matches_hf(self):
        text = "The capital of France is"
        expected = self.hf_tok.encode(text, add_special_tokens=False)
        actual, decoded = self._run_c_tokenize(text)
        self.assertEqual(actual, expected)
        self.assertEqual(decoded, text)

    def test_punctuation_and_numbers_match_hf(self):
        text = "Hello, world! It's 123 (test)."
        expected = self.hf_tok.encode(text, add_special_tokens=False)
        actual, decoded = self._run_c_tokenize(text)
        self.assertEqual(actual, expected)
        self.assertEqual(decoded, text)

    def test_multibyte_utf8_matches_hf(self):
        text = "Привет, мир! 🚀"
        expected = self.hf_tok.encode(text, add_special_tokens=False)
        actual, decoded = self._run_c_tokenize(text)
        self.assertEqual(actual, expected)
        self.assertEqual(decoded, text)

    def test_special_tokens_match_hf(self):
        text = "<|im_start|>user\nHi!<|im_end|>"
        expected = self.hf_tok.encode(text, add_special_tokens=False)
        actual, decoded = self._run_c_tokenize(text)
        self.assertEqual(actual, expected)
        self.assertEqual(decoded, text)


if __name__ == "__main__":
    unittest.main()
