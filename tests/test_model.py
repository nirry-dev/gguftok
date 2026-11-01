import os
import tempfile
import unittest

from gguftok import Gguf
from tests.ggufwriter import write_gguf
from tests.test_tokenizers import BPE_MERGES, BPE_TOKENS


class TestModel(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        path = os.path.join(self.d.name, "m.gguf")
        write_gguf(path, arch="llama", context_length=8, tokenizer="gpt2", tokens=BPE_TOKENS, merges=BPE_MERGES)
        self.m = Gguf.open(path)  # counts: "abc"=1, "ab"=1, "ad"=2

    def tearDown(self):
        self.d.cleanup()

    def test_properties(self):
        self.assertEqual(self.m.context_length, 8)
        self.assertEqual(self.m.tokenizer_model, "gpt2")
        self.assertEqual(self.m.vocab_size, len(BPE_TOKENS))

    def test_pack_trims_oldest_to_budget(self):
        r = self.m.pack(["abc", "ab", "ad"], budget=3)
        self.assertEqual(r.kept, ["ab", "ad"])
        self.assertEqual(r.dropped, 1)
        self.assertEqual(r.tokens, 3)
        self.assertTrue(r)

    def test_pack_keep_first(self):
        r = self.m.pack(["abc", "ab", "ad"], budget=3, keep_first=True)
        self.assertEqual(r.kept, ["abc", "ad"])
        self.assertEqual(r.kept_indexes, [0, 2])

    def test_pack_defaults_to_context_length(self):
        r = self.m.pack(["abc", "ab", "ad"])  # budget = 8, everything fits
        self.assertEqual(r.dropped, 0)
        self.assertEqual(r.tokens, 4)


if __name__ == "__main__":
    unittest.main()
