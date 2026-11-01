import os
import tempfile
import unittest

from gguftok import Gguf, TokenizerError
from gguftok.tokenizers import pretokenize
from tests.ggufwriter import write_gguf

# A tiny BPE vocab. Byte-level chars map to themselves for printable ASCII;
# space (0x20) byte-encodes to 'Ġ' (U+0120).
BPE_TOKENS = ["<unk>", "a", "b", "c", "d", "ab", "abc", "Ġ", "Ġa"]
BPE_MERGES = ["a b", "ab c", "Ġ a"]

# A tiny SentencePiece vocab with scores aligned by index.
SPM_TOKENS = ["<unk>", "▁", "a", "b", "ab", "▁a", "▁ab", "<0x7A>"]
SPM_SCORES = [0.0, -10.0, -3.0, -3.0, -1.0, -2.0, -0.5, -20.0]


def _tmp():
    d = tempfile.TemporaryDirectory()
    return d, os.path.join(d.name, "m.gguf")


class TestPretokenizer(unittest.TestCase):
    def test_words_and_spaces(self):
        self.assertEqual(pretokenize("Hello world"), ["Hello", " world"])
        self.assertEqual(pretokenize("Hello, world!"), ["Hello", ",", " world", "!"])
        self.assertEqual(pretokenize("a  b"), ["a", " ", " b"])

    def test_numbers_and_contractions(self):
        self.assertEqual(pretokenize("it's 42"), ["it", "'s", " 42"])


class TestBpe(unittest.TestCase):
    def setUp(self):
        self.d, self.path = _tmp()
        write_gguf(self.path, arch="llama", context_length=8, tokenizer="gpt2", tokens=BPE_TOKENS, merges=BPE_MERGES)
        self.m = Gguf.open(self.path)

    def tearDown(self):
        self.d.cleanup()

    def test_full_merge(self):
        self.assertEqual(self.m.encode("abc"), [6])
        self.assertEqual(self.m.count("abc"), 1)

    def test_partial_merge(self):
        self.assertEqual(self.m.encode("ab"), [5])
        self.assertEqual(self.m.encode("abcd"), [6, 4])  # abc + d

    def test_no_merge(self):
        self.assertEqual(self.m.encode("ad"), [1, 4])  # a, d

    def test_leading_space(self):
        self.assertEqual(self.m.encode(" a"), [8])  # "Ġa"


class TestSpm(unittest.TestCase):
    def setUp(self):
        self.d, self.path = _tmp()
        write_gguf(self.path, arch="llama", context_length=8, tokenizer="llama", tokens=SPM_TOKENS, scores=SPM_SCORES)
        self.m = Gguf.open(self.path)

    def tearDown(self):
        self.d.cleanup()

    def test_merges_by_score(self):
        self.assertEqual(self.m.encode("ab"), [6])  # ▁ + a + b -> ▁ab
        self.assertEqual(self.m.encode("a"), [5])  # ▁a

    def test_byte_fallback(self):
        self.assertEqual(self.m.encode("z"), [1, 7])  # ▁ , then <0x7A>


class TestUnsupported(unittest.TestCase):
    def test_unknown_tokenizer_model(self):
        d, path = _tmp()
        try:
            write_gguf(path, tokenizer="bert", tokens=["a"])
            with self.assertRaises(TokenizerError):
                Gguf.open(path)
        finally:
            d.cleanup()


if __name__ == "__main__":
    unittest.main()
