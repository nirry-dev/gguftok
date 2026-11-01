import io
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

from gguftok.cli import main
from tests.ggufwriter import write_gguf
from tests.test_tokenizers import BPE_MERGES, BPE_TOKENS


def run(argv):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main(argv)
    return code, out.getvalue(), err.getvalue()


class TestCli(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.d.name, "m.gguf")
        write_gguf(self.path, arch="qwen2", context_length=32768, tokenizer="gpt2", tokens=BPE_TOKENS, merges=BPE_MERGES)

    def tearDown(self):
        self.d.cleanup()

    def test_info(self):
        code, out, _ = run([self.path])
        self.assertEqual(code, 0)
        self.assertIn("qwen2", out)
        self.assertIn("32768", out)

    def test_count(self):
        code, out, _ = run([self.path, "-c", "abc"])
        self.assertEqual(code, 0)
        self.assertEqual(out.strip(), "1")

    def test_encode(self):
        code, out, _ = run([self.path, "-c", "abcd", "--encode"])
        self.assertEqual(code, 0)
        self.assertEqual(out.strip(), "6 4")

    def test_json_info(self):
        import json

        code, out, _ = run([self.path, "--json"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["context_length"], 32768)

    def test_missing_file(self):
        code, _, err = run([os.path.join(self.d.name, "nope.gguf")])
        self.assertEqual(code, 2)
        self.assertIn("gguftok:", err)

    def test_unsupported_tokenizer(self):
        bert = os.path.join(self.d.name, "bert.gguf")
        write_gguf(bert, tokenizer="bert", tokens=["a"])
        code, _, err = run([bert])
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
