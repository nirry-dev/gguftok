import os
import struct
import tempfile
import unittest

from gguftok import GgufError, read_metadata
from tests.ggufwriter import write_gguf


class GgufTemp(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.dir.name, "m.gguf")

    def tearDown(self):
        self.dir.cleanup()


class TestParser(GgufTemp):
    def test_reads_metadata(self):
        write_gguf(self.path, arch="qwen2", context_length=32768, tokenizer="gpt2", tokens=["a", "b"], merges=["a b"])
        meta = read_metadata(self.path)
        self.assertEqual(meta.version, 3)
        self.assertEqual(meta.tensor_count, 0)
        self.assertEqual(meta.architecture, "qwen2")
        self.assertEqual(meta.context_length, 32768)
        self.assertEqual(meta.tokenizer_model, "gpt2")
        self.assertEqual(meta.get("tokenizer.ggml.tokens"), ["a", "b"])
        self.assertEqual(meta.get("tokenizer.ggml.merges"), ["a b"])

    def test_bad_magic(self):
        write_gguf(self.path, raw=b"NOPE" + b"\x00" * 16)
        with self.assertRaises(GgufError):
            read_metadata(self.path)

    def test_bad_version(self):
        write_gguf(self.path, raw=b"GGUF" + struct.pack("<I", 1) + struct.pack("<Q", 0) + struct.pack("<Q", 0))
        with self.assertRaises(GgufError):
            read_metadata(self.path)

    def test_truncated(self):
        write_gguf(self.path, raw=b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0))  # missing kv_count
        with self.assertRaises(GgufError):
            read_metadata(self.path)


if __name__ == "__main__":
    unittest.main()
