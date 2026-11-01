"""Read a GGUF file's metadata — just the header key/value block, not the tensors.

GGUF stores a flat table of key/value metadata before the tensor data: the
architecture, the context length, and the whole tokenizer (its model type, the
vocabulary, and the merges or scores it needs). gguftok reads exactly that
prefix and stops; it never maps a byte of weights.
"""

from __future__ import annotations

import struct
from typing import Any, BinaryIO

__all__ = ["read_metadata", "Metadata", "GgufError"]


class GgufError(ValueError):
    """The file is not a GGUF we can read."""


# GGUF metadata value types.
_U8, _I8, _U16, _I16, _U32, _I32, _F32, _BOOL, _STR, _ARR, _U64, _I64, _F64 = range(13)

_SCALAR = {
    _U8: ("<B", 1), _I8: ("<b", 1), _U16: ("<H", 2), _I16: ("<h", 2),
    _U32: ("<I", 4), _I32: ("<i", 4), _F32: ("<f", 4), _U64: ("<Q", 8),
    _I64: ("<q", 8), _F64: ("<d", 8),
}


class _Reader:
    def __init__(self, f: BinaryIO) -> None:
        self.f = f

    def take(self, n: int) -> bytes:
        b = self.f.read(n)
        if len(b) < n:
            raise GgufError("unexpected end of file reading GGUF metadata")
        return b

    def u32(self) -> int:
        return struct.unpack("<I", self.take(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.take(8))[0]

    def string(self) -> str:
        n = self.u64()
        if n > 1 << 34:
            raise GgufError("implausibly long string in GGUF metadata")
        return self.take(n).decode("utf-8", "replace")

    def value(self, vtype: int) -> Any:
        if vtype in _SCALAR:
            fmt, size = _SCALAR[vtype]
            return struct.unpack(fmt, self.take(size))[0]
        if vtype == _BOOL:
            return self.take(1) != b"\x00"
        if vtype == _STR:
            return self.string()
        if vtype == _ARR:
            etype = self.u32()
            n = self.u64()
            if etype == _STR:
                return [self.string() for _ in range(n)]
            if etype == _BOOL:
                return [self.take(1) != b"\x00" for _ in range(n)]
            if etype in _SCALAR:
                fmt, size = _SCALAR[etype]
                raw = self.take(size * n)
                return list(struct.unpack(f"<{n}{fmt[1:]}", raw))
            raise GgufError(f"unsupported GGUF array element type {etype}")
        raise GgufError(f"unsupported GGUF value type {vtype}")


class Metadata:
    """The parsed key/value metadata of a GGUF file."""

    def __init__(self, kv: dict[str, Any], *, version: int, tensor_count: int) -> None:
        self.kv = kv
        self.version = version
        self.tensor_count = tensor_count

    def get(self, key: str, default: Any = None) -> Any:
        return self.kv.get(key, default)

    @property
    def architecture(self) -> str | None:
        return self.get("general.architecture")

    @property
    def name(self) -> str | None:
        return self.get("general.name")

    @property
    def context_length(self) -> int | None:
        arch = self.architecture
        if arch:
            value = self.get(f"{arch}.context_length")
            if value is not None:
                return int(value)
        return None

    @property
    def tokenizer_model(self) -> str | None:
        return self.get("tokenizer.ggml.model")


def read_metadata(path: str) -> Metadata:
    """Parse the metadata block of the GGUF file at *path*."""
    with open(path, "rb") as f:
        r = _Reader(f)
        if r.take(4) != b"GGUF":
            raise GgufError("not a GGUF file (bad magic)")
        version = r.u32()
        if version not in (2, 3):
            raise GgufError(f"unsupported GGUF version {version} (need 2 or 3)")
        tensor_count = r.u64()
        kv_count = r.u64()
        if kv_count > 1 << 24:
            raise GgufError("implausibly many metadata entries")
        kv: dict[str, Any] = {}
        for _ in range(kv_count):
            key = r.string()
            kv[key] = r.value(r.u32())
        return Metadata(kv, version=version, tensor_count=tensor_count)
