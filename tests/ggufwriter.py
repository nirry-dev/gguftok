"""Write tiny, valid GGUF v3 files for the tests — metadata only, no tensors."""

import struct

_STR, _U32, _F32, _ARR = 8, 4, 6, 9


def _gstr(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _kv_string(key, val):
    return _gstr(key) + struct.pack("<I", _STR) + _gstr(val)


def _kv_u32(key, val):
    return _gstr(key) + struct.pack("<I", _U32) + struct.pack("<I", val)


def _kv_arr_str(key, vals):
    out = _gstr(key) + struct.pack("<I", _ARR) + struct.pack("<I", _STR) + struct.pack("<Q", len(vals))
    return out + b"".join(_gstr(v) for v in vals)


def _kv_arr_f32(key, vals):
    out = _gstr(key) + struct.pack("<I", _ARR) + struct.pack("<I", _F32) + struct.pack("<Q", len(vals))
    return out + b"".join(struct.pack("<f", v) for v in vals)


def write_gguf(
    path,
    *,
    arch="llama",
    context_length=4096,
    tokenizer="gpt2",
    tokens=None,
    merges=None,
    scores=None,
    raw=None,
):
    """Write a GGUF file with the given metadata. `raw` overrides everything."""
    if raw is not None:
        with open(path, "wb") as f:
            f.write(raw)
        return path

    kvs = []
    if arch is not None:
        kvs.append(_kv_string("general.architecture", arch))
        if context_length is not None:
            kvs.append(_kv_u32(f"{arch}.context_length", context_length))
    if tokenizer is not None:
        kvs.append(_kv_string("tokenizer.ggml.model", tokenizer))
    if tokens is not None:
        kvs.append(_kv_arr_str("tokenizer.ggml.tokens", tokens))
    if merges is not None:
        kvs.append(_kv_arr_str("tokenizer.ggml.merges", merges))
    if scores is not None:
        kvs.append(_kv_arr_f32("tokenizer.ggml.scores", scores))

    header = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0) + struct.pack("<Q", len(kvs))
    with open(path, "wb") as f:
        f.write(header + b"".join(kvs))
    return path
