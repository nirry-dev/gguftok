# Contributing to gguftok

Thanks for taking a look. gguftok's job is narrow and exact: read a GGUF's own
tokenizer and count tokens the way that model does.

## The most useful bug report

A real `.gguf` where gguftok's count is wrong — a model, a short string, the count
gguftok gives, and the count the reference tokenizer gives. Tokenizer edge cases
(pre-tokenizer quirks, byte fallback, a new tokenizer model type) are exactly
what moves this forward.

## Ground rules

- **Standard library only.** No runtime dependencies. Tests use `unittest`.
- **Every change comes with a test.** The suite builds tiny synthetic GGUF files
  with known vocabularies (see `tests/ggufwriter.py`), so tokenizer behavior can
  be checked exactly without downloading a model.
- **Fail loudly on the unknown.** A tokenizer type gguftok doesn't implement is a
  clear error, never a wrong guess.

## Running the tests

```bash
python -m unittest discover -s tests -t .
```

No install needed — the tests import the package from the repo root.

## Scope

In: GGUF metadata reading, the BPE and SentencePiece tokenizers, counting, and
context packing. Out: loading weights, running inference, and chat-template
rendering. Security reports go to **info@nirry.net** — see [SECURITY.md](SECURITY.md).
