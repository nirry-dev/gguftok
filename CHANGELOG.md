# Changelog

All notable changes to gguftok are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project aims to
follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] — 2026-11-01

First release.

### Added
- `Gguf.open(path)` — read a GGUF's metadata block (no weights) and build its
  tokenizer: `.count(text)`, `.encode(text)`, `.context_length`,
  `.tokenizer_model`, `.vocab_size`, and `.pack(segments, budget)` to trim text
  to a token budget.
- Byte-level BPE (`gpt2`) with the GPT-2 pre-tokenizer, and SentencePiece
  (`llama`) with score-based merging and byte fallback — both built from the
  file's own vocabulary and merges/scores.
- A GGUF v2/v3 metadata reader (`read_metadata`), and clear errors for a bad file
  or an unsupported tokenizer model.
- A `gguftok` command-line tool (info, `--count`, `--encode`, `--json`), also
  runnable as `python -m gguftok`.
- Pure standard library.
