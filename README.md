# gguftok

**Count tokens and pack context straight from a GGUF model file.**

A `.gguf` already contains everything needed to tokenize the way that model does
— its tokenizer type, its vocabulary, and its merges or scores — plus the context
length it was trained for. gguftok reads exactly that (no weights, no download of
a separate tokenizer) and counts tokens the way the model would, so you can
measure a prompt or trim it to fit before you ever load the model.

```python
from gguftok import Gguf

m = Gguf.open("qwen2.5-7b-instruct.Q4_K_M.gguf")
m.context_length        # 32768
m.count("Hello, world!") # 4
```

No dependencies — just the Python standard library. Python 3.9+.

---

## Why

Token counting usually means reaching for a tokenizer that's *separate* from the
model: a `tiktoken` encoding that's close but not the model's, or the HF
tokenizer files you have to fetch alongside the weights. But the GGUF you're
already running has the real tokenizer baked in. gguftok uses it — so the count
is the model's own, the context length is the model's own, and there's nothing
else to install or keep in sync.

It pairs with [ggufpeek](https://github.com/nirry-dev/ggufpeek): ggufpeek tells
you *what* a GGUF is; gguftok tells you how much of it your text will take.

## Install

```bash
pip install gguftok
```

Or vendor the `gguftok/` package — it's pure standard library, no build step.

## Use it

### In Python

```python
from gguftok import Gguf

m = Gguf.open("model.gguf")

m.count("some text")           # token count
m.encode("some text")          # the token ids
m.context_length               # the model's trained context window
m.tokenizer_model              # "gpt2" or "llama"

# Trim a list of segments to the newest that fit a budget (default: context_length)
packed = m.pack(messages, budget=8000, keep_first=True)
packed.kept                    # the segments that fit, oldest dropped
packed.dropped                 # how many were dropped
packed.tokens                  # total tokens kept
```

### On the command line

```bash
gguftok model.gguf                    # architecture, tokenizer, vocab size, context length
gguftok model.gguf -c "some text"     # token count
echo "some text" | gguftok model.gguf -c -   # count from stdin
gguftok model.gguf -c "text" --encode # the token ids
gguftok model.gguf --json             # machine-readable
```

Exit status: `0` on success, `2` for a bad call or a GGUF it can't read.

## What it handles

- **Byte-level BPE** (`gpt2`) — GPT-2 and the many modern models that follow it:
  Llama 3, Qwen, Mistral, Phi. Text is split by the GPT-2 pre-tokenizer, byte-
  encoded, and merged by rank.
- **SentencePiece** (`llama`) — Llama 1/2, CodeLlama. Spaces become `▁`, symbols
  merge by token score (highest first), with a byte fallback for anything out of
  vocabulary.

Counts use the model's own vocabulary and merge rules, so for these families they
match the reference tokenizer. A model with an unusual pre-tokenizer can differ by
a handful of tokens — close enough to budget a context window safely, not a claim
of byte-for-byte parity. Other tokenizer types (WordPiece/BERT, T5, RWKV) are
reported clearly as unsupported rather than guessed at.

## What it is not

- **Not an inference engine.** It reads the header and stops; it never loads
  weights. Pair it with llama.cpp (or [oneslot](https://github.com/nirry-dev/oneslot))
  to actually run the model.
- **Not a chat-template renderer.** `pack` counts raw text segments; if you need
  the exact prompt a chat model sees, render the template first and pass the
  strings in.

## License

MIT. Part of [Nirry Labs](https://nirry.net) — local-first AI and security tools,
dependency-light and auditable by design.
