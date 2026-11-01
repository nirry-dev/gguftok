"""Command line: inspect a GGUF's tokenizer, or count tokens with it.

    gguftok model.gguf                     # architecture, tokenizer, vocab, context length
    gguftok model.gguf -c "some text"      # token count
    some-text | gguftok model.gguf -c -    # count from stdin
    gguftok model.gguf -c "text" --encode  # the token ids

Exit status: 0 on success, 2 for a bad call or a GGUF gguftok can't read.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from . import __version__
from .gguf import GgufError
from .model import Gguf
from .tokenizers import TokenizerError


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="gguftok", description="Count tokens and read the tokenizer from a GGUF model file.")
    p.add_argument("model", help="path to a .gguf model file")
    p.add_argument("-c", "--count", metavar="TEXT", help='text to tokenize ("-" reads stdin)')
    p.add_argument("--encode", action="store_true", help="with --count, print the token ids instead of the count")
    p.add_argument("--json", action="store_true", help="output JSON")
    p.add_argument("-V", "--version", action="version", version=f"gguftok {__version__}")
    return p


def _info(model: Gguf) -> dict:
    return {
        "name": model.name,
        "architecture": model.architecture,
        "tokenizer": model.tokenizer_model,
        "vocab_size": model.vocab_size,
        "context_length": model.context_length,
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    try:
        model = Gguf.open(args.model)
    except (OSError, GgufError, TokenizerError) as err:
        print(f"gguftok: {err}", file=sys.stderr)
        return 2

    if args.count is not None:
        text = sys.stdin.read() if args.count == "-" else args.count
        ids = model.encode(text)
        if args.encode:
            print(json.dumps(ids) if args.json else " ".join(map(str, ids)))
        elif args.json:
            print(json.dumps({"tokens": len(ids)}))
        else:
            print(len(ids))
        return 0

    info = _info(model)
    if args.json:
        print(json.dumps(info, indent=2))
    else:
        for key, value in info.items():
            print(f"{key:>16}: {'—' if value is None else value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
