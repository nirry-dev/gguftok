"""The high-level handle: open a GGUF, count tokens, pack text to a budget."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

from .gguf import Metadata, read_metadata
from .tokenizers import build_tokenizer

__all__ = ["Gguf", "PackResult"]


@dataclass
class PackResult:
    """What :meth:`Gguf.pack` kept and dropped."""

    kept: List[str]
    kept_indexes: List[int]
    dropped: int
    tokens: int
    budget: int

    def __bool__(self) -> bool:
        return self.tokens <= self.budget


class Gguf:
    """A GGUF model's tokenizer and context window."""

    def __init__(self, meta: Metadata) -> None:
        self.meta = meta
        self.tokenizer = build_tokenizer(meta)

    @classmethod
    def open(cls, path: str) -> "Gguf":
        return cls(read_metadata(path))

    @property
    def architecture(self) -> Optional[str]:
        return self.meta.architecture

    @property
    def name(self) -> Optional[str]:
        return self.meta.name

    @property
    def tokenizer_model(self) -> Optional[str]:
        return self.meta.tokenizer_model

    @property
    def context_length(self) -> Optional[int]:
        return self.meta.context_length

    @property
    def vocab_size(self) -> int:
        return len(self.tokenizer.vocab)

    def encode(self, text: str) -> List[int]:
        """Token ids for *text*, using the model's own tokenizer."""
        return self.tokenizer.encode(text)

    def count(self, text: str) -> int:
        """How many tokens *text* is."""
        return len(self.tokenizer.encode(text))

    def pack(self, segments: Sequence[str], budget: Optional[int] = None, *, keep_first: bool = False) -> PackResult:
        """Keep the most recent *segments* that fit in *budget* tokens.

        Segments are counted independently and kept from the end (newest first);
        once one doesn't fit, older ones are dropped. With *keep_first* the first
        segment (a system prompt, say) is always kept and counted first. *budget*
        defaults to the model's context length.
        """
        if budget is None:
            budget = self.context_length
            if budget is None:
                raise ValueError("no budget given and the GGUF has no context_length")
        counts = [self.count(s) for s in segments]
        chosen: set[int] = set()
        total = 0
        pinned = 0 if keep_first and segments else None
        if pinned is not None:
            total += counts[0]
            chosen.add(0)
        for idx in range(len(segments) - 1, -1, -1):
            if idx == pinned:
                continue
            if total + counts[idx] <= budget:
                total += counts[idx]
                chosen.add(idx)
            else:
                break
        kept_indexes = sorted(chosen)
        return PackResult(
            kept=[segments[i] for i in kept_indexes],
            kept_indexes=kept_indexes,
            dropped=len(segments) - len(kept_indexes),
            tokens=total,
            budget=budget,
        )
