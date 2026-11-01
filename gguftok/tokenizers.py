"""The two tokenizers GGUF files carry, built from their metadata.

* ``gpt2`` — byte-level BPE (GPT-2, and the many modern models that follow it:
  Llama 3, Qwen, Mistral, Phi). Text is split by the GPT-2 pre-tokenizer, each
  piece is byte-encoded, and merges are applied by rank.
* ``llama`` — SentencePiece BPE (Llama 1/2, CodeLlama). Spaces become ``U+2581``
  and adjacent symbols are merged by token score, highest first, with a byte
  fallback for anything out of vocabulary.

Counts use the model's own vocabulary and merge rules, so for GPT-2-family and
SentencePiece models they match the reference tokenizer. A model with an unusual
pre-tokenizer can differ by a few tokens — close enough to budget a context
window, not a promise of byte-for-byte parity.
"""

from __future__ import annotations

import heapq
import unicodedata
from typing import Iterable, List

from .gguf import Metadata

__all__ = ["build_tokenizer", "BpeTokenizer", "SpmTokenizer", "TokenizerError"]


class TokenizerError(ValueError):
    """The GGUF file uses a tokenizer gguftok does not implement."""


# --- GPT-2 byte <-> unicode map -------------------------------------------

def _bytes_to_unicode() -> dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


_BYTE_ENCODER = _bytes_to_unicode()

# --- GPT-2 pre-tokenizer ---------------------------------------------------

_CONTRACTIONS = ("'s", "'t", "'re", "'ve", "'m", "'ll", "'d")


def _is_letter(ch: str) -> bool:
    return unicodedata.category(ch)[0] == "L"


def _is_number(ch: str) -> bool:
    return unicodedata.category(ch)[0] == "N"


def _is_other(ch: str) -> bool:
    return not ch.isspace() and not _is_letter(ch) and not _is_number(ch)


def pretokenize(text: str) -> List[str]:
    """Split text the way GPT-2 does, as a scanner (stdlib ``re`` lacks \\p{L})."""
    out: List[str] = []
    i, n = 0, len(text)
    while i < n:
        for c in _CONTRACTIONS:
            if text.startswith(c, i):
                out.append(c)
                i += len(c)
                break
        else:
            ch = text[i]
            lead_space = ch == " " and i + 1 < n
            if (lead_space and _is_letter(text[i + 1])) or _is_letter(ch):
                j = i + 1 if lead_space else i
                while j < n and _is_letter(text[j]):
                    j += 1
                out.append(text[i:j])
                i = j
            elif (lead_space and _is_number(text[i + 1])) or _is_number(ch):
                j = i + 1 if lead_space else i
                while j < n and _is_number(text[j]):
                    j += 1
                out.append(text[i:j])
                i = j
            elif (lead_space and _is_other(text[i + 1])) or _is_other(ch):
                j = i + 1 if lead_space else i
                while j < n and _is_other(text[j]):
                    j += 1
                out.append(text[i:j])
                i = j
            elif ch.isspace():
                j = i
                while j < n and text[j].isspace():
                    j += 1
                if j < n and j - i >= 2:  # keep one space for the next word's run
                    out.append(text[i:j - 1])
                    i = j - 1
                else:
                    out.append(text[i:j])
                    i = j
            else:  # pragma: no cover - every character falls into a class above
                out.append(ch)
                i += 1
    return out


# --- BPE (gpt2) ------------------------------------------------------------

class BpeTokenizer:
    def __init__(self, tokens: List[str], merges: List[str]) -> None:
        self.vocab = {t: i for i, t in enumerate(tokens)}
        self.ranks = {}
        for rank, m in enumerate(merges):
            parts = m.split(" ")
            if len(parts) == 2:
                self.ranks[(parts[0], parts[1])] = rank

    def _merge(self, symbols: List[str]) -> List[str]:
        if len(symbols) < 2:
            return symbols
        word = symbols
        while True:
            best, best_rank = None, None
            for pair in zip(word, word[1:]):
                rank = self.ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best, best_rank = pair, rank
            if best is None:
                break
            merged: List[str] = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and (word[i], word[i + 1]) == best:
                    merged.append(word[i] + word[i + 1])
                    i += 2
                else:
                    merged.append(word[i])
                    i += 1
            word = merged
            if len(word) == 1:
                break
        return word

    def encode(self, text: str) -> List[int]:
        ids: List[int] = []
        for piece in pretokenize(text):
            encoded = "".join(_BYTE_ENCODER[b] for b in piece.encode("utf-8"))
            for sub in self._merge(list(encoded)):
                tid = self.vocab.get(sub)
                if tid is not None:
                    ids.append(tid)
                else:  # fall back to the single byte-chars, which are always in vocab
                    for ch in sub:
                        bid = self.vocab.get(ch)
                        if bid is not None:
                            ids.append(bid)
        return ids


# --- SPM (llama) -----------------------------------------------------------

class SpmTokenizer:
    def __init__(self, tokens: List[str], scores: List[float]) -> None:
        self.vocab = {t: i for i, t in enumerate(tokens)}
        self.scores = scores
        self.add_prefix = True

    def encode(self, text: str) -> List[int]:
        norm = text.replace(" ", "▁")
        if self.add_prefix:
            norm = "▁" + norm
        if not norm:
            return []
        chars = list(norm)
        count = len(chars)
        nxt = [k + 1 if k + 1 < count else -1 for k in range(count)]
        prv = [k - 1 for k in range(count)]
        txt = chars
        alive = [True] * count

        heap: list = []

        def consider(i: int) -> None:
            j = nxt[i]
            if j == -1:
                return
            tid = self.vocab.get(txt[i] + txt[j])
            if tid is not None:
                heapq.heappush(heap, (-self.scores[tid], i, j, txt[i] + txt[j]))

        for k in range(count):
            consider(k)
        while heap:
            _, i, j, merged = heapq.heappop(heap)
            if not alive[i] or not alive[j] or nxt[i] != j or txt[i] + txt[j] != merged:
                continue  # stale candidate
            txt[i] = merged
            alive[j] = False
            nxt[i] = nxt[j]
            if nxt[j] != -1:
                prv[nxt[j]] = i
            consider(i)
            if prv[i] != -1:
                consider(prv[i])

        ids: List[int] = []
        k = 0
        while k != -1:
            if alive[k]:
                tid = self.vocab.get(txt[k])
                if tid is not None:
                    ids.append(tid)
                else:
                    for b in txt[k].encode("utf-8"):
                        bid = self.vocab.get(f"<0x{b:02X}>")
                        if bid is not None:
                            ids.append(bid)
            k = nxt[k]
        return ids


def build_tokenizer(meta: Metadata):
    """Build the tokenizer described by a GGUF's metadata."""
    model = meta.tokenizer_model
    tokens = meta.get("tokenizer.ggml.tokens")
    if not tokens:
        raise TokenizerError("GGUF has no tokenizer vocabulary (tokenizer.ggml.tokens)")
    if model == "gpt2":
        return BpeTokenizer(tokens, meta.get("tokenizer.ggml.merges") or [])
    if model == "llama":
        scores = meta.get("tokenizer.ggml.scores")
        if not scores:
            raise TokenizerError("SentencePiece GGUF has no tokenizer.ggml.scores")
        return SpmTokenizer(tokens, scores)
    raise TokenizerError(f"unsupported tokenizer model {model!r} (gguftok handles 'gpt2' and 'llama')")
