"""gguftok — count tokens and pack context straight from a GGUF model file.

Point it at a ``.gguf`` and it reads the model's own tokenizer and context
window — no weights loaded, no dependencies — then counts tokens exactly the way
that model would, and trims a pile of text to fit the context.

    >>> from gguftok import Gguf
    >>> m = Gguf.open("qwen2.5-7b-instruct.Q4_K_M.gguf")
    >>> m.context_length
    32768
    >>> m.count("Hello, world!")
    4

Pure standard library.
"""

from .gguf import GgufError, Metadata, read_metadata
from .model import Gguf, PackResult
from .tokenizers import TokenizerError

__version__ = "0.1.0"

__all__ = [
    "Gguf",
    "PackResult",
    "read_metadata",
    "Metadata",
    "GgufError",
    "TokenizerError",
    "__version__",
]
