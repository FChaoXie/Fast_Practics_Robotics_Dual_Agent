"""Budget only the SAM3 text input. The target, scope and pixel constraints stay intact."""
from __future__ import annotations

from functools import lru_cache
import json
import os
from pathlib import Path
import re

from harness.runtime.cell import ROOT


class PromptTooLong(ValueError):
    """A deterministic text error, distinct from an empty detector result."""

    def __init__(self, length, limit, attempts=()):
        self.length = int(length)
        self.limit = int(limit)
        self.attempts = list(attempts)
        super().__init__(f"prompt_too_long: {self.length} tokens including special tokens "
                         f"(limit {self.limit}). Use a shorter identifying phrase. "
                         f"Attempts: {self.attempts}")


@lru_cache(maxsize=2)
def _tokenizer(root):
    # Do not import torch, load weights, or mutate the processor's shared tokenizer.
    path = root / "sam3"
    if not (path / "tokenizer.json").is_file() or not (path / "config.json").is_file():
        return None
    try:
        from tokenizers import Tokenizer
    except ImportError:
        # A thin client can delegate the check to the inference worker.
        return None
    spec = json.loads((path / "config.json").read_text(encoding="utf-8"))
    limit = spec.get("detector_config", spec)["text_config"]["max_position_embeddings"]
    if type(limit) is not int or limit <= 0:
        raise ValueError("Invalid SAM3 text position limit")
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer, limit


def short_prompt(text, *, boxed=False):
    """Prefer lossless simplifications. Never truncate identifiers or remove a negative clause."""
    loaded = _tokenizer(Path(os.getenv("HARNESS_MODEL_ROOT", ROOT / "models")).resolve())
    if loaded is None:
        return text, None
    tokenizer, limit = loaded

    def size(phrase):
        return len(tokenizer.encode(phrase, add_special_tokens=True).ids)

    length = size(text)
    if length <= limit:
        return text, None
    attempts = []
    # Preserve target-defining adjectives and word order. A box already supplies
    # the location, so an identifying clause can omit ancillary location prose.
    simple = re.sub(r"\b(?:the|please|exactly|immediately|clearly)\b", " ", text, flags=re.I)
    simple = " ".join(simple.split())
    candidates = [simple]
    if boxed:
        first, *rest = re.split(r"[,;.]|\b(?:beside|adjacent to|surrounded by|located|extending)\b",
                                simple, maxsplit=1, flags=re.I)
        # Keep explicit numbers, ordinals and exclusions if they occur in the suffix.
        required = re.findall(r"\b(?:exclude|except|not|without)\b.*", rest[0], flags=re.I) if rest else []
        compact = " ".join([first.strip(), *required]).strip()
        suffix = rest[0][:-len(required[0])] if required else (rest[0] if rest else "")
        if (len(first.split()) >= 2 and not re.search(r"\b[A-Z]\b", suffix) and not re.search(
                r"\d|\b(?:first|second|third|fourth|fifth|last|outermost|innermost|leftmost|rightmost)\b",
                suffix, flags=re.I)):
            candidates.append(compact)
    for phrase in dict.fromkeys(candidates):
        if not phrase or phrase == text:
            continue
        count = size(phrase)
        attempts.append(dict(prompt=phrase[:256], tokens=count))
        if count <= limit:
            return phrase, dict(original_tokens=length, tokens=count, limit=limit, attempts=attempts)
    raise PromptTooLong(length, limit, attempts)
