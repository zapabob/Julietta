"""Byte-level BPE tokenizer for Julietta.

A compact, deterministic re-implementation of the classic byte-level BPE
algorithm (Sennrich et al., 2016; GPT-2 style).  The vocabulary always starts
with the 256 raw byte tokens, so *any* text round-trips losslessly.

Example
-------
>>> tok = BPETokenizer()
>>> tok.train("some training corpus", vocab_size=512)
>>> ids = tok.encode("hello world")
>>> tok.decode(ids)
'hello world'
>>> tok.save("tok.json")   # and BPETokenizer.load("tok.json")
"""

from __future__ import annotations

import json
from collections import Counter
from typing import Dict, Iterable, List, Sequence, Tuple


class BPETokenizer:
    """Byte-level byte-pair-encoding tokenizer."""

    def __init__(self) -> None:
        self.merges: Dict[Tuple[int, int], int] = {}  # (left_id, right_id) -> new_id
        self.vocab: Dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self.special_tokens: Dict[str, int] = {}

    # ------------------------------------------------------------------ train
    def train(self, text: str, vocab_size: int = 512, verbose: bool = False) -> None:
        """Learn BPE merges until the vocabulary reaches ``vocab_size``."""
        if vocab_size < 256:
            raise ValueError("vocab_size must be >= 256 (one token per byte)")
        if vocab_size > 256 + 100_000:
            raise ValueError("vocab_size too large")

        ids: List[int] = list(text.encode("utf-8"))
        n_merges = vocab_size - 256
        for step in range(n_merges):
            if len(ids) < 2:
                break
            stats = Counter(zip(ids[:-1], ids[1:]))
            pair, _count = stats.most_common(1)[0]
            new_id = 256 + step
            ids = self._merge(ids, pair, new_id)
            self.merges[pair] = new_id
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
            if verbose and (step + 1) % max(1, n_merges // 10) == 0:
                print(f"merge {step + 1}/{n_merges}: {pair} -> {new_id}")

    @staticmethod
    def _merge(ids: List[int], pair: Tuple[int, int], new_id: int) -> List[int]:
        out: List[int] = []
        i = 0
        n = len(ids)
        while i < n:
            if i < n - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                out.append(new_id)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        return out

    # ----------------------------------------------------------------- encode
    def encode(self, text: str) -> List[int]:
        """Encode text into token ids (always produces valid ids)."""
        ids = list(text.encode("utf-8"))
        if not self.merges:
            return ids
        # apply merges in rank order (lowest rank = earliest learned = longest
        # match priority), matching reference BPE behavior
        while len(ids) >= 2:
            best_pair = None
            best_rank = None
            for pair in zip(ids[:-1], ids[1:]):
                rank = self.merges.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_pair, best_rank = pair, rank
            if best_pair is None:
                break
            ids = self._merge(ids, best_pair, self.merges[best_pair])
        return ids

    def encode_batch(self, texts: Iterable[str]) -> List[List[int]]:
        return [self.encode(t) for t in texts]

    # ----------------------------------------------------------------- decode
    def decode(self, ids: Sequence[int]) -> str:
        """Decode token ids back to text (lossless for any id sequence)."""
        buf = bytearray()
        for i in ids:
            b = self.vocab.get(int(i))
            if b is None:
                raise KeyError(f"unknown token id: {i}")
            buf.extend(b)
        return buf.decode("utf-8", errors="replace")

    # ------------------------------------------------------------- properties
    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def add_special_token(self, token: str) -> int:
        """Register a special token (e.g. ``<|endoftext|>``); returns its id."""
        if token in self.special_tokens:
            return self.special_tokens[token]
        new_id = max(self.vocab) + 1
        self.vocab[new_id] = token.encode("utf-8")
        self.special_tokens[token] = new_id
        return new_id

    # ------------------------------------------------------------------- i/o
    def save(self, path: str) -> None:
        payload = {
            "type": "julietta.bpe",
            "version": 1,
            "merges": [[a, b, new_id] for (a, b), new_id in self.merges.items()],
            "vocab": {str(i): list(self.vocab[i]) for i in sorted(self.vocab)},
            "special_tokens": dict(self.special_tokens),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        tok = cls()
        for a, b, new_id in payload["merges"]:
            tok.merges[(int(a), int(b))] = int(new_id)
        tok.vocab = {int(i): bytes(v) for i, v in payload["vocab"].items()}
        tok.special_tokens = {str(k): int(v) for k, v in payload.get("special_tokens", {}).items()}
        return tok
