"""Byte-level BPE tokenizer tests."""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from julietta.tokenizer import BPETokenizer


def test_byte_roundtrip_no_training():
    tok = BPETokenizer()
    s = "hello, 世界! \n\t emojis 🚀"
    assert tok.decode(tok.encode(s)) == s
    assert tok.vocab_size == 256


def test_train_compresses_and_roundtrips():
    tok = BPETokenizer()
    text = "the cat sat on the mat. " * 20
    tok.train(text, vocab_size=300)
    # vocab grows past the raw 256 bytes but is capped by how rich the
    # corpus is: a repetitive corpus collapses to <2 tokens before 44 merges
    assert 256 < tok.vocab_size <= 300
    ids = tok.encode(text)
    assert tok.decode(ids) == text
    # compression: trained vocab must be more compact than raw bytes
    assert len(ids) < len(text.encode("utf-8"))
    # unseen text still round-trips
    unseen = "a totally unseen sentence!"
    assert tok.decode(tok.encode(unseen)) == unseen


def test_save_load(tmp_path):
    tok = BPETokenizer()
    tok.train("abab" * 50, vocab_size=260)
    p = tmp_path / "tok.json"
    tok.save(str(p))
    tok2 = BPETokenizer.load(str(p))
    assert tok2.vocab_size == tok.vocab_size
    s = "ababab"
    assert tok2.decode(tok2.encode(s)) == s
    assert tok2.encode(s) == tok.encode(s)


def test_special_tokens():
    tok = BPETokenizer()
    tok.train("x" * 100, vocab_size=256)
    eid = tok.add_special_token("<|endoftext|>")
    assert eid == tok.vocab_size - 1
    assert tok.add_special_token("<|endoftext|>") == eid  # idempotent
