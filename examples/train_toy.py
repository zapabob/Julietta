#!/usr/bin/env python3
"""Train a tiny GPT on a synthetic repeated-pattern corpus.

Runs anywhere (CPU or CUDA) with no downloads -- a smoke test for the full
training pipeline: tokenizer, batching, autograd, AdamW, generation.

Usage:  python examples/train_toy.py [--device cpu|cuda] [--iters N]
"""

import argparse
import os
import sys

# allow running from a repo checkout without installing
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import julietta as jt  # noqa: E402
from julietta import nn, trainer  # noqa: E402
from julietta.tokenizer import BPETokenizer  # noqa: E402

PATTERN = (
    "the quick brown fox jumps over the lazy dog. "
    "julietta is a small language-model engine written in c++ and cuda. "
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=jt.device())
    ap.add_argument("--iters", type=int, default=300)
    args = ap.parse_args()
    jt.manual_seed(7)

    text = PATTERN * 40
    tok = BPETokenizer()
    tok.train(text, vocab_size=300)
    ids = tok.encode(text)
    print(f"corpus: {len(text)} chars -> {len(ids)} tokens, vocab {tok.vocab_size}")

    block = 64
    model = nn.GPT(vocab_size=tok.vocab_size, n_embd=96, n_head=3, n_layer=3,
                   block_size=block, dropout=0.0)
    print(f"GPT params: {model.num_parameters():,} | device: {args.device}")

    tr = trainer.Trainer(model, block_size=block, device=args.device,
                         batch_size=8, lr=1e-3, warmup=30, eval_interval=100,
                         eval_iters=10, log_every=50)
    tr.fit(ids, max_iters=args.iters)

    prompt_ids = tok.encode("the quick brown")
    out = trainer.generate(model, prompt_ids, 40, temperature=0.8, top_k=20,
                           seed=0)
    print("\nsample:", repr(tok.decode(out)))


if __name__ == "__main__":
    main()
