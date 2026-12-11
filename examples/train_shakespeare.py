#!/usr/bin/env python3
"""Train a character-level GPT on tiny Shakespeare (downloads the corpus).

Usage:  python examples/train_shakespeare.py [--device cuda] [--iters 3000]
                                        [--n-embd 256] [--n-layer 6] [--n-head 6]
"""

import argparse
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

import julietta as jt  # noqa: E402
from julietta import nn, trainer  # noqa: E402

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=jt.device())
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--n-embd", type=int, default=256)
    ap.add_argument("--n-head", type=int, default=6)
    ap.add_argument("--n-layer", type=int, default=6)
    ap.add_argument("--block", type=int, default=128)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--data", default="input.txt")
    ap.add_argument("--ckpt", default="shakespeare.npz")
    args = ap.parse_args()
    jt.manual_seed(1337)

    if not os.path.exists(args.data):
        print(f"downloading {URL} -> {args.data}")
        urllib.request.urlretrieve(URL, args.data)
    text = open(args.data, encoding="utf-8").read()
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = np.asarray([stoi[c] for c in text], dtype=np.int64)
    train_data = data[: int(len(data) * 0.9)]
    val_data = data[int(len(data) * 0.9):]
    print(f"corpus {len(text):,} chars | vocab {len(chars)} | device {args.device}")

    model = nn.GPT(vocab_size=len(chars), n_embd=args.n_embd, n_head=args.n_head,
                   n_layer=args.n_layer, block_size=args.block, dropout=0.1)
    print(f"GPT params: {model.num_parameters():,}")

    tr = trainer.Trainer(model, block_size=args.block, device=args.device,
                         batch_size=args.batch, lr=args.lr, warmup=100,
                         eval_interval=200, eval_iters=20, log_every=50)
    tr.fit(list(train_data), max_iters=args.iters, val_data=list(val_data),
           ckpt_path=args.ckpt)

    prompt = "JULIET:"
    ids = [stoi[c] for c in prompt]
    out = trainer.generate(model, ids, 400, temperature=0.8, top_k=40, seed=1)
    print("\n--- sample ---")
    print(prompt + "".join(chars[i] for i in out[len(ids):]))


if __name__ == "__main__":
    main()
