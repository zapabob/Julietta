#!/usr/bin/env python3
"""Generate text from a saved Julietta checkpoint.

Usage:  python examples/generate.py --ckpt shakespeare.npz \
            --vocab-chars "abc..." --prompt "JULIET:" --tokens 300

(For checkpoints saved by train_shakespeare.py the vocab can be recovered from
the data file with --data input.txt.)
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import julietta as jt  # noqa: E402
from julietta import trainer  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True,
                    help="text file used for training; rebuilds the char vocab")
    ap.add_argument("--prompt", default="JULIET:")
    ap.add_argument("--tokens", type=int, default=300)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    text = open(args.data, encoding="utf-8").read()
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}

    model = trainer.load_checkpoint(args.ckpt)
    ids = [stoi[c] for c in args.prompt]
    out = trainer.generate(model, ids, args.tokens, temperature=args.temperature,
                           top_k=args.top_k, seed=args.seed)
    print(args.prompt + "".join(chars[i] for i in out[len(ids):]))


if __name__ == "__main__":
    main()
