"""Training utilities for Julietta: batching, LR schedule, gradient clipping,
checkpointing and text generation with a ``julietta.nn.GPT`` model.

Example
-------
>>> import julietta as jt
>>> from julietta import nn, trainer
>>> model = nn.GPT(vocab_size=65, n_embd=128, n_head=4, n_layer=4, block_size=128)
>>> tr = trainer.Trainer(model, block_size=128, device=jt.device())
>>> tr.fit(data_ids, max_iters=2000)          # data_ids: list[int]
>>> trainer.generate(model, prompt_ids, 200)  # sample ids
"""

from __future__ import annotations

import json
import math
import random
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import julietta as jt
import julietta._core as _core
from julietta import nn


# --------------------------------------------------------------------------- #
# data helpers
# --------------------------------------------------------------------------- #
def get_batch(data: Sequence[int], batch_size: int, block_size: int, device: str,
              rng: Optional[random.Random] = None) -> Tuple[jt.Tensor, jt.Tensor]:
    """Sample a random (inputs, targets) batch of windows from a flat id list."""
    rng = rng or random
    if len(data) <= block_size + 1:
        raise ValueError("data too short for block_size")
    xs, ys = [], []
    for _ in range(batch_size):
        i = rng.randint(0, len(data) - block_size - 1)
        xs.append(data[i:i + block_size])
        ys.append(data[i + 1:i + 1 + block_size])
    x = jt.from_numpy(np.asarray(xs, dtype=np.int64), device=device)
    y = jt.from_numpy(np.asarray(ys, dtype=np.int64), device=device)
    return x, y


def train_val_split(data: Sequence[int], val_frac: float = 0.1,
                    seed: int = 1337) -> Tuple[List[int], List[int]]:
    """Deterministically split a flat id sequence into (train, val) parts."""
    data = list(data)
    rng = random.Random(seed)
    rng.shuffle(data)
    n_val = max(1, int(len(data) * val_frac))
    return data[n_val:], data[:n_val]


# --------------------------------------------------------------------------- #
# LR schedule + gradient clipping
# --------------------------------------------------------------------------- #
def lr_at(step: int, *, max_iters: int, warmup: int, peak: float,
          min_frac: float = 0.1) -> float:
    """Cosine decay with linear warmup."""
    if step < warmup:
        return peak * (step + 1) / max(1, warmup)
    t = min(1.0, (step - warmup) / max(1, max_iters - warmup))
    return peak * (min_frac + (1 - min_frac) * 0.5 * (1.0 + math.cos(math.pi * t)))


def clip_grad_norm_(params: Sequence[jt.Tensor], max_norm: float) -> float:
    """Global-norm gradient clipping (in place). Returns the pre-clip norm."""
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return 0.0
    total = None
    for g in grads:
        s = (g * g).sum()
        total = s if total is None else total + s
    norm = math.sqrt(float(total.item()))
    if max_norm > 0 and norm > max_norm:
        scale = max_norm / norm
        for p in params:
            if p.grad is not None:
                p.grad = jt.mul_scalar(p.grad, scale)
    return norm


# --------------------------------------------------------------------------- #
# Trainer
# --------------------------------------------------------------------------- #
class Trainer:
    """Opinionated next-token-prediction trainer for ``nn.GPT`` models."""

    def __init__(self, model, block_size: int, device: str = "cpu", *,
                 batch_size: int = 8, lr: float = 3e-4, warmup: int = 100,
                 weight_decay: float = 0.01, grad_clip: float = 1.0,
                 eval_interval: int = 200, eval_iters: int = 20,
                 log_every: int = 50, seed: int = 1337,
                 betas: Tuple[float, float] = (0.9, 0.999),
                 opt: Optional[jt.Optimizer] = None):
        self.model = model
        self.block_size = block_size
        self.device = device
        if device != "cpu":
            # place parameters/buffers on the training device (no-op if there)
            self.model.to(device)
        self.batch_size = batch_size
        self.lr = lr
        self.warmup = warmup
        self.grad_clip = grad_clip
        self.eval_interval = eval_interval
        self.eval_iters = eval_iters
        self.log_every = log_every
        self.params = model.parameters()
        self.opt = opt or jt.AdamW(self.params, lr=lr, betas=betas,
                                   weight_decay=weight_decay)
        self.rng = random.Random(seed)
        self.step_num = 0
        self.history: List[Dict] = []
        self._schedule_max = None  # set by fit()

    # -- internals ---------------------------------------------------------- #
    def _loss(self, x: jt.Tensor, y: jt.Tensor) -> jt.Tensor:
        logits = self.model(x)
        B, T, V = (int(s) for s in logits.shape)
        return _core.cross_entropy(logits.reshape([B * T, V]), y.reshape([B * T]))

    @jt.no_grad()
    def _estimate(self, data: Sequence[int]) -> float:
        was_training = self.model.training
        self.model.eval()
        losses = []
        for _ in range(self.eval_iters):
            x, y = get_batch(data, self.batch_size, self.block_size, self.device,
                             self.rng)
            losses.append(float(self._loss(x, y).item()))
        if was_training:
            self.model.train()
        return sum(losses) / len(losses)

    def _current_lr(self) -> float:
        max_iters = self._schedule_max or max(1, self.step_num + 1)
        return lr_at(self.step_num, max_iters=max_iters, warmup=self.warmup,
                     peak=self.lr)

    # -- public ------------------------------------------------------------- #
    def train_step(self, data: Sequence[int]) -> float:
        """One optimization step on random windows from ``data``; returns loss."""
        self.model.train()
        lr = self._current_lr()
        if hasattr(self.opt, "lr"):
            self.opt.lr = lr
        x, y = get_batch(data, self.batch_size, self.block_size, self.device,
                         self.rng)
        loss = self._loss(x, y)
        for p in self.params:
            p.zero_grad()
        loss.backward()
        if self.grad_clip > 0:
            clip_grad_norm_(self.params, self.grad_clip)
        self.opt.step()
        self.step_num += 1
        loss_val = float(loss.item())
        self.history.append({"step": self.step_num, "loss": loss_val})
        return loss_val

    def fit(self, train_data: Sequence[int], *, max_iters: int = 1000,
            val_data: Optional[Sequence[int]] = None,
            ckpt_path: Optional[str] = None) -> Dict:
        """Run the full training loop; returns {"history", "elapsed"}."""
        self._schedule_max = max_iters
        t0 = time.time()
        for it in range(max_iters):
            loss = self.train_step(train_data)
            rec = self.history[-1]  # appended by train_step()
            if val_data is not None and (it + 1) % self.eval_interval == 0:
                rec["val_loss"] = self._estimate(val_data)
            if (it + 1) % self.log_every == 0 or it == max_iters - 1:
                msg = f"step {self.step_num:5d} | loss {loss:.4f}"
                if "val_loss" in rec:
                    msg += f" | val_loss {rec['val_loss']:.4f}"
                msg += f" | {time.time() - t0:6.1f}s"
                print(msg, flush=True)
            self.history.append(rec)
            if ckpt_path and (it + 1) % max(1, self.eval_interval) == 0:
                save_checkpoint(ckpt_path, self.model)
        if ckpt_path:
            save_checkpoint(ckpt_path, self.model)
        return {"history": self.history, "elapsed": time.time() - t0}


# --------------------------------------------------------------------------- #
# checkpointing
# --------------------------------------------------------------------------- #
_CONFIG_KEY = "__config__"


def save_checkpoint(path: str, model, *, extra: Optional[Dict] = None) -> str:
    """Save model parameters + config to ``path`` (.npz). Returns the path."""
    path = path if path.endswith(".npz") else path + ".npz"
    cfg: Dict = {
        "vocab_size": int(model.vocab_size),
        "n_embd": int(model.n_embd),
        "n_head": int(model.n_head),
        "n_layer": int(model.n_layer),
        "block_size": int(model.block_size),
        "dropout": float(model.dropout),
    }
    if extra:
        cfg["extra"] = extra
    arrays = {f"param_{i}": p.numpy() for i, p in enumerate(model.parameters())}
    np.savez(path, **{_CONFIG_KEY: np.array(json.dumps(cfg))}, **arrays)
    return path


def load_checkpoint(path: str, device: str = "cpu"):
    """Rebuild a GPT from a checkpoint and load its parameters (returns model)."""
    path = path if path.endswith(".npz") else path + ".npz"
    data = np.load(path, allow_pickle=False)
    cfg = json.loads(str(data[_CONFIG_KEY]))
    model = nn.GPT(
        vocab_size=cfg["vocab_size"], n_embd=cfg["n_embd"], n_head=cfg["n_head"],
        n_layer=cfg["n_layer"], block_size=cfg["block_size"],
        dropout=cfg.get("dropout", 0.0),
    )
    _load_arrays_into(model, data, device)
    model.eval()
    return model


def _load_arrays_into(module, data, device: str) -> None:
    """Walk a module tree, replacing leaf parameters with checkpoint arrays."""
    counter = {"i": 0}

    def replace(obj):
        if isinstance(obj, jt.Tensor):
            if not obj.requires_grad:
                return obj
            i = counter["i"]
            key = f"param_{i}"
            if key not in data:
                raise RuntimeError(f"checkpoint is missing {key}")
            arr = np.ascontiguousarray(data[key], dtype=np.float32)
            if tuple(arr.shape) != tuple(int(s) for s in obj.shape):
                raise RuntimeError(f"shape mismatch for {key}: ckpt {arr.shape} "
                                   f"vs model {tuple(int(s) for s in obj.shape)}")
            counter["i"] += 1
            new = jt.from_numpy(arr, device=device)
            new.requires_grad = True
            return new
        if isinstance(obj, nn.Module):
            for k, v in list(vars(obj).items()):
                new = replace(v)
                if new is not v:
                    setattr(obj, k, new)
            return obj
        if isinstance(obj, list):
            out = [replace(v) for v in obj]
            return out if any(a is not b for a, b in zip(out, obj)) else obj
        if isinstance(obj, tuple):
            out = tuple(replace(v) for v in obj)
            return out if any(a is not b for a, b in zip(out, obj)) else obj
        if isinstance(obj, dict):
            out = {k: replace(v) for k, v in obj.items()}
            return out if out is not obj else obj
        return obj

    replace(module)


# --------------------------------------------------------------------------- #
# generation
# --------------------------------------------------------------------------- #
def _device_of(model) -> str:
    try:
        dev = model.tok_emb.weight.device
        return "cuda" if "cuda" in str(dev) else "cpu"
    except Exception:  # pragma: no cover
        return "cpu"


def _sample(row: np.ndarray, temperature: float, top_k: Optional[int],
            top_p: Optional[float], greedy: bool, rng: np.random.Generator) -> int:
    row = np.asarray(row, dtype=np.float64)
    if greedy or temperature <= 0:
        return int(np.argmax(row))
    row = row / max(1e-8, temperature)
    if top_k is not None and top_k > 0 and top_k < row.size:
        kth = np.partition(row, -top_k)[-top_k]
        row = np.where(row < kth, -np.inf, row)
    row = row - row.max()
    probs = np.exp(row)
    probs = probs / probs.sum()
    if top_p is not None and 0.0 < top_p < 1.0:
        order = np.argsort(-probs)
        cum = np.cumsum(probs[order])
        cutoff = int(np.searchsorted(cum, top_p) + 1)
        keep = order[:cutoff]
        filtered = np.zeros_like(probs)
        filtered[keep] = probs[keep]
        probs = filtered / filtered.sum()
    return int(rng.choice(probs.size, p=probs))


@jt.no_grad()
def generate(model, idx: Sequence[int], max_new_tokens: int, *,
             temperature: float = 1.0, top_k: Optional[int] = None,
             top_p: Optional[float] = None, greedy: bool = False,
             seed: Optional[int] = None) -> List[int]:
    """Autoregressive sampling from a GPT model (full re-forward per step).

    Returns the full sequence (prompt + generated ids). NOTE: naive O(T)
    recompute generation; KV-cache fast path is on the roadmap.
    """
    rng = np.random.default_rng(seed)
    device = _device_of(model)
    block_size = int(model.block_size)
    ids = [int(i) for i in idx]
    if len(ids) == 0:
        raise ValueError("prompt ids must be non-empty")
    for _ in range(max_new_tokens):
        ctx = ids[-block_size:]
        x = jt.from_numpy(np.asarray([ctx], dtype=np.int64), device=device)
        arr = model(x).numpy()
        row = arr[0, -1, :]
        ids.append(_sample(row, temperature, top_k, top_p, greedy, rng))
    return ids


@jt.no_grad()
def generate_text(model, tokenizer, prompt: str, max_new_tokens: int, **kw) -> str:
    """High-level helper: tokenize a prompt, generate, decode."""
    ids = tokenizer.encode(prompt)
    out = generate(model, ids, max_new_tokens, **kw)
    return tokenizer.decode(out)
