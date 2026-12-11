"""End-to-end training tests: tiny GPT learns a repeated pattern; checkpoint
save/load round-trips; deterministic generation; optimizers behave."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import julietta as jt
from julietta import nn, trainer


PATTERN = "abcde" * 20
STOI = {c: i for i, c in enumerate("abcde")}


def _ids():
    return [STOI[c] for c in PATTERN]


def test_sgd_quadratic_step():
    x = jt.full([1], 3.0)
    x.requires_grad = True
    opt = jt.SGD([x], lr=0.5)
    for _ in range(50):
        loss = (x * x).sum()
        x.zero_grad()
        loss.backward()
        opt.step()
    assert abs(float(x.item())) < 1e-6


def test_adamw_quadratic_step():
    x = jt.full([1], 5.0)
    x.requires_grad = True
    opt = jt.AdamW([x], lr=0.1, weight_decay=0.0)
    for _ in range(200):
        loss = (x * x).sum()
        x.zero_grad()
        loss.backward()
        opt.step()
    assert abs(float(x.item())) < 1e-3


def test_clip_grad_norm():
    a = jt.ones([10], requires_grad=True)
    loss = (a * 100.0).sum()  # dL/da = 100 each -> norm = 100*sqrt(10)
    loss.backward()
    norm = trainer.clip_grad_norm_([a], max_norm=1.0)
    assert abs(norm - 100 * np.sqrt(10)) < 1e-2
    g = a.grad.numpy()
    assert abs(np.linalg.norm(g) - 1.0) < 1e-4


def test_dropout_train_scaling_eval_identity():
    jt.manual_seed(0)
    x = jt.ones([4, 100])
    d = nn.Dropout(0.5)
    out = d(x)
    vals = out.numpy()
    frac_zero = float(np.mean(vals == 0))
    assert 0.3 < frac_zero < 0.7          # ~50% dropped in train mode
    assert np.all((vals == 0) | (vals == 2.0))  # kept elements scaled by 1/(1-p)
    d.eval()
    out2 = d(x)
    assert np.all(out2.numpy() == 1.0)    # pure identity in eval mode


def test_tiny_gpt_learns_pattern():
    jt.manual_seed(0)
    ids = _ids()
    model = nn.GPT(vocab_size=5, n_embd=32, n_head=2, n_layer=2, block_size=16)
    tr = trainer.Trainer(model, block_size=16, device="cpu", batch_size=4,
                         lr=1e-2, warmup=5, eval_interval=1000, log_every=1000,
                         seed=0)
    first = tr.train_step(ids)
    for _ in range(120):
        last = tr.train_step(ids)
    assert last < first * 0.5, f"loss did not drop: {first:.3f} -> {last:.3f}"

    # greedy generation should reproduce the repeating pattern
    out = trainer.generate(model, ids[:8], 24, greedy=True)
    decoded = "".join("abcde"[i] for i in out)
    tail = decoded[8:]
    hits = sum(1 for i, c in enumerate(tail) if c == "abcde"[(i + 8) % 5])
    assert hits / len(tail) > 0.8, f"generation off: {decoded}"


def test_checkpoint_roundtrip(tmp_path):
    jt.manual_seed(1)
    model = nn.GPT(vocab_size=8, n_embd=16, n_head=2, n_layer=2, block_size=8)
    ids = [int(i) for i in np.random.randint(0, 8, 64)]
    path = str(tmp_path / "ck.npz")
    trainer.save_checkpoint(path, model)

    x = jt.from_numpy(np.asarray([ids[:8]], dtype=np.int64))
    ref = model(x).numpy()

    model2 = trainer.load_checkpoint(path)
    got = model2(x).numpy()
    assert close(ref, got, 1e-6)


def close(a, b, tol):
    return np.allclose(np.asarray(a), np.asarray(b), rtol=tol, atol=tol)


def test_no_grad_context():
    a = jt.randn([4, 4], requires_grad=True)
    with jt.no_grad():
        b = a * a
    assert not b.requires_grad
    c = a * a
    assert c.requires_grad


def test_grad_accumulation_two_losses():
    a = jt.ones([3], requires_grad=True)
    l1 = (a * 2.0).sum()
    l2 = (a * 5.0).sum()
    l1.backward()
    l2.backward()
    assert close(a.grad.numpy(), np.full(3, 7.0), 1e-5)


def test_gpt_loss_smoke():
    jt.manual_seed(3)
    model = nn.GPT(vocab_size=11, n_embd=16, n_head=2, n_layer=2, block_size=8)
    ids = [int(i) for i in np.random.randint(0, 11, 32)]
    tr = trainer.Trainer(model, block_size=8, device="cpu", batch_size=2,
                         lr=1e-3, log_every=1000, seed=3)
    l0 = tr.train_step(ids)
    assert np.isfinite(l0) and l0 > 0
