"""CUDA-vs-CPU parity tests. Skipped automatically when no CUDA is available."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import julietta as jt
from julietta import trainer as tr_mod

pytestmark = pytest.mark.skipif(not jt.cuda_available(), reason="no CUDA device")


def _randn(shape, seed):
    rng = np.random.default_rng(seed)
    return rng.standard_normal(shape).astype(np.float32)


def _cuda_param(a):
    """Same values on CUDA, flagged as a parameter (requires_grad)."""
    t = jt.from_numpy(a, device="cuda", requires_grad=True)
    return t


def test_matmul_parity():
    A = _randn((64, 32), 0)
    B = _randn((32, 48), 1)
    cpu = jt.matmul(jt.from_numpy(A), jt.from_numpy(B)).numpy()
    gpu = jt.matmul(jt.from_numpy(A, device="cuda"),
                    jt.from_numpy(B, device="cuda")).cpu().numpy()
    assert np.allclose(cpu, gpu, rtol=1e-3, atol=1e-3)


def test_attention_and_norms_parity_via_gpt_logits():
    jt.manual_seed(2)
    ids_np = np.random.randint(0, 20, size=(2, 16)).astype(np.int64)
    model_cpu = jt.nn.GPT(vocab_size=20, n_embd=32, n_head=4, n_layer=2,
                          block_size=16)
    x_cpu = jt.from_numpy(ids_np)
    ref = model_cpu(x_cpu).numpy()

    # same weights, CUDA device
    w = [p.numpy() for p in model_cpu.parameters()]
    model_gpu = jt.nn.GPT(vocab_size=20, n_embd=32, n_head=4, n_layer=2,
                          block_size=16)
    _swap_params(model_gpu, [_cuda_param(a) for a in w])
    got = model_gpu(jt.from_numpy(ids_np, device="cuda")).cpu().numpy()
    assert np.allclose(ref, got, rtol=1e-2, atol=1e-2)


def _swap_params(module, loaded):
    it = iter(loaded)

    def replace(obj):
        if isinstance(obj, jt.Tensor):
            if obj.requires_grad:
                return next(it)
            return obj
        if isinstance(obj, jt.nn.Module):
            for k, v in list(vars(obj).items()):
                new = replace(v)
                if new is not v:
                    setattr(obj, k, new)
            return obj
        if isinstance(obj, list):
            return [replace(v) for v in obj]
        if isinstance(obj, tuple):
            return tuple(replace(v) for v in obj)
        if isinstance(obj, dict):
            return {k: replace(v) for k, v in obj.items()}
        return obj

    replace(module)


def test_training_step_parity():
    jt.manual_seed(5)
    ids = list(np.random.randint(0, 15, size=128))
    model_c = jt.nn.GPT(vocab_size=15, n_embd=24, n_head=3, n_layer=2,
                        block_size=16)
    model_g = jt.nn.GPT(vocab_size=15, n_embd=24, n_head=3, n_layer=2,
                        block_size=16)
    w = [p.numpy() for p in model_c.parameters()]
    _swap_params(model_g, [_cuda_param(a) for a in w])

    from julietta import trainer as tr_mod
    tc = tr_mod.Trainer(model_c, block_size=16, device="cpu", batch_size=4,
                        lr=1e-3, seed=5)
    tg = tr_mod.Trainer(model_g, block_size=16, device="cuda", batch_size=4,
                        lr=1e-3, seed=5)
    for _ in range(3):
        lc_val = tc.train_step(ids)
        lg_val = tg.train_step(ids)
    assert abs(lc_val - lg_val) < 5e-2
    assert abs(lg_val - tg.history[-1]["loss"]) < 1e-9


def test_generation_smoke_gpu():
    jt.manual_seed(9)
    model = jt.nn.GPT(vocab_size=6, n_embd=16, n_head=2, n_layer=2,
                      block_size=8)
    w = [p for p in model.parameters()]
    model_gpu = jt.nn.GPT(vocab_size=6, n_embd=16, n_head=2, n_layer=2,
                          block_size=8)
    _swap_params(model_gpu, [jt.from_numpy(p.numpy(), device="cuda") for p in w])
    out = tr_mod.generate(model_gpu, [0, 1, 2], 5, greedy=True)
    assert len(out) == 8
    assert all(0 <= i < 6 for i in out)
