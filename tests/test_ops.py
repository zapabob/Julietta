"""Core op numerics vs NumPy references + finite-difference gradcheck (CPU)."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import julietta as jt


def np_relu(x):
    return np.maximum(x, 0.0)


def np_gelu(x):
    u = 0.7978845608028654 * (x + 0.044715 * x ** 3)
    return 0.5 * x * (1 + np.tanh(u))


def np_layernorm(x, g, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    xhat = (x - mu) / np.sqrt(var + eps)
    return g * xhat + b


def np_rmsnorm(x, g, eps=1e-6):
    r = np.sqrt(np.mean(x * x, -1, keepdims=True) + eps)
    return x / r * g


def np_softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def np_ce(logits, targets):
    p = np_softmax(logits.astype(np.float64))
    n = logits.shape[0]
    return -np.mean(np.log(p[np.arange(n), targets] + 1e-30))


def close(a, b, tol=1e-4):
    a, b = np.asarray(a), np.asarray(b)
    return np.allclose(a, b, rtol=tol, atol=tol)


# ---------------------------------------------------------------- creation
def test_zeros_ones_full_randn_shapes():
    z = jt.zeros([2, 3])
    assert tuple(z.shape) == (2, 3) and np.all(z.numpy() == 0)
    o = jt.ones([4])
    assert np.all(o.numpy() == 1)
    f = jt.full([2, 2], 3.5)
    assert np.all(f.numpy() == 3.5)
    r = jt.randn([1000], mean=2.0, stdv=0.5)
    assert abs(r.numpy().mean() - 2.0) < 0.1
    assert abs(r.numpy().std() - 0.5) < 0.1


def test_manual_seed_deterministic():
    jt.manual_seed(42)
    a = jt.randn([16]).numpy()
    jt.manual_seed(42)
    b = jt.randn([16]).numpy()
    assert close(a, b, 0.0)


# ---------------------------------------------------------------- elementwise
def test_add_mul_broadcast_and_grad():
    a = jt.from_numpy(np.random.randn(3, 4).astype(np.float32))
    b = jt.from_numpy(np.random.randn(4).astype(np.float32))
    assert close(jt.add(a, b).numpy(), a.numpy() + b.numpy())
    assert close((a * b).numpy(), a.numpy() * b.numpy())

    a = jt.randn([3, 4], requires_grad=True)
    b = jt.randn([3, 4], requires_grad=True)
    c = a * b + a
    loss = (c * c).sum()
    loss.backward()
    x = a.numpy()
    y = b.numpy()
    # d/dx sum((x*y + x)^2) = 2(x*y+x)*(y+1)
    assert close(a.grad.numpy(), 2 * (x * y + x) * (y + 1), 1e-3)
    assert close(b.grad.numpy(), 2 * (x * y + x) * x, 1e-3)


def test_transpose_bmm_and_grad():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((2, 3, 4)).astype(np.float32)
    B = rng.standard_normal((2, 4, 5)).astype(np.float32)
    ta, tb = jt.from_numpy(A), jt.from_numpy(B)
    out = jt.matmul(ta, tb)
    assert close(out.numpy(), A @ B)

    # transposed second operand path
    out2 = jt.matmul(ta, jt.transpose(tb, -2, -1))
    assert close(out2.numpy(), A @ B)

    # gradient through transpose
    w = jt.from_numpy(rng.standard_normal((2, 5, 4)).astype(np.float32))
    w.requires_grad = True
    loss = (jt.matmul(ta, jt.transpose(w, -2, -1)) ** 2).sum()
    loss.backward()
    # d/dW (A @ W^T)^2 = 2 (A @ W^T) A
    grad_ref = 2 * np.einsum("bmk,bmo->bok", A, A @ w.numpy().transpose(0, 2, 1))
    assert close(w.grad.numpy(), grad_ref, 2e-3)


def test_softmax_layernorm_rmsnorm():
    x = np.random.randn(5, 8).astype(np.float32)
    g = np.random.rand(8).astype(np.float32) + 0.5
    b = np.random.randn(8).astype(np.float32)
    tx = jt.from_numpy(x)
    assert close(jt.softmax(tx, -1).numpy(), np_softmax(x))
    assert close(jt.layernorm(tx, jt.from_numpy(g), jt.from_numpy(b),
                              1e-5).numpy(), np_layernorm(x, g, b))
    assert close(jt.rmsnorm(tx, jt.from_numpy(g), 1e-6).numpy(), np_rmsnorm(x, g))


def test_activations():
    x = np.random.randn(64).astype(np.float32)
    t = jt.from_numpy(x)
    assert close(jt.relu(t).numpy(), np_relu(x))
    assert close(jt.gelu(t).numpy(), np_gelu(x), 2e-4)
    assert close(jt.sigmoid(t).numpy(), 1 / (1 + np.exp(-x)), 1e-5)


def test_softmax_xent_matches_reference_and_grad():
    rng = np.random.default_rng(3)
    logits = rng.standard_normal((6, 5)).astype(np.float32)
    targets = rng.integers(0, 5, size=6).astype(np.int64)
    tl = jt.from_numpy(logits)
    tl.requires_grad = True
    loss = jt.cross_entropy(tl, jt.from_numpy(targets))
    assert close(np.array([loss.item()]), np_ce(logits, targets), 2e-4)
    loss.backward()
    p = np_softmax(logits.astype(np.float64))
    d = p.copy()
    d[np.arange(6), targets] -= 1
    d /= 6
    assert close(tl.grad.numpy(), d, 2e-4)


def test_embedding_grad_accumulates():
    rng = np.random.default_rng(5)
    w = rng.standard_normal((10, 4)).astype(np.float32)
    idx = np.array([[1, 2, 1], [9, 1, 0]], dtype=np.int64)
    tw = jt.from_numpy(w)
    tw.requires_grad = True
    out = jt.embedding(jt.from_numpy(idx), tw)
    assert tuple(out.shape) == (2, 3, 4)
    assert close(out.numpy(), w[idx])
    loss = (out * out).sum()
    loss.backward()
    ref = np.zeros_like(w)
    for i in idx.ravel():
        ref[i] += 2 * w[i]
    assert close(tw.grad.numpy(), ref, 1e-4)


def test_concat_slice_reshape_roundtrip():
    rng = np.random.default_rng(11)
    a = rng.standard_normal((2, 3)).astype(np.float32)
    b = rng.standard_normal((2, 2)).astype(np.float32)
    c = jt.concat([jt.from_numpy(a), jt.from_numpy(b)], 1)
    assert tuple(c.shape) == (2, 5)
    assert close(c.numpy(), np.concatenate([a, b], 1))
    s = jt.slice(c, 1, 3, 2)
    assert close(s.numpy(), b)
    r = jt.reshape(c, [10])
    assert close(r.numpy(), np.concatenate([a, b], 1).ravel())


# ------------------------------------------------------------------ autograd
def _fd_grad(f, x, eps=1e-3):
    g = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    while not it.finished:
        i = it.multi_index
        old = x[i]
        x[i] = old + eps
        fp = f(x)
        x[i] = old - eps
        fm = f(x)
        x[i] = old
        g[i] = (fp - fm) / (2 * eps)
        it.iternext()
    return g


def test_finite_difference_gradcheck_mlp():
    rng = np.random.default_rng(17)
    W0 = rng.standard_normal((4, 4)).astype(np.float32)
    x0 = rng.standard_normal((4, 4)).astype(np.float32)
    targets = np.array([0, 1, 2, 3], dtype=np.int64)

    def f_np(x, W):
        h = np_gelu(x @ W)
        return float(np_ce(h @ W.T, targets))

    def f_jt():
        tx = jt.from_numpy(x0.copy())
        tx.requires_grad = True
        tw = jt.from_numpy(W0.copy())
        tw.requires_grad = True
        h = jt.gelu(jt.matmul(tx, tw))
        loss = jt.cross_entropy(jt.matmul(h, jt.transpose(tw, -2, -1)),
                                jt.from_numpy(targets))
        loss.backward()
        return loss.item(), tx.grad.numpy(), tw.grad.numpy()

    loss_jt, gx, gw = f_jt()
    assert close(np.array([loss_jt]), np.array([f_np(x0, W0)]), 1e-4)
    assert close(gx, _fd_grad(lambda x: f_np(x, W0), x0), 3e-2)
    assert close(gw, _fd_grad(lambda w: f_np(x0, w.astype(np.float32)), W0), 3e-2)
