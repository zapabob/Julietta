"""Julietta: a compact PyTorch-style tensor + autograd library in C++/CUDA.

Example
-------
>>> import julietta as jt
>>> a = jt.randn([4, 8], requires_grad=True)
>>> b = jt.randn([8, 3])
>>> loss = ((a @ b) ** 2).mean()
>>> loss.backward()
>>> a.grad.shape
(4, 8)
"""

from contextlib import contextmanager

import julietta._core as _core
from julietta._core import (  # noqa: F401
    AdamW,
    SGD,
    Tensor,
    add,
    add_scalar,
    argmax,
    arange,
    concat,
    cross_entropy,
    cuda_available,
    cuda_device_count,
    cuda_device_name,
    div,
    div_scalar,
    dropout,
    embedding,
    exp,
    from_numpy,
    full,
    gelu,
    is_grad_enabled,
    is_training,
    layernorm,
    linear,
    log,
    manual_seed,
    matmul,
    max,
    mean,
    mse_loss,
    mul,
    mul_scalar,
    neg,
    ones,
    pow,
    pow_scalar,
    rand,
    randn,
    relu,
    reshape,
    rmsnorm,
    rsub_scalar,
    set_grad_enabled,
    set_training,
    sigmoid,
    silu,
    slice,
    softmax,
    sqrt,
    sub,
    sub_scalar,
    sum,
    synchronize,
    tanh,
    tensor,
    transpose,
    zeros,
)

try:  # optional high-level API
    from julietta import nn  # noqa: F401
except ImportError:  # pragma: no cover
    pass

__version__ = "0.1.0"


@contextmanager
def no_grad():
    """Disable autograd recording inside the block (saves memory and time)."""
    prev = _core.is_grad_enabled()
    _core.set_grad_enabled(False)
    try:
        yield
    finally:
        _core.set_grad_enabled(prev)


@contextmanager
def enable_grad():
    """Force autograd recording inside the block."""
    prev = _core.is_grad_enabled()
    _core.set_grad_enabled(True)
    try:
        yield
    finally:
        _core.set_grad_enabled(prev)


def device(default="cpu"):
    """Return the fastest available device ('cuda' if usable, else default)."""
    return "cuda" if _core.cuda_available() else default
