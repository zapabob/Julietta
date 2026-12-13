"""Check the installed binary and the public quick start on every wheel."""

import os
from importlib.machinery import EXTENSION_SUFFIXES
from importlib.metadata import version

import julietta as jt


def test_native_package() -> None:
    assert jt._core.__file__.endswith(tuple(EXTENSION_SUFFIXES))
    assert jt.__version__ == jt._core.__version__ == version("julietta")
    assert isinstance(jt.cuda_built, bool)
    if os.environ.get("JULIETTA_REQUIRE_CUDA") == "1":
        assert jt.cuda_built
    if os.environ.get("JULIETTA_DISABLE_CUDA") == "1":
        assert not jt.cuda_built
    if not jt.cuda_built:
        assert not jt.cuda_available()
    assert jt.device() == ("cuda" if jt.cuda_available() else "cpu")


def test_quick_start() -> None:
    x = jt.tensor([1.0, 2.0, 3.0], device=jt.device(), requires_grad=True)
    loss = (x * x).sum()
    loss.backward()
    assert loss.item() == 14.0
    assert x.grad.tolist() == [2.0, 4.0, 6.0]
