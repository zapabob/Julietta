# Julietta

**Train and run small language models from Python with a precompiled C++17 tensor engine, automatic differentiation and optional NVIDIA GPU acceleration.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![PyPI - Version](https://img.shields.io/pypi/v/julietta)](https://pypi.org/project/julietta/)
[![CI](https://github.com/zapabob/Julietta/actions/workflows/ci.yml/badge.svg)](https://github.com/zapabob/Julietta/actions/workflows/ci.yml)

## Install

```bash
python -m pip install -U julietta
```

Julietta uses NumPy and ships the compiled `julietta._core` extension in each wheel.
On the supported platforms below, you can start with just Python and pip.
To require prebuilt packages for the entire installation, add `--only-binary=:all:`.

```python
import julietta as jt

print(jt.__version__, jt.device())  # e.g. 0.2.0 cpu
x = jt.tensor([1.0, 2.0, 3.0], device=jt.device(), requires_grad=True)
loss = (x * x).sum()
loss.backward()
print(loss.item())       # 14.0
print(x.grad.tolist())   # [2.0, 4.0, 6.0]
```

### Prebuilt wheels

| Platform | Standard CPython | Backends |
|---|---|---|
| Windows x86-64 | 3.9–3.15 | CPU, CUDA |
| Linux x86-64, glibc 2.28+ | 3.9–3.15 | CPU, CUDA |
| Linux ARM64, glibc 2.28+ | 3.9–3.15 | CPU |
| macOS, Apple Silicon and Intel | 3.9–3.15 | CPU |

Windows and Linux x86-64 wheels statically link the CUDA 12.9 runtime.
CPU use requires no CUDA installation. GPU use requires an NVIDIA GPU with
compute capability 7.5 or higher and a compatible driver. The CUDA Toolkit
and a separate Python CUDA package are unnecessary for these wheels.

`jt.cuda_built` reports whether the extension includes CUDA kernels.
`jt.cuda_available()` checks device availability at runtime. Tensor constructors
default to CPU. Use `device=jt.device()` to select CUDA when available, or
`device="cpu"` to force CPU execution.

## Features

- **Tensor library** (`float32` compute, `int64` indices) on **CPU (OpenMP)** and **NVIDIA CUDA**
- **Reverse-mode autograd** — tape-based, `loss.backward()`, `jt.no_grad()`, broadcast-aware gradients
- **Ops**: matmul (batched, transposed), broadcast add/sub/mul/div/pow, exp/log/sqrt/tanh/neg, relu/sigmoid/gelu/silu, softmax, LayerNorm, RMSNorm, embedding, dropout, reductions (sum/mean/max/argmax), transpose/reshape/concat/slice, fused cross-entropy, MSE
- **Hand-written CUDA kernels** with a deterministic hash-based RNG (bit-comparable seeds across CPU/GPU)
- **`nn` modules**: `Linear`, `Embedding`, `LayerNorm`, `RMSNorm`, `Dropout`, `MultiHeadAttention`, `TransformerBlock`, and a pre-LN **GPT** decoder-only LM
- **Optimizers**: `AdamW` (decoupled weight decay) and `SGD` (+momentum), with cosine warmup schedule & global-norm grad clipping in `trainer`
- **Byte-level BPE tokenizer** (`julietta.tokenizer.BPETokenizer`) — trains on any UTF-8 corpus, lossless round-trip, JSON save/load
- **Trainer + checkpointing** (`.npz`) + temperature / top-k / top-p / greedy sampling
- **CPU fallback everywhere** — builds without CUDA, same API

## Building from source

```bash
git clone https://github.com/zapabob/Julietta
cd Julietta
python -m pip install .
```

Source builds need Python 3.9+ and a C++17 compiler. pip installs CMake,
Ninja and pybind11 in its build environment. CUDA is detected automatically.
Set `JULIETTA_DISABLE_CUDA=1` for CPU only or `JULIETTA_REQUIRE_CUDA=1` to
fail if CUDA compilation is unavailable. `JULIETTA_CUDA_ARCH` accepts a
semicolon-separated CMake architecture list. Run installed-package examples
outside the checkout to avoid importing the unbuilt source directory.

## Quick tour

### 1. Tensors + autograd

```python
import julietta as jt

a = jt.randn([4, 8], requires_grad=True)
b = jt.randn([8, 3])
loss = ((a @ b) ** 2).mean()
loss.backward()
print(a.grad.shape)        # (4, 8)

with jt.no_grad():
    print((a @ b).numpy()) # no graph recorded
```

### 2. Train a tiny GPT from scratch (CPU, no downloads)

```bash
python examples/train_toy.py --device cpu --iters 300
```

### 3. Char-level Shakespeare on your GPU

```bash
python examples/train_shakespeare.py --device cuda --iters 3000 --n-embd 256 --n-layer 6
python examples/generate.py --ckpt shakespeare.npz --data input.txt --prompt "JULIET:" --tokens 400
```

### 4. Tokenizer

```python
from julietta.tokenizer import BPETokenizer

tok = BPETokenizer()
tok.train(open("corpus.txt", encoding="utf-8").read(), vocab_size=512)
tok.save("tok.json")          # BPETokenizer.load("tok.json") to reload
ids = tok.encode("hello world")
assert tok.decode(ids) == "hello world"
```

### 5. Low-level model surgery

```python
m = jt.nn.GPT(vocab_size=100, n_embd=64, n_head=4, n_layer=2, block_size=32)
for p in m.parameters():      # plain leaf tensors — optimize them yourself
    ...
logits = m(x)                 # (B, T, V) float32 tensor
loss = jt.cross_entropy(logits.reshape([B*T, V]), y.reshape([B*T]))
```

## Architecture

```
julietta/
├── include/julietta/        # public C++ headers
│   ├── common.hpp           #   dtypes, devices, CUDA dispatch table
│   ├── tensor.hpp           #   Tensor: storage, shape, graph hooks
│   ├── autograd.hpp         #   tape, backward engine, no_grad/train guards
│   ├── ops.hpp              #   differentiable op declarations
│   ├── cpu_kernels.hpp      #   raw CPU kernels (OpenMP)
│   └── optim.hpp            #   SGD / AdamW
├── src/
│   ├── tensor.cpp ops.cpp autograd.cpp bindings.cpp
│   ├── cpu_kernels.cpp      # broadcast-aware CPU kernels
│   └── cuda/kernels.cu      # elementwise / bmm / norms / CE / RNG kernels
├── julietta/                # Python package
│   ├── __init__.py nn.py trainer.py tokenizer.py
├── examples/  tests/  .github/workflows/
```

**Data flow:** Python → pybind11 `_core` → `jt::ops` (autograd closure) → CPU kernel loop or `jt::g_cuda` dispatch → CUDA kernel.

The CUDA path is registered through a plain C function-pointer table (`CudaOps`), so the same host code compiles cleanly with or without CUDA, and a CPU-only build has zero device dependencies.

## Performance notes

- CPU elementwise/reduction kernels are OpenMP-parallel; matmul is a batched blocked loop.
- CUDA kernels: tiled shared-memory matmul, row-parallel softmax/norm/CE, per-thread hash RNG (no cuRAND dependency).
- For production-scale training you want cuBLAS-grade GEMM + flash attention — both are on the roadmap (see below). Julietta today is tuned for **≤ 10M-parameter models**, which train comfortably on a single consumer GPU (RTX 3080 / 5060 Ti class).

## Roadmap

- [ ] KV-cache incremental decoding (currently full re-forward per step)
- [ ] cuBLAS / cuBLASLt GEMM backend with custom-kernel fallback
- [ ] FlashAttention-style fused causal attention
- [ ] `float16` / `bfloat16` storage + tensor-core path
- [ ] Multi-GPU (data parallel), `cuda:1` device indexing
- [ ] `safetensors` checkpoint format, HuggingFace tokenizer import

## Tests

```bash
python -m pip install ".[test]"
python -I -m pytest tests/ -v  # CUDA tests auto-skip when no GPU
```

## License

Julietta source is available under the [MIT license](https://github.com/zapabob/Julietta/blob/main/LICENSE).
The NVIDIA runtime in CUDA wheels is subject to [NVIDIA's CUDA terms](https://docs.nvidia.com/cuda/archive/12.9.1/eula/index.html),
included as `julietta/LICENSE-CUDA.txt` in those wheels.
