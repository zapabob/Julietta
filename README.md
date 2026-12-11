# Julietta

**A compact LLM training & inference engine written in C++ and CUDA, driven from Python — a lightweight alternative to PyTorch / JAX for small-scale language-model work.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![PyPI - Version](https://img.shields.io/pypi/v/julietta)](https://pypi.org/project/julietta/)
![CUDA](https://img.shields.io/badge/CUDA-11.0%2B%20%7C%2013.x-76B900?logo=nvidia)

Julietta packs a **tensor core with reverse-mode autograd**, **hand-written CUDA kernels**, a **GPT-style transformer**, **AdamW / SGD**, a **byte-level BPE tokenizer** and an **opinionated trainer** into a single small native extension with a clean Python surface. No PyTorch, no JAX, no TensorFlow — the heavy lifting happens in C++ and CUDA; Python is only the steering wheel.

```python
import julietta as jt
from julietta import nn, trainer

model = nn.GPT(vocab_size=65, n_embd=128, n_head=4, n_layer=4, block_size=128)
tr = trainer.Trainer(model, block_size=128, device=jt.device())   # "cuda" if available
tr.fit(train_ids, max_iters=3000, val_data=val_ids)
text = trainer.generate_text(model, tokenizer, "JULIET:", 200, top_k=40)
```

---

## Why Julietta?

| | Julietta | PyTorch | JAX |
|---|---|---|---|
| Install size | **< 5 MB** (CPU) / ~10 MB (CUDA) | ~800 MB+ | ~100 MB+ (with deps) |
| Core language | **C++17 / CUDA** | C++/Python | C++/Python |
| Autograd | tape-based reverse mode (C++) | yes | functional tracing |
| LLM trainer + BPE included | **yes, batteries-included** | no (torchtext/transformers) | no |
| GPU backend | native CUDA kernels | cuDNN/cuBLAS stack | XLA |
| Sweet spot | small/medium LLMs, education, embedding in other apps | everything | large-scale TPU/GPU |

Julietta is intentionally small and readable: every kernel, the autograd engine, the optimizer and the transformer are a few thousand lines of C++/CUDA you can actually read and modify.

## Features (v0.1)

- **Tensor library** (`float32` compute, `int64` indices) on **CPU (OpenMP)** and **NVIDIA CUDA**
- **Reverse-mode autograd** — tape-based, `loss.backward()`, `jt.no_grad()`, broadcast-aware gradients
- **Ops**: matmul (batched, transposed), broadcast add/sub/mul/div/pow, exp/log/sqrt/tanh/neg, relu/sigmoid/gelu/silu, softmax, LayerNorm, RMSNorm, embedding, dropout, reductions (sum/mean/max/argmax), transpose/reshape/concat/slice, fused cross-entropy, MSE
- **Hand-written CUDA kernels** with a deterministic hash-based RNG (bit-comparable seeds across CPU/GPU)
- **`nn` modules**: `Linear`, `Embedding`, `LayerNorm`, `RMSNorm`, `Dropout`, `MultiHeadAttention`, `TransformerBlock`, and a pre-LN **GPT** decoder-only LM
- **Optimizers**: `AdamW` (decoupled weight decay) and `SGD` (+momentum), with cosine warmup schedule & global-norm grad clipping in `trainer`
- **Byte-level BPE tokenizer** (`julietta.tokenizer.BPETokenizer`) — trains on any UTF-8 corpus, lossless round-trip, JSON save/load
- **Trainer + checkpointing** (`.npz`) + temperature / top-k / top-p / greedy sampling
- **CPU fallback everywhere** — builds without CUDA, same API

## Install

### From PyPI (Windows wheel, CUDA-ready)

```bash
pip install julietta
```

The wheel ships the native extension. CUDA is used automatically when a CUDA device + driver is present; otherwise Julietta runs on CPU.

> **Note:** the CUDA build links against the CUDA runtime **dynamically**. If you have an NVIDIA GPU but no CUDA toolkit on `PATH`, install the runtime wheel extra: `pip install "julietta[cuda]"` (adds `nvidia-cuda-runtime` packages), or install [CUDA Toolkit](https://developer.nvidia.com/cuda-toolkit).

### From source

```bash
git clone https://github.com/zapabob/Julietta
cd Julietta
pip install .          # builds C++ (+CUDA if nvcc found) and installs
# CPU-only build:
JULIETTA_DISABLE_CUDA=1 pip install .
```

Requirements: Python ≥ 3.9, CMake ≥ 3.24, a C++17 compiler (MSVC 2022 / gcc / clang), and for the GPU path the NVIDIA CUDA Toolkit (11.0+; tested with 13.3).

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

```python
python examples/train_toy.py --device cpu --iters 300
```

### 3. Char-level Shakespeare on your GPU

```python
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
- [ ] Linux + macOS wheels via CI, sdist-only fallback improvements
- [ ] `safetensors` checkpoint format, HuggingFace tokenizer import

## Tests

```bash
pip install -e .[test]
pytest tests/ -v          # CUDA tests auto-skip when no GPU
```

## License

MIT — see [LICENSE](LICENSE).
