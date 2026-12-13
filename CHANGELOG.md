# Changelog

## 0.2.0 (2026-12-13)

- Prebuilt native wheels for CPython 3.9–3.15 on Windows x64, Linux x64 and
  ARM64, and macOS Intel and Apple Silicon.
- Windows and Linux x64 wheels include the CUDA runtime and support CPU-only
  hosts. Use `julietta.cuda_built` to check the build and `cuda_available()`
  to check the device.
- Release builds require the requested backend, test each installed wheel and
  check the complete set of artifacts before publishing to PyPI.

## 0.1.0 (2026-12-12)

Initial public release.

### Added
- C++17 tensor core with contiguous `float32` / `int64` tensors and tape-based
  reverse-mode autograd (`backward`, `no_grad`, broadcast-aware gradients).
- CPU (OpenMP) and CUDA backends behind a single op API; CPU-only builds are
  supported via `JULIETTA_DISABLE_CUDA=1`.
- Hand-written CUDA kernels: broadcast elementwise, tiled batched matmul,
  softmax, LayerNorm / RMSNorm (+ backward), embedding (+ scatter backward),
  fused cross-entropy, reductions, strided gather/scatter, deterministic
  hash-based RNG for randn / rand / dropout.
- Python API `julietta`: tensors with PyTorch-style dunders, `nn` modules
  (`Linear`, `Embedding`, `LayerNorm`, `RMSNorm`, `Dropout`,
  `MultiHeadAttention`, `TransformerBlock`, `GPT`), `AdamW` / `SGD`
  optimizers, cosine-warmup LR schedule, gradient clipping, `.npz`
  checkpointing, temperature / top-k / top-p sampling.
- Byte-level BPE tokenizer with training, lossless encode/decode and JSON
  persistence.
- Examples: synthetic-pattern smoke trainer, tiny-Shakespeare char-LM,
  checkpoint-based generation.
- Test suite: NumPy-referenced numerics, finite-difference gradcheck,
  end-to-end tiny-GPT convergence, CUDA-vs-CPU parity (auto-skip).
- GitHub Actions CI (CPU tests on Ubuntu, CUDA build on Windows).
