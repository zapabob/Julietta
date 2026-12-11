// Julietta - cpu_kernels.cpp : raw CPU compute kernels (OpenMP)
#include "julietta/cpu_kernels.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace jt {

namespace {

// stride of dim i for tensor `t` placed in nd-dim broadcast space:
// actual stride where size > 1, 0 where broadcast or out of range
void bcast_strides(const TensorPtr& t, size_t nd, std::vector<int64_t>& st) {
  st.assign(nd, 0);
  const int64_t tn = (int64_t)t->shape.size();
  for (int64_t i = (int64_t)nd - 1; i >= 0; --i) {
    int64_t j = i - ((int64_t)nd - tn);  // negative -> broadcast dim
    if (j >= 0 && t->shape[j] != 1) st[i] = t->strides[j];
  }
}

// generic broadcast elementwise kernel; parallel over first dim (or flat when 1D)
template <class F>
void broadcast_loop(const TensorPtr& a, const TensorPtr& b, const TensorPtr& out, F&& f) {
  const auto& s = out->shape;
  size_t nd = s.size();
  int64_t total = out->numel();
  const float* pa = a->fdata();
  const float* pb = b->fdata();
  float* po = out->fdata();
  std::vector<int64_t> as, bs;
  bcast_strides(a, nd, as);
  bcast_strides(b, nd, bs);
  const auto& ost = out->strides;

  if (a->shape == out->shape && b->shape == out->shape && a->is_contiguous() &&
      b->is_contiguous()) {
#pragma omp parallel for
    for (int64_t i = 0; i < total; ++i) po[i] = f(pa[i], pb[i]);
    return;
  }

  std::vector<int64_t> idx(nd, 0);
  auto run_row = [&](int64_t flat0, int64_t ia0, int64_t ib0, int64_t count) {
    int64_t flat = flat0, ia = ia0, ib = ib0;
    std::vector<int64_t> li = idx;
    for (int64_t k = 0; k < count; ++k) {
      po[flat] = f(pa[ia], pb[ib]);
      for (int64_t d = (int64_t)nd - 1; d >= 0; --d) {
        li[d]++;
        ia += as[d];
        ib += bs[d];
        if (li[d] < s[d]) break;
        li[d] = 0;
        ia -= as[d] * s[d];
        ib -= bs[d] * s[d];
      }
      ++flat;
    }
  };

  if (nd == 0) {
    run_row(0, 0, 0, 1);
    return;
  }
#pragma omp parallel for
  for (int64_t r = 0; r < s[0]; ++r) {
    std::vector<int64_t> li(nd, 0);
    li[0] = r;
    int64_t ia = as[0] * r, ib = bs[0] * r;
    int64_t flat = ost[0] * r;
    const float* pa_ = pa;
    const float* pb_ = pb;
    float* po_ = po;
    int64_t count = ost[0];
    (void)pa_; (void)pb_; (void)po_; (void)count;
    // inline loop over inner dims
    int64_t f_ = flat, ia_ = ia, ib_ = ib;
    for (int64_t k = 0; k < count; ++k) {
      po_[f_] = f(pa_[ia_], pb_[ib_]);
      for (int64_t d = (int64_t)nd - 1; d >= 1; --d) {
        li[d]++;
        ia_ += as[d];
        ib_ += bs[d];
        if (li[d] < s[d]) break;
        li[d] = 0;
        ia_ -= as[d] * s[d];
        ib_ -= bs[d] * s[d];
      }
      ++f_;
    }
  }
}

template <class F>
void unary_loop(const TensorPtr& a, const TensorPtr& out, F&& f) {
  int64_t n = out->numel();
  const float* pa = a->fdata();
  float* po = out->fdata();
  if (a->is_contiguous()) {
#pragma omp parallel for
    for (int64_t i = 0; i < n; ++i) po[i] = f(pa[i]);
  } else {
    // gather via strided read
    const auto& s = out->shape;
    size_t nd = s.size();
    const auto& ast = a->strides;
#pragma omp parallel for
    for (int64_t i = 0; i < n; ++i) {
      int64_t off = a->offset;
      int64_t rem = i;
      for (int64_t d = (int64_t)nd - 1; d >= 0; --d) {
        int64_t di = rem % s[d];
        rem /= s[d];
        off += di * ast[d];
      }
      po[i] = f(*reinterpret_cast<const float*>(reinterpret_cast<const char*>(a->storage->data) +
                                              off * 4));
    }
  }
}

}  // namespace

// ---------------------------------------------------------------------------
uint64_t jt_splitmix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

void cpu_hash_randn(float* p, int64_t n, uint64_t seed, float mean, float stdv) {
#pragma omp parallel for
  for (int64_t i = 0; i < n; ++i) {
    uint64_t z1 = jt_splitmix64(seed + (uint64_t)i * 2);
    uint64_t z2 = jt_splitmix64(seed + (uint64_t)i * 2 + 1);
    float u1 = jt_u01(z1);
    float u2 = jt_u01(z2);
    if (u1 < 1e-7f) u1 = 1e-7f;
    float r = std::sqrt(-2.f * std::log(u1));
    p[i] = mean + stdv * r * std::cos(6.283185307179586f * u2);
  }
}

void cpu_hash_rand(float* p, int64_t n, uint64_t seed, float lo, float hi) {
#pragma omp parallel for
  for (int64_t i = 0; i < n; ++i) {
    uint64_t z = jt_splitmix64(seed + (uint64_t)i);
    p[i] = lo + (hi - lo) * jt_u01(z);
  }
}

void cpu_dropout_mask(float* p, int64_t n, uint64_t seed, float pdrop) {
  float keep = 1.f / (1.f - pdrop);
#pragma omp parallel for
  for (int64_t i = 0; i < n; ++i) {
    uint64_t z = jt_splitmix64(seed + (uint64_t)i);
    p[i] = jt_u01(z) >= pdrop ? keep : 0.f;
  }
}

// ---------------------------------------------------------------------------
void cpu_badd(const TensorPtr& a, const TensorPtr& b, const TensorPtr& out) {
  broadcast_loop(a, b, out, [](float x, float y) { return x + y; });
}
void cpu_bsub(const TensorPtr& a, const TensorPtr& b, const TensorPtr& out) {
  broadcast_loop(a, b, out, [](float x, float y) { return x - y; });
}
void cpu_bmul(const TensorPtr& a, const TensorPtr& b, const TensorPtr& out) {
  broadcast_loop(a, b, out, [](float x, float y) { return x * y; });
}
void cpu_bdiv(const TensorPtr& a, const TensorPtr& b, const TensorPtr& out) {
  broadcast_loop(a, b, out, [](float x, float y) { return x / y; });
}
void cpu_bpow(const TensorPtr& a, const TensorPtr& b, const TensorPtr& out) {
  broadcast_loop(a, b, out, [](float x, float y) { return std::pow(x, y); });
}

void cpu_neg(const TensorPtr& a, const TensorPtr& out) {
  unary_loop(a, out, [](float x) { return -x; });
}
void cpu_exp(const TensorPtr& a, const TensorPtr& out) {
  unary_loop(a, out, [](float x) { return std::exp(x); });
}
void cpu_log(const TensorPtr& a, const TensorPtr& out) {
  unary_loop(a, out, [](float x) { return std::log(x); });
}
void cpu_sqrt(const TensorPtr& a, const TensorPtr& out) {
  unary_loop(a, out, [](float x) { return std::sqrt(x); });
}
void cpu_tanh(const TensorPtr& a, const TensorPtr& out) {
  unary_loop(a, out, [](float x) { return std::tanh(x); });
}
void cpu_relu(const TensorPtr& a, const TensorPtr& out) {
  unary_loop(a, out, [](float x) { return x > 0 ? x : 0.f; });
}
void cpu_relu_mask(const TensorPtr& a, const TensorPtr& out) {
  unary_loop(a, out, [](float x) { return x > 0 ? 1.f : 0.f; });
}
void cpu_sigmoid(const TensorPtr& a, const TensorPtr& out) {
  unary_loop(a, out, [](float x) { return 1.f / (1.f + std::exp(-x)); });
}
void cpu_gelu(const TensorPtr& a, const TensorPtr& out) {
  const float c = 0.7978845608028654f;  // sqrt(2/pi)
  unary_loop(a, out, [c](float x) {
    float u = c * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.f + std::tanh(u));
  });
}
void cpu_silu(const TensorPtr& a, const TensorPtr& out) {
  unary_loop(a, out, [](float x) { return x / (1.f + std::exp(-x)); });
}

// ---------------------------------------------------------------------------
void cpu_bmm(const TensorPtr& a, const TensorPtr& b, const TensorPtr& out) {
  const auto& a_sh = a->shape;
  const auto& b_sh = b->shape;
  const auto& o_sh = out->shape;
  int64_t M = o_sh[o_sh.size() - 2];
  int64_t K = a_sh[a_sh.size() - 1];
  int64_t N = o_sh[o_sh.size() - 1];
  size_t ndb = o_sh.size() - 2;
  int64_t nbatch = 1;
  for (size_t i = 0; i < ndb; ++i) nbatch *= o_sh[i];

  std::vector<int64_t> ast, bst;
  // batch strides right-aligned within the ndb batch space; 0 where the
  // operand is broadcast or has no batch dims (matches the CUDA pad() logic)
  auto batch_strides = [&](const TensorPtr& t, std::vector<int64_t>& st) {
    st.assign(ndb, 0);
    auto cst = contiguous_strides(t->shape);
    int64_t tn = (int64_t)t->shape.size() - 2;
    for (int64_t i = 0; i < tn; ++i) {
      int64_t j = i - ((int64_t)ndb - tn);
      if (j >= 0 && t->shape[i] != 1) st[j] = cst[i];
    }
  };
  batch_strides(a, ast);
  batch_strides(b, bst);
  const auto& ost = out->strides;  // contiguous; batch stride = ost[i]
  const float* A = a->fdata();
  const float* B = b->fdata();
  float* C = out->fdata();

  // decode a flat batch index against the OUTPUT batch dims; stride 0 handles
  // broadcast operands
  auto batch_of = [&](int64_t bi, const std::vector<int64_t>& st) {
    int64_t off = 0, rem = bi;
    for (int64_t d = (int64_t)ndb - 1; d >= 0; --d) {
      int64_t di = rem % o_sh[d];
      rem /= o_sh[d];
      off += di * st[d];
    }
    return off;
  };

#pragma omp parallel for
  for (int64_t bi = 0; bi < nbatch; ++bi) {
    int64_t a_off = batch_of(bi, ast);
    int64_t b_off = batch_of(bi, bst);
    int64_t c_off = batch_of(bi, ost);
    const float* A_ = A + a_off;
    const float* B_ = B + b_off;
    float* C_ = C + c_off;
    // C_ is (M,N) contiguous
    std::memset(C_, 0, sizeof(float) * (size_t)(M * N));
    for (int64_t i = 0; i < M; ++i) {
      const float* Arow = A_ + i * K;  // contiguous: row stride is K
      float* Crow = C_ + i * N;
      for (int64_t k = 0; k < K; ++k) {
        float av = Arow[k];
        if (av == 0.f) continue;
        const float* Brow = B_ + k * N;
        for (int64_t j = 0; j < N; ++j) Crow[j] += av * Brow[j];
      }
    }
  }
}

// ---------------------------------------------------------------------------
void cpu_softmax(int64_t rows, int64_t cols, const float* x, float* out) {
#pragma omp parallel for
  for (int64_t r = 0; r < rows; ++r) {
    const float* xr = x + r * cols;
    float* orow = out + r * cols;
    float m = xr[0];
    for (int64_t i = 1; i < cols; ++i) m = std::max(m, xr[i]);
    float s = 0.f;
    for (int64_t i = 0; i < cols; ++i) {
      float e = std::exp(xr[i] - m);
      orow[i] = e;
      s += e;
    }
    float inv = 1.f / s;
    for (int64_t i = 0; i < cols; ++i) orow[i] *= inv;
  }
}

void cpu_softmax_bwd(int64_t rows, int64_t cols, const float* s, const float* g, float* dx) {
#pragma omp parallel for
  for (int64_t r = 0; r < rows; ++r) {
    const float* sr = s + r * cols;
    const float* gr = g + r * cols;
    float* dxr = dx + r * cols;
    float dot = 0.f;
    for (int64_t i = 0; i < cols; ++i) dot += gr[i] * sr[i];
    for (int64_t i = 0; i < cols; ++i) dxr[i] = sr[i] * (gr[i] - dot);
  }
}

void cpu_layernorm(int64_t rows, int64_t cols, float eps, const float* x, const float* gamma,
                   const float* beta, float* out) {
#pragma omp parallel for
  for (int64_t r = 0; r < rows; ++r) {
    const float* xr = x + r * cols;
    float* orow = out + r * cols;
    float mean = 0.f;
    for (int64_t i = 0; i < cols; ++i) mean += xr[i];
    mean /= (float)cols;
    float var = 0.f;
    for (int64_t i = 0; i < cols; ++i) {
      float d = xr[i] - mean;
      var += d * d;
    }
    var /= (float)cols;
    float inv = 1.f / std::sqrt(var + eps);
    for (int64_t i = 0; i < cols; ++i)
      orow[i] = (xr[i] - mean) * inv * gamma[i] + beta[i];
  }
}

void cpu_layernorm_bwd(int64_t rows, int64_t cols, float eps, const float* x, const float* gamma,
                       const float* g, float* dx, float* dgamma, float* dbeta) {
#pragma omp parallel for
  for (int64_t r = 0; r < rows; ++r) {
    const float* xr = x + r * cols;
    const float* gr = g + r * cols;
    float* dxr = dx + r * cols;
    float mean = 0.f;
    for (int64_t i = 0; i < cols; ++i) mean += xr[i];
    mean /= (float)cols;
    float var = 0.f;
    for (int64_t i = 0; i < cols; ++i) {
      float d = xr[i] - mean;
      var += d * d;
    }
    var /= (float)cols;
    float inv = 1.f / std::sqrt(var + eps);
    // dxhat = g * gamma
    float sum_dxhat = 0.f, sum_dxhat_xhat = 0.f;
    static thread_local std::vector<float> xhat, dxhat;
    xhat.resize((size_t)cols);
    dxhat.resize((size_t)cols);
    for (int64_t i = 0; i < cols; ++i) {
      xhat[(size_t)i] = (xr[i] - mean) * inv;
      dxhat[(size_t)i] = gr[i] * gamma[i];
      sum_dxhat += dxhat[(size_t)i];
      sum_dxhat_xhat += dxhat[(size_t)i] * xhat[(size_t)i];
    }
    float im = 1.f / (float)cols;
    for (int64_t i = 0; i < cols; ++i) {
      dxr[i] = inv * (dxhat[(size_t)i] - sum_dxhat * im - xhat[(size_t)i] * sum_dxhat_xhat * im);
#pragma omp atomic
      dgamma[i] += gr[i] * xhat[(size_t)i];
#pragma omp atomic
      dbeta[i] += gr[i];
    }
  }
}

void cpu_rmsnorm(int64_t rows, int64_t cols, float eps, const float* x, const float* gamma,
                 float* out) {
#pragma omp parallel for
  for (int64_t r = 0; r < rows; ++r) {
    const float* xr = x + r * cols;
    float* orow = out + r * cols;
    float ss = 0.f;
    for (int64_t i = 0; i < cols; ++i) ss += xr[i] * xr[i];
    float inv = 1.f / std::sqrt(ss / (float)cols + eps);
    for (int64_t i = 0; i < cols; ++i) orow[i] = xr[i] * inv * gamma[i];
  }
}

void cpu_rmsnorm_bwd(int64_t rows, int64_t cols, float eps, const float* x, const float* gamma,
                     const float* g, float* dx, float* dgamma) {
#pragma omp parallel for
  for (int64_t r = 0; r < rows; ++r) {
    const float* xr = x + r * cols;
    const float* gr = g + r * cols;
    float* dxr = dx + r * cols;
    float ss = 0.f;
    for (int64_t i = 0; i < cols; ++i) ss += xr[i] * xr[i];
    float inv = 1.f / std::sqrt(ss / (float)cols + eps);
    float sum_dxhat_xhat = 0.f;
    static thread_local std::vector<float> xhat, dxhat;
    xhat.resize((size_t)cols);
    dxhat.resize((size_t)cols);
    for (int64_t i = 0; i < cols; ++i) {
      xhat[(size_t)i] = xr[i] * inv;
      dxhat[(size_t)i] = gr[i] * gamma[i];
      sum_dxhat_xhat += dxhat[(size_t)i] * xhat[(size_t)i];
    }
    float im = 1.f / (float)cols;
    for (int64_t i = 0; i < cols; ++i) {
      dxr[i] = inv * (dxhat[(size_t)i] - xhat[(size_t)i] * sum_dxhat_xhat * im);
#pragma omp atomic
      dgamma[i] += gr[i] * xhat[(size_t)i];
    }
  }
}

void cpu_sum_reduce(int64_t outer, int64_t D, int64_t inner, const float* x, float* out,
                    bool take_mean) {
  float inv = take_mean ? 1.f / (float)D : 1.f;
#pragma omp parallel for
  for (int64_t oi = 0; oi < outer * inner; ++oi) {
    int64_t o = oi / inner, i = oi % inner;
    float s = 0.f;
    const float* base = x + (o * D) * inner + i;
    for (int64_t d = 0; d < D; ++d) s += base[d * inner];
    out[oi] = s * inv;
  }
}

void cpu_max_reduce(int64_t outer, int64_t D, int64_t inner, const float* x, float* vals,
                    int64_t* idxs) {
#pragma omp parallel for
  for (int64_t oi = 0; oi < outer * inner; ++oi) {
    int64_t o = oi / inner, i = oi % inner;
    const float* base = x + (o * D) * inner + i;
    float best = base[0];
    int64_t bi = 0;
    for (int64_t d = 1; d < D; ++d) {
      float v = base[d * inner];
      if (v > best) {
        best = v;
        bi = d;
      }
    }
    vals[oi] = best;
    idxs[oi] = bi;
  }
}

void cpu_scatter_max_bwd(int64_t outer, int64_t D, int64_t inner, const int64_t* idxs,
                         const float* g, float* dx) {
#pragma omp parallel for
  for (int64_t oi = 0; oi < outer * inner; ++oi) {
    int64_t o = oi / inner, i = oi % inner;
    dx[(o * D + idxs[oi]) * inner + i] += g[oi];
  }
}

void cpu_embedding_fwd(int64_t n_idx, int64_t vocab, int64_t emb, const int64_t* idx,
                       const float* w, float* out) {
  (void)vocab;
#pragma omp parallel for
  for (int64_t i = 0; i < n_idx; ++i) {
    int64_t id = idx[i];
    std::memcpy(out + i * emb, w + id * emb, sizeof(float) * (size_t)emb);
  }
}

void cpu_embedding_bwd(int64_t n_idx, int64_t vocab, int64_t emb, const int64_t* idx,
                       const float* g, float* dw) {
  (void)vocab;
  for (int64_t i = 0; i < n_idx; ++i) {
    int64_t id = idx[i];
    const float* gr = g + i * emb;
    float* dr = dw + id * emb;
    for (int64_t e = 0; e < emb; ++e) dr[e] += gr[e];
  }
}

void cpu_cross_entropy(int64_t N, int64_t V, const float* logits, const int64_t* targets,
                       float* loss, float* dlogits_or_null, float inv_count) {
  float total = 0.f;
  for (int64_t r = 0; r < N; ++r) {
    const float* lr_ = logits + r * V;
    float m = lr_[0];
    for (int64_t i = 1; i < V; ++i) m = std::max(m, lr_[i]);
    float s = 0.f;
    for (int64_t i = 0; i < V; ++i) s += std::exp(lr_[i] - m);
    int64_t t = targets[r];
    float lse = m + std::log(s);
    total += lse - lr_[t];
    if (dlogits_or_null) {
      float* dr = dlogits_or_null + r * V;
      float inv_s = 1.f / s;
      for (int64_t i = 0; i < V; ++i) dr[i] = std::exp(lr_[i] - m) * inv_s;
      dr[t] -= 1.f;
      for (int64_t i = 0; i < V; ++i) dr[i] *= inv_count;
    }
  }
  loss[0] = total * inv_count;
}

// ---------------------------------------------------------------------------
void cpu_gather_strided(float* dst, const float* src, const int64_t* src_strides,
                        const int64_t* shape, int nd, int64_t src_offset) {
  int64_t total = 1;
  for (int d = 0; d < nd; ++d) total *= shape[d];
  if (nd == 0) {
    dst[0] = src[src_offset];
    return;
  }
  std::vector<int64_t> idx(nd, 0);
  int64_t off = src_offset;
#pragma omp parallel for schedule(static)
  for (int64_t flat = 0; flat < total; ++flat) {
    int64_t o = src_offset, rem = flat;
    for (int d = (int)nd - 1; d >= 0; --d) {
      int64_t di = rem % shape[d];
      rem /= shape[d];
      o += di * src_strides[d];
    }
    dst[flat] = src[o];
  }
  (void)idx;
  (void)off;
}

void cpu_scatter_strided(float* dst, const float* src, const int64_t* dst_strides,
                         const int64_t* shape, int nd, int64_t dst_offset) {
  int64_t total = 1;
  for (int d = 0; d < nd; ++d) total *= shape[d];
  if (nd == 0) {
    dst[dst_offset] = src[0];
    return;
  }
#pragma omp parallel for schedule(static)
  for (int64_t flat = 0; flat < total; ++flat) {
    int64_t o = dst_offset, rem = flat;
    for (int d = (int)nd - 1; d >= 0; --d) {
      int64_t di = rem % shape[d];
      rem /= shape[d];
      o += di * dst_strides[d];
    }
    dst[o] = src[flat];
  }
}

}  // namespace jt
