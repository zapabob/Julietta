// Julietta - kernels.cu : CUDA kernels + dispatch registration
// Compiled with nvcc only when the build has CUDA enabled.
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
#include <cstring>

#include "julietta/common.hpp"

namespace jt {

namespace {

constexpr int JT_THREADS = 256;
constexpr int JT_ROWS = 128;   // threads per row-kernel block
constexpr int JT_TILE = 16;    // matmul tile

__device__ __forceinline__ uint64_t d_splitmix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

__device__ __forceinline__ float d_u01(uint64_t z) {
  return (float)((z >> 40) * (1.0 / 16777216.0));
}

// ---------------------------------------------------------------------------
// elementwise
// ---------------------------------------------------------------------------
__global__ void ew_binary_kernel(int64_t n, int nd, const int64_t* shape, const int64_t* sa,
                                 const int64_t* sb, const float* a, const float* b, float* out,
                                 int op) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int64_t oa = 0, ob = 0, rem = i;
  for (int d = nd - 1; d >= 0; --d) {
    int64_t di = rem % shape[d];
    rem /= shape[d];
    oa += di * sa[d];
    ob += di * sb[d];
  }
  float x = a[oa], y = b[ob];
  switch (op) {
    case EW_ADD: out[i] = x + y; break;
    case EW_SUB: out[i] = x - y; break;
    case EW_MUL: out[i] = x * y; break;
    case EW_DIV: out[i] = x / y; break;
    case EW_POW: out[i] = powf(x, y); break;
  }
}

__global__ void ew_unary_kernel(int64_t n, int nd, const int64_t* shape, const int64_t* sa,
                                const float* a, float* out, int op) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int64_t oa = 0, rem = i;
  for (int d = nd - 1; d >= 0; --d) {
    int64_t di = rem % shape[d];
    rem /= shape[d];
    oa += di * sa[d];
  }
  float x = a[oa];
  switch (op) {
    case EU_NEG: out[i] = -x; break;
    case EU_EXP: out[i] = expf(x); break;
    case EU_LOG: out[i] = logf(x); break;
    case EU_SQRT: out[i] = sqrtf(x); break;
    case EU_TANH: out[i] = tanhf(x); break;
    case EU_RELU: out[i] = x > 0.f ? x : 0.f; break;
    case EU_RELU_MASK: out[i] = x > 0.f ? 1.f : 0.f; break;
    case EU_SIGMOID: out[i] = 1.f / (1.f + expf(-x)); break;
    case EU_GELU: {
      float u = 0.7978845608028654f * (x + 0.044715f * x * x * x);
      out[i] = 0.5f * x * (1.f + tanhf(u));
      break;
    }
    case EU_SILU: out[i] = x / (1.f + expf(-x)); break;
  }
}

// ---------------------------------------------------------------------------
// batched matmul with broadcast batch dims; A/B contiguous per batch
// ---------------------------------------------------------------------------
__global__ void bmm_kernel(int64_t nbatch, int ndb, int64_t M, int64_t K, int64_t N,
                           const int64_t* ashape, const int64_t* astr, const float* A,
                           const int64_t* bshape, const int64_t* bstr, const float* B,
                           float* C) {
  __shared__ float As[JT_TILE][JT_TILE];
  __shared__ float Bs[JT_TILE][JT_TILE];
  int64_t row = (int64_t)blockIdx.y * JT_TILE + threadIdx.y;
  int64_t col = (int64_t)blockIdx.x * JT_TILE + threadIdx.x;
  int64_t bi = blockIdx.z;

  int64_t ao = 0, bo = 0, rem = bi;
  for (int d = ndb - 1; d >= 0; --d) {
    int64_t di = rem % ashape[d];  // ashape == bshape (both broadcast to out batch)
    rem /= ashape[d];
    ao += di * astr[d];
    bo += di * bstr[d];
  }
  int64_t c_off = bi * M * N;

  float acc = 0.f;
  int64_t ktiles = (K + JT_TILE - 1) / JT_TILE;
  for (int64_t t = 0; t < ktiles; ++t) {
    int64_t acol = t * JT_TILE + threadIdx.x;
    int64_t brow = t * JT_TILE + threadIdx.y;
    As[threadIdx.y][threadIdx.x] = (row < M && acol < K) ? A[ao + row * K + acol] : 0.f;
    Bs[threadIdx.y][threadIdx.x] = (brow < K && col < N) ? B[bo + brow * N + col] : 0.f;
    __syncthreads();
#pragma unroll
    for (int k = 0; k < JT_TILE; ++k) acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
    __syncthreads();
  }
  if (row < M && col < N) C[c_off + row * N + col] = acc;
}

// ---------------------------------------------------------------------------
// row kernels: one block per row, JT_ROWS threads
// ---------------------------------------------------------------------------
__global__ void softmax_kernel(int64_t rows, int64_t cols, const float* x, float* out) {
  __shared__ float red[JT_ROWS];
  int64_t r = blockIdx.x;
  const float* xr = x + r * cols;
  float* orow = out + r * cols;
  float local_max = -3.0e38f;
  for (int64_t i = threadIdx.x; i < cols; i += JT_ROWS) local_max = fmaxf(local_max, xr[i]);
  red[threadIdx.x] = local_max;
  __syncthreads();
  for (int s = JT_ROWS / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + s]);
    __syncthreads();
  }
  float m = red[0];
  float local_sum = 0.f;
  for (int64_t i = threadIdx.x; i < cols; i += JT_ROWS) {
    float e = expf(xr[i] - m);
    orow[i] = e;
    local_sum += e;
  }
  red[threadIdx.x] = local_sum;
  __syncthreads();
  for (int s = JT_ROWS / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
    __syncthreads();
  }
  float inv = 1.f / red[0];
  for (int64_t i = threadIdx.x; i < cols; i += JT_ROWS) orow[i] *= inv;
}

__global__ void softmax_bwd_kernel(int64_t rows, int64_t cols, const float* s, const float* g,
                                   float* dx) {
  __shared__ float red[JT_ROWS];
  int64_t r = blockIdx.x;
  const float* sr = s + r * cols;
  const float* gr = g + r * cols;
  float local_dot = 0.f;
  for (int64_t i = threadIdx.x; i < cols; i += JT_ROWS) local_dot += gr[i] * sr[i];
  red[threadIdx.x] = local_dot;
  __syncthreads();
  for (int st = JT_ROWS / 2; st > 0; st >>= 1) {
    if (threadIdx.x < st) red[threadIdx.x] += red[threadIdx.x + st];
    __syncthreads();
  }
  float dot = red[0];
  float* dxr = dx + r * cols;
  for (int64_t i = threadIdx.x; i < cols; i += JT_ROWS) dxr[i] = sr[i] * (gr[i] - dot);
}

__global__ void layernorm_kernel(int64_t rows, int64_t cols, float eps, const float* x,
                                 const float* gamma, const float* beta, float* out) {
  __shared__ float red[JT_ROWS];
  int64_t r = blockIdx.x;
  const float* xr = x + r * cols;
  float* orow = out + r * cols;
  float local_sum = 0.f;
  for (int64_t i = threadIdx.x; i < cols; i += JT_ROWS) local_sum += xr[i];
  red[threadIdx.x] = local_sum;
  __syncthreads();
  for (int s = JT_ROWS / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
    __syncthreads();
  }
  float mean = red[0] / (float)cols;

  float local_var = 0.f;
  for (int64_t i = threadIdx.x; i < cols; i += JT_ROWS) {
    float d = xr[i] - mean;
    local_var += d * d;
  }
  red[threadIdx.x] = local_var;
  __syncthreads();
  for (int s = JT_ROWS / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
    __syncthreads();
  }
  float var = red[0] / (float)cols;
  float inv = rsqrtf(var + eps);
  for (int64_t i = threadIdx.x; i < cols; i += JT_ROWS)
    orow[i] = (xr[i] - mean) * inv * gamma[i] + beta[i];
}

__global__ void rmsnorm_kernel(int64_t rows, int64_t cols, float eps, const float* x,
                               const float* gamma, float* out) {
  __shared__ float red[JT_ROWS];
  int64_t r = blockIdx.x;
  const float* xr = x + r * cols;
  float* orow = out + r * cols;
  float local_ss = 0.f;
  for (int64_t i = threadIdx.x; i < cols; i += JT_ROWS) local_ss += xr[i] * xr[i];
  red[threadIdx.x] = local_ss;
  __syncthreads();
  for (int s = JT_ROWS / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
    __syncthreads();
  }
  float inv = rsqrtf(red[0] / (float)cols + eps);
  for (int64_t i = threadIdx.x; i < cols; i += JT_ROWS) orow[i] = xr[i] * inv * gamma[i];
}

__global__ void sum_reduce_kernel(int64_t total, int64_t outer, int64_t D, int64_t inner,
                                  const float* x, float* out, bool mean) {
  int64_t oi = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (oi >= total) return;
  int64_t o = oi / inner, i = oi % inner;
  float s = 0.f;
  const float* base = x + o * D * inner + i;
  for (int64_t d = 0; d < D; ++d) s += base[d * inner];
  out[oi] = mean ? s / (float)D : s;
}

__global__ void max_reduce_kernel(int64_t total, int64_t outer, int64_t D, int64_t inner,
                                  const float* x, float* vals, int64_t* idxs) {
  int64_t oi = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (oi >= total) return;
  int64_t o = oi / inner, i = oi % inner;
  const float* base = x + o * D * inner + i;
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

__global__ void scatter_max_bwd_kernel(int64_t total, int64_t outer, int64_t D, int64_t inner,
                                       const int64_t* idxs, const float* g, float* dx) {
  int64_t oi = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (oi >= total) return;
  int64_t o = oi / inner, i = oi % inner;
  atomicAdd(&dx[(o * D + idxs[oi]) * inner + i], g[oi]);
}

__global__ void embedding_fwd_kernel(int64_t n_idx, int64_t emb, const int64_t* idx,
                                     const float* w, float* out) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_idx) return;
  int64_t id = idx[i];
  float* dst = out + i * emb;
  const float* src = w + id * emb;
  for (int64_t e = 0; e < emb; ++e) dst[e] = src[e];
}

__global__ void embedding_bwd_kernel(int64_t n_idx, int64_t vocab, int64_t emb,
                                     const int64_t* idx, const float* g, float* dw) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_idx) return;
  int64_t id = idx[i];
  if (id < 0 || id >= vocab) return;
  const float* src = g + i * emb;
  float* dst = dw + id * emb;
  for (int64_t e = 0; e < emb; ++e) atomicAdd(&dst[e], src[e]);
}

__global__ void cross_entropy_kernel(int64_t N, int64_t V, const float* logits,
                                     const int64_t* targets, float* loss, float* dlogits,
                                     float inv_count) {
  int64_t r = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= N) return;
  const float* lr_ = logits + r * V;
  float m = lr_[0];
  for (int64_t i = 1; i < V; ++i) m = fmaxf(m, lr_[i]);
  float s = 0.f;
  for (int64_t i = 0; i < V; ++i) s += expf(lr_[i] - m);
  int64_t t = targets[r];
  float lse = m + logf(s);
  atomicAdd(&loss[0], (lse - lr_[t]) * inv_count);
  if (dlogits) {
    float* dr = dlogits + r * V;
    float inv_s = 1.f / s;
    for (int64_t i = 0; i < V; ++i) dr[i] = expf(lr_[i] - m) * inv_s;
    dr[t] -= 1.f;
    for (int64_t i = 0; i < V; ++i) dr[i] *= inv_count;
  }
}

__global__ void fill_kernel(int64_t n, float v, float* out) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  out[i] = v;
}

__global__ void randn_kernel(int64_t n, uint64_t seed, float mean, float stdv, float* out) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  uint64_t z1 = d_splitmix64(seed + (uint64_t)i * 2);
  uint64_t z2 = d_splitmix64(seed + (uint64_t)i * 2 + 1);
  float u1 = d_u01(z1), u2 = d_u01(z2);
  if (u1 < 1e-7f) u1 = 1e-7f;
  float r = sqrtf(-2.f * logf(u1));
  out[i] = mean + stdv * r * cosf(6.283185307179586f * u2);
}

__global__ void rand_uniform_kernel(int64_t n, uint64_t seed, float lo, float hi, float* out) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  uint64_t z = d_splitmix64(seed + (uint64_t)i);
  out[i] = lo + (hi - lo) * d_u01(z);
}

__global__ void dropout_mask_kernel(int64_t n, uint64_t seed, float p, float* out) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  uint64_t z = d_splitmix64(seed + (uint64_t)i);
  float keep = 1.f / (1.f - p);
  out[i] = d_u01(z) >= p ? keep : 0.f;
}

__global__ void gather_strided_kernel(int64_t total, float* dst, const float* src,
                                      const int64_t* src_strides, const int64_t* shape, int nd,
                                      int64_t src_offset) {
  int64_t flat = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (flat >= total) return;
  int64_t o = src_offset, rem = flat;
  for (int d = nd - 1; d >= 0; --d) {
    int64_t di = rem % shape[d];
    rem /= shape[d];
    o += di * src_strides[d];
  }
  dst[flat] = src[o];
}

__global__ void scatter_strided_kernel(int64_t total, float* dst, const float* src,
                                       const int64_t* dst_strides, const int64_t* shape, int nd,
                                       int64_t dst_offset) {
  int64_t flat = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (flat >= total) return;
  int64_t o = dst_offset, rem = flat;
  for (int d = nd - 1; d >= 0; --d) {
    int64_t di = rem % shape[d];
    rem /= shape[d];
    o += di * dst_strides[d];
  }
  dst[o] = src[flat];
}

// ---------------------------------------------------------------------------
// host wrappers
// ---------------------------------------------------------------------------
int64_t* scratch_buf(size_t count) {
  static int64_t* p = nullptr;
  static size_t cap = 0;
  if (cap < count) {
    if (p) cudaFree(p);
    if (cudaMalloc(&p, count * sizeof(int64_t)) != cudaSuccess) p = nullptr;
    cap = count;
  }
  return p;
}

int64_t ceil_div(int64_t a, int64_t b) { return (a + b - 1) / b; }

void h_ew_binary(int64_t n, int nd, const int64_t* shape, const int64_t* sa, const int64_t* sb,
                 const float* a, const float* b, float* out, int op) {
  int64_t* d = scratch_buf(64);
  cudaMemcpy(d, shape, nd * 8, cudaMemcpyHostToDevice);
  cudaMemcpy(d + 16, sa, nd * 8, cudaMemcpyHostToDevice);
  cudaMemcpy(d + 32, sb, nd * 8, cudaMemcpyHostToDevice);
  ew_binary_kernel<<<(unsigned)ceil_div(n, JT_THREADS), JT_THREADS>>>(n, nd, d, d + 16, d + 32, a,
                                                                     b, out, op);
}

void h_ew_unary(int64_t n, int nd, const int64_t* shape, const int64_t* sa, const float* a,
                float* out, int op) {
  int64_t* d = scratch_buf(64);
  cudaMemcpy(d, shape, nd * 8, cudaMemcpyHostToDevice);
  cudaMemcpy(d + 16, sa, nd * 8, cudaMemcpyHostToDevice);
  ew_unary_kernel<<<(unsigned)ceil_div(n, JT_THREADS), JT_THREADS>>>(n, nd, d, d + 16, a, out,
                                                                     op);
}

void h_bmm(int64_t nbatch, int ndb, int64_t M, int64_t K, int64_t N, const int64_t* a_bshape,
           const int64_t* a_bstrides, const float* A, const int64_t* b_bshape,
           const int64_t* b_bstrides, const float* B, float* C) {
  int64_t* d = scratch_buf(128);
  cudaMemcpy(d, a_bshape, ndb * 8, cudaMemcpyHostToDevice);
  cudaMemcpy(d + 16, a_bstrides, ndb * 8, cudaMemcpyHostToDevice);
  cudaMemcpy(d + 32, b_bstrides, ndb * 8, cudaMemcpyHostToDevice);
  dim3 grid((unsigned)ceil_div(N, JT_TILE), (unsigned)ceil_div(M, JT_TILE), (unsigned)nbatch);
  bmm_kernel<<<grid, dim3(JT_TILE, JT_TILE)>>>(nbatch, ndb, M, K, N, d, d + 16, A, d, d + 32, B,
                                               C);
}

void h_softmax(int64_t rows, int64_t cols, const float* x, float* out) {
  softmax_kernel<<<(unsigned)rows, JT_ROWS>>>(rows, cols, x, out);
}

void h_softmax_bwd(int64_t rows, int64_t cols, const float* s, const float* g, float* dx) {
  softmax_bwd_kernel<<<(unsigned)rows, JT_ROWS>>>(rows, cols, s, g, dx);
}

void h_layernorm(int64_t rows, int64_t cols, float eps, const float* x, const float* gamma,
                 const float* beta, float* out) {
  layernorm_kernel<<<(unsigned)rows, JT_ROWS>>>(rows, cols, eps, x, gamma, beta, out);
}

void h_rmsnorm(int64_t rows, int64_t cols, float eps, const float* x, const float* gamma,
               float* out) {
  rmsnorm_kernel<<<(unsigned)rows, JT_ROWS>>>(rows, cols, eps, x, gamma, out);
}

void h_sum_reduce(int64_t outer, int64_t D, int64_t inner, const float* x, float* out,
                  bool take_mean) {
  int64_t total = outer * inner;
  sum_reduce_kernel<<<(unsigned)ceil_div(total, JT_THREADS), JT_THREADS>>>(total, outer, D, inner,
                                                                          x, out, take_mean);
}

void h_max_reduce(int64_t outer, int64_t D, int64_t inner, const float* x, float* vals,
                  int64_t* idxs) {
  int64_t total = outer * inner;
  max_reduce_kernel<<<(unsigned)ceil_div(total, JT_THREADS), JT_THREADS>>>(total, outer, D, inner,
                                                                          x, vals, idxs);
}

void h_scatter_max_bwd(int64_t outer, int64_t D, int64_t inner, const int64_t* idxs,
                       const float* g, float* dx) {
  int64_t total = outer * inner;
  scatter_max_bwd_kernel<<<(unsigned)ceil_div(total, JT_THREADS), JT_THREADS>>>(
      total, outer, D, inner, idxs, g, dx);
}

void h_embedding_fwd(int64_t n_idx, int64_t emb, const int64_t* idx, const float* w,
                     float* out) {
  embedding_fwd_kernel<<<(unsigned)ceil_div(n_idx, JT_THREADS), JT_THREADS>>>(n_idx, emb, idx, w,
                                                                             out);
}

void h_embedding_bwd(int64_t n_idx, int64_t vocab, int64_t emb, const int64_t* idx,
                     const float* g, float* dw) {
  embedding_bwd_kernel<<<(unsigned)ceil_div(n_idx, JT_THREADS), JT_THREADS>>>(n_idx, vocab, emb,
                                                                             idx, g, dw);
}

void h_cross_entropy(int64_t N, int64_t V, const float* logits, const int64_t* targets,
                     float* loss, float* dlogits_or_null, float inv_count) {
  cudaMemset(loss, 0, sizeof(float));
  cross_entropy_kernel<<<(unsigned)ceil_div(N, JT_THREADS), JT_THREADS>>>(N, V, logits, targets,
                                                                         loss, dlogits_or_null,
                                                                         inv_count);
}

void h_fill(int64_t n, float v, float* out) {
  fill_kernel<<<(unsigned)ceil_div(n, JT_THREADS), JT_THREADS>>>(n, v, out);
}

void h_randn(int64_t n, uint64_t seed, float mean, float stdv, float* out) {
  randn_kernel<<<(unsigned)ceil_div(n, JT_THREADS), JT_THREADS>>>(n, seed, mean, stdv, out);
}

void h_rand_uniform(int64_t n, uint64_t seed, float lo, float hi, float* out) {
  rand_uniform_kernel<<<(unsigned)ceil_div(n, JT_THREADS), JT_THREADS>>>(n, seed, lo, hi, out);
}

void h_dropout_mask(int64_t n, uint64_t seed, float p, float* out) {
  dropout_mask_kernel<<<(unsigned)ceil_div(n, JT_THREADS), JT_THREADS>>>(n, seed, p, out);
}

void h_gather_strided(int64_t total, float* dst, const float* src, const int64_t* src_strides,
                      const int64_t* shape, int nd, int64_t src_offset) {
  int64_t* d = scratch_buf(64);
  cudaMemcpy(d, src_strides, nd * 8, cudaMemcpyHostToDevice);
  cudaMemcpy(d + 16, shape, nd * 8, cudaMemcpyHostToDevice);
  gather_strided_kernel<<<(unsigned)ceil_div(total, JT_THREADS), JT_THREADS>>>(
      total, dst, src, d, d + 16, nd, src_offset);
}

void h_scatter_strided(int64_t total, float* dst, const float* src, const int64_t* dst_strides,
                       const int64_t* shape, int nd, int64_t dst_offset) {
  int64_t* d = scratch_buf(64);
  cudaMemcpy(d, dst_strides, nd * 8, cudaMemcpyHostToDevice);
  cudaMemcpy(d + 16, shape, nd * 8, cudaMemcpyHostToDevice);
  scatter_strided_kernel<<<(unsigned)ceil_div(total, JT_THREADS), JT_THREADS>>>(
      total, dst, src, d, d + 16, nd, dst_offset);
}

}  // namespace

// layernorm backward needs a real implementation; done here (outside anonymous
// namespace is fine, kernels above are file-local)
__global__ void layernorm_bwd_full(int64_t rows, int64_t cols, float eps, const float* x,
                                   const float* gamma, const float* g, float* dx, float* dgamma,
                                   float* dbeta) {
  __shared__ float red1[JT_ROWS], red2[JT_ROWS];
  int64_t r = blockIdx.x;
  const float* xr = x + r * cols;
  const float* gr = g + r * cols;
  float* dxr = dx + r * cols;

  // mean(x)
  float local = 0.f;
  for (int64_t i = threadIdx.x; i < cols; i += JT_ROWS) local += xr[i];
  red1[threadIdx.x] = local;
  __syncthreads();
  for (int s = JT_ROWS / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) red1[threadIdx.x] += red1[threadIdx.x + s];
    __syncthreads();
  }
  float mean = red1[0] / (float)cols;

  // var(x)
  local = 0.f;
  for (int64_t i = threadIdx.x; i < cols; i += JT_ROWS) {
    float d = xr[i] - mean;
    local += d * d;
  }
  red1[threadIdx.x] = local;
  __syncthreads();
  for (int s = JT_ROWS / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) red1[threadIdx.x] += red1[threadIdx.x + s];
    __syncthreads();
  }
  float inv = rsqrtf(red1[0] / (float)cols + eps);

  // pass 1: dxhat = g*gamma; accumulate sum(dxhat), sum(dxhat*xhat)
  float sd = 0.f, sdx = 0.f;
  for (int64_t i = threadIdx.x; i < cols; i += JT_ROWS) {
    float xhat = (xr[i] - mean) * inv;
    float dxhat = gr[i] * gamma[i];
    sd += dxhat;
    sdx += dxhat * xhat;
  }
  red1[threadIdx.x] = sd;
  red2[threadIdx.x] = sdx;
  __syncthreads();
  for (int s = JT_ROWS / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      red1[threadIdx.x] += red1[threadIdx.x + s];
      red2[threadIdx.x] += red2[threadIdx.x + s];
    }
    __syncthreads();
  }
  float sum_dxhat = red1[0], sum_dxhat_xhat = red2[0];
  float im = 1.f / (float)cols;

  // pass 2: write dx, accumulate dgamma/dbeta
  for (int64_t i = threadIdx.x; i < cols; i += JT_ROWS) {
    float xhat = (xr[i] - mean) * inv;
    float dxhat = gr[i] * gamma[i];
    dxr[i] = inv * (dxhat - sum_dxhat * im - xhat * sum_dxhat_xhat * im);
    atomicAdd(&dgamma[i], gr[i] * xhat);
    atomicAdd(&dbeta[i], gr[i]);
  }
}

__global__ void rmsnorm_bwd_full(int64_t rows, int64_t cols, float eps, const float* x,
                                 const float* gamma, const float* g, float* dx, float* dgamma) {
  __shared__ float red[JT_ROWS];
  int64_t r = blockIdx.x;
  const float* xr = x + r * cols;
  const float* gr = g + r * cols;
  float* dxr = dx + r * cols;

  float local = 0.f;
  for (int64_t i = threadIdx.x; i < cols; i += JT_ROWS) local += xr[i] * xr[i];
  red[threadIdx.x] = local;
  __syncthreads();
  for (int s = JT_ROWS / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
    __syncthreads();
  }
  float inv = rsqrtf(red[0] / (float)cols + eps);

  float sdx = 0.f;
  for (int64_t i = threadIdx.x; i < cols; i += JT_ROWS) {
    float xhat = xr[i] * inv;
    sdx += gr[i] * gamma[i] * xhat;
  }
  red[threadIdx.x] = sdx;
  __syncthreads();
  for (int s = JT_ROWS / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
    __syncthreads();
  }
  float sum_dxhat_xhat = red[0];
  float im = 1.f / (float)cols;

  for (int64_t i = threadIdx.x; i < cols; i += JT_ROWS) {
    float xhat = xr[i] * inv;
    float dxhat = gr[i] * gamma[i];
    dxr[i] = inv * (dxhat - xhat * sum_dxhat_xhat * im);
    atomicAdd(&dgamma[i], gr[i] * xhat);
  }
}

void h_layernorm_bwd(int64_t rows, int64_t cols, float eps, const float* x, const float* gamma,
                     const float* g, float* dx, float* dgamma, float* dbeta) {
  layernorm_bwd_full<<<(unsigned)rows, JT_ROWS>>>(rows, cols, eps, x, gamma, g, dx, dgamma,
                                                  dbeta);
}

void h_rmsnorm_bwd(int64_t rows, int64_t cols, float eps, const float* x, const float* gamma,
                   const float* g, float* dx, float* dgamma) {
  rmsnorm_bwd_full<<<(unsigned)rows, JT_ROWS>>>(rows, cols, eps, x, gamma, g, dx, dgamma);
}

void jt_cuda_register(CudaOps* ops) {
  ops->ew_binary = h_ew_binary;
  ops->ew_unary = h_ew_unary;
  ops->bmm = h_bmm;
  ops->softmax = h_softmax;
  ops->softmax_bwd = h_softmax_bwd;
  ops->layernorm = h_layernorm;
  ops->layernorm_bwd = h_layernorm_bwd;
  ops->rmsnorm = h_rmsnorm;
  ops->rmsnorm_bwd = h_rmsnorm_bwd;
  ops->sum_reduce = h_sum_reduce;
  ops->max_reduce = h_max_reduce;
  ops->scatter_max_bwd = h_scatter_max_bwd;
  ops->embedding_fwd = h_embedding_fwd;
  ops->embedding_bwd = h_embedding_bwd;
  ops->cross_entropy = h_cross_entropy;
  ops->fill = h_fill;
  ops->randn = h_randn;
  ops->rand_uniform = h_rand_uniform;
  ops->dropout_mask = h_dropout_mask;
  ops->gather_strided = h_gather_strided;
  ops->scatter_strided = h_scatter_strided;
}

}  // namespace jt
