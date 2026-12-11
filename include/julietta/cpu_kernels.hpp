// Julietta - cpu_kernels.hpp : raw CPU compute kernels (no autograd logic)
#pragma once
#include "julietta/tensor.hpp"

namespace jt {

// broadcast elementwise (shapes already broadcast-resolved; out contiguous)
void cpu_badd(const TensorPtr& a, const TensorPtr& b, const TensorPtr& out);
void cpu_bsub(const TensorPtr& a, const TensorPtr& b, const TensorPtr& out);
void cpu_bmul(const TensorPtr& a, const TensorPtr& b, const TensorPtr& out);
void cpu_bdiv(const TensorPtr& a, const TensorPtr& b, const TensorPtr& out);
void cpu_bpow(const TensorPtr& a, const TensorPtr& b, const TensorPtr& out);

void cpu_neg(const TensorPtr& a, const TensorPtr& out);
void cpu_exp(const TensorPtr& a, const TensorPtr& out);
void cpu_log(const TensorPtr& a, const TensorPtr& out);
void cpu_sqrt(const TensorPtr& a, const TensorPtr& out);
void cpu_tanh(const TensorPtr& a, const TensorPtr& out);
void cpu_relu(const TensorPtr& a, const TensorPtr& out);
void cpu_relu_mask(const TensorPtr& a, const TensorPtr& out);
void cpu_sigmoid(const TensorPtr& a, const TensorPtr& out);
void cpu_gelu(const TensorPtr& a, const TensorPtr& out);
void cpu_silu(const TensorPtr& a, const TensorPtr& out);

// a, b, out contiguous; batch dims broadcast
void cpu_bmm(const TensorPtr& a, const TensorPtr& b, const TensorPtr& out);

void cpu_softmax(int64_t rows, int64_t cols, const float* x, float* out);
void cpu_softmax_bwd(int64_t rows, int64_t cols, const float* s, const float* g, float* dx);
void cpu_layernorm(int64_t rows, int64_t cols, float eps, const float* x, const float* gamma,
                   const float* beta, float* out);
void cpu_layernorm_bwd(int64_t rows, int64_t cols, float eps, const float* x, const float* gamma,
                       const float* g, float* dx, float* dgamma, float* dbeta);
void cpu_rmsnorm(int64_t rows, int64_t cols, float eps, const float* x, const float* gamma,
                 float* out);
void cpu_rmsnorm_bwd(int64_t rows, int64_t cols, float eps, const float* x, const float* gamma,
                     const float* g, float* dx, float* dgamma);
void cpu_sum_reduce(int64_t outer, int64_t D, int64_t inner, const float* x, float* out,
                    bool take_mean);
void cpu_max_reduce(int64_t outer, int64_t D, int64_t inner, const float* x, float* vals,
                    int64_t* idxs);
void cpu_scatter_max_bwd(int64_t outer, int64_t D, int64_t inner, const int64_t* idxs,
                         const float* g, float* dx);
void cpu_embedding_fwd(int64_t n_idx, int64_t vocab, int64_t emb, const int64_t* idx,
                       const float* w, float* out);
void cpu_embedding_bwd(int64_t n_idx, int64_t vocab, int64_t emb, const int64_t* idx,
                       const float* g, float* dw);
void cpu_cross_entropy(int64_t N, int64_t V, const float* logits, const int64_t* targets,
                       float* loss, float* dlogits_or_null, float inv_count);

// strided gather/scatter (element = float)
void cpu_gather_strided(float* dst, const float* src, const int64_t* src_strides,
                        const int64_t* shape, int nd, int64_t src_offset);
void cpu_scatter_strided(float* dst, const float* src, const int64_t* dst_strides,
                         const int64_t* shape, int nd, int64_t dst_offset);

// deterministic splitmix-based RNG
uint64_t jt_splitmix64(uint64_t x);
inline float jt_u01(uint64_t z) { return (float)((z >> 40) * 16777216.0 / 281474976710656.0); }
void cpu_hash_randn(float* p, int64_t n, uint64_t seed, float mean, float stdv);
void cpu_hash_rand(float* p, int64_t n, uint64_t seed, float lo, float hi);
void cpu_dropout_mask(float* p, int64_t n, uint64_t seed, float pdrop);

}  // namespace jt
