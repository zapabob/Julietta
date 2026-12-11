// Julietta - ops.hpp : differentiable operations
#pragma once
#include "julietta/autograd.hpp"

namespace jt {

// elementwise (general broadcasting on leading+last dims)
TensorPtr add(const TensorPtr& a, const TensorPtr& b);
TensorPtr sub(const TensorPtr& a, const TensorPtr& b);
TensorPtr mul(const TensorPtr& a, const TensorPtr& b);
TensorPtr div(const TensorPtr& a, const TensorPtr& b);
TensorPtr pow(const TensorPtr& a, const TensorPtr& b);
TensorPtr neg(const TensorPtr& a);
TensorPtr exp(const TensorPtr& a);
TensorPtr log(const TensorPtr& a);
TensorPtr sqrt(const TensorPtr& a);
TensorPtr tanh(const TensorPtr& a);
TensorPtr relu(const TensorPtr& a);
TensorPtr sigmoid(const TensorPtr& a);
TensorPtr gelu(const TensorPtr& a);
TensorPtr silu(const TensorPtr& a);
TensorPtr add_scalar(const TensorPtr& a, float s);
TensorPtr sub_scalar(const TensorPtr& a, float s);
TensorPtr rsub_scalar(float s, const TensorPtr& a);
TensorPtr mul_scalar(const TensorPtr& a, float s);
TensorPtr div_scalar(const TensorPtr& a, float s);
TensorPtr pow_scalar(const TensorPtr& a, float s);

// matmul: (...,M,K) @ (...,K,N) with batch broadcasting on leading dims
TensorPtr matmul(const TensorPtr& a, const TensorPtr& b);
// x: (..., in) @ W.T(out,in) + b(out)
TensorPtr linear(const TensorPtr& x, const TensorPtr& w, const TensorPtr& b);

TensorPtr softmax(const TensorPtr& x, int dim = -1);
TensorPtr layernorm(const TensorPtr& x, const TensorPtr& gamma, const TensorPtr& beta, float eps);
TensorPtr rmsnorm(const TensorPtr& x, const TensorPtr& gamma, float eps);
TensorPtr embedding(const TensorPtr& indices, const TensorPtr& weight);
TensorPtr dropout(const TensorPtr& x, float p, bool train);

// reductions
TensorPtr sum_dim(const TensorPtr& x, int dim, bool keepdim);
TensorPtr sum_all(const TensorPtr& x);
TensorPtr mean_dim(const TensorPtr& x, int dim, bool keepdim);
TensorPtr mean_all(const TensorPtr& x);
TensorPtr max_dim(const TensorPtr& x, int dim, bool keepdim);  // values
TensorPtr argmax_dim(const TensorPtr& x, int dim);             // int64 tensor

TensorPtr transpose(const TensorPtr& x, int d0, int d1);
TensorPtr reshape(const TensorPtr& x, std::vector<int64_t> shape);
TensorPtr concat(const std::vector<TensorPtr>& xs, int dim);
TensorPtr slice(const TensorPtr& x, int dim, int64_t start, int64_t length);
TensorPtr softmax_xent(const TensorPtr& logits, const TensorPtr& targets);  // scalar mean loss
TensorPtr mse_loss(const TensorPtr& pred, const TensorPtr& target);

// creation
TensorPtr zeros(std::vector<int64_t> shape, Device dev = Device::CPU);
TensorPtr ones(std::vector<int64_t> shape, Device dev = Device::CPU);
TensorPtr full(std::vector<int64_t> shape, float v, Device dev = Device::CPU);
TensorPtr randn(std::vector<int64_t> shape, Device dev = Device::CPU, float mean = 0.f,
                float stdv = 1.f);
TensorPtr rand(std::vector<int64_t> shape, Device dev = Device::CPU, float lo = 0.f,
               float hi = 1.f);
TensorPtr arange(int64_t n, Device dev = Device::CPU);
TensorPtr iota_i64(int64_t n, Device dev = Device::CPU);
TensorPtr from_host(const std::vector<float>& data, std::vector<int64_t> shape,
                    Device dev = Device::CPU);
TensorPtr from_host_i64(const std::vector<int64_t>& data, std::vector<int64_t> shape,
                        Device dev = Device::CPU);

// device transfer
TensorPtr to_device(const TensorPtr& x, Device dev);

// in-place helpers (no autograd recording; used by optimizers & grad clipping)
void copy_inplace(const TensorPtr& dst, const TensorPtr& src);
void copy_scalar_inplace(const TensorPtr& dst, float v);

}  // namespace jt
