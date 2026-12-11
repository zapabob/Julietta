// Julietta - common.hpp : dtypes, devices, storage, allocators, CUDA dispatch
#pragma once
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace jt {

enum class DType : int8_t { Float32 = 0, Int64 = 1 };
enum class Device : int8_t { CPU = 0, CUDA = 1 };

inline const char* dtype_name(DType d) {
  switch (d) {
    case DType::Float32: return "float32";
    case DType::Int64: return "int64";
  }
  return "unknown";
}

inline int64_t numel_of(const std::vector<int64_t>& shape) {
  int64_t n = 1;
  for (int64_t s : shape) n *= s;
  return n;
}

inline std::vector<int64_t> contiguous_strides(const std::vector<int64_t>& shape) {
  std::vector<int64_t> st(shape.size(), 1);
  for (int i = (int)shape.size() - 2; i >= 0; --i) st[i] = st[i + 1] * shape[i + 1];
  return st;
}

// ---------------------------------------------------------------------------
// Storage: device-aware reference counted memory block
// ---------------------------------------------------------------------------
struct Storage {
  void* data = nullptr;
  int64_t nbytes = 0;
  Device device = Device::CPU;

  Storage() = default;
  Storage(int64_t nbytes_, Device dev);
  ~Storage();
  Storage(const Storage&) = delete;
  Storage& operator=(const Storage&) = delete;
};

void* alloc_mem(int64_t nbytes, Device dev);
void free_mem(void* ptr, Device dev);
void copy_bytes(void* dst, const void* src, int64_t nbytes, Device dst_dev, Device src_dev);
bool cuda_is_available();
int cuda_device_count();
void cuda_synchronize();
void cuda_set_device(int dev);
std::string cuda_device_name(int dev);

// ---------------------------------------------------------------------------
// CUDA kernel dispatch table. kernels.cu fills jt::g_cuda at load time when
// the build has CUDA enabled; host code goes through inline wrappers so a
// CPU-only build never references device symbols.
// ---------------------------------------------------------------------------
enum EwBinOp : int { EW_ADD = 0, EW_SUB, EW_MUL, EW_DIV, EW_POW };
enum EwUnaOp : int {
  EU_NEG = 0, EU_EXP, EU_LOG, EU_SQRT, EU_TANH, EU_RELU, EU_SIGMOID, EU_GELU, EU_SILU,
  EU_RELU_MASK
};

struct CudaOps {
  void (*ew_binary)(int64_t n, int nd, const int64_t* shape, const int64_t* sa,
                    const int64_t* sb, const float* a, const float* b, float* out, int op);
  void (*ew_unary)(int64_t n, int nd, const int64_t* shape, const int64_t* sa, const float* a,
                   float* out, int op);
  void (*bmm)(int64_t nbatch, int ndb, int64_t M, int64_t K, int64_t N, const int64_t* a_bshape,
              const int64_t* a_bstrides, const float* A, const int64_t* b_bshape,
              const int64_t* b_bstrides, const float* B, float* C);
  void (*softmax)(int64_t rows, int64_t cols, const float* x, float* out);
  void (*softmax_bwd)(int64_t rows, int64_t cols, const float* s, const float* g, float* dx);
  void (*layernorm)(int64_t rows, int64_t cols, float eps, const float* x, const float* gamma,
                    const float* beta, float* out);
  void (*layernorm_bwd)(int64_t rows, int64_t cols, float eps, const float* x, const float* gamma,
                        const float* g, float* dx, float* dgamma, float* dbeta);
  void (*rmsnorm)(int64_t rows, int64_t cols, float eps, const float* x, const float* gamma,
                  float* out);
  void (*rmsnorm_bwd)(int64_t rows, int64_t cols, float eps, const float* x, const float* gamma,
                      const float* g, float* dx, float* dgamma);
  void (*sum_reduce)(int64_t outer, int64_t D, int64_t inner, const float* x, float* out,
                     bool take_mean);
  void (*max_reduce)(int64_t outer, int64_t D, int64_t inner, const float* x, float* vals,
                     int64_t* idxs);
  void (*scatter_max_bwd)(int64_t outer, int64_t D, int64_t inner, const int64_t* idxs,
                          const float* g, float* dx);
  void (*embedding_fwd)(int64_t n_idx, int64_t emb, const int64_t* idx, const float* w,
                        float* out);
  void (*embedding_bwd)(int64_t n_idx, int64_t vocab, int64_t emb, const int64_t* idx,
                        const float* g, float* dw);
  void (*cross_entropy)(int64_t N, int64_t V, const float* logits, const int64_t* targets,
                        float* loss, float* dlogits_or_null, float inv_count);
  void (*fill)(int64_t n, float v, float* out);
  void (*randn)(int64_t n, uint64_t seed, float mean, float stdv, float* out);
  void (*rand_uniform)(int64_t n, uint64_t seed, float lo, float hi, float* out);
  void (*dropout_mask)(int64_t n, uint64_t seed, float p, float* out);
  void (*gather_strided)(int64_t total, float* dst, const float* src, const int64_t* src_strides,
                         const int64_t* shape, int nd, int64_t src_offset);
  void (*scatter_strided)(int64_t total, float* dst, const float* src, const int64_t* dst_strides,
                          const int64_t* shape, int nd, int64_t dst_offset);
};

extern CudaOps g_cuda;              // defined in cuda_dispatch.cpp (zeroed without CUDA)
void jt_cuda_register(CudaOps* ops);  // implemented in kernels.cu

#ifdef JULIETTA_CUDA
#define JT_CUDA_CALL(expr) expr
#else
#define JT_CUDA_CALL(expr) \
  do { \
    (void)0; \
    throw std::runtime_error("Julietta was built without CUDA support"); \
  } while (0)
#endif

inline void cuda_check() {
  if (!cuda_is_available())
    throw std::runtime_error("Julietta was built without CUDA support or no CUDA device found");
}

}  // namespace jt
