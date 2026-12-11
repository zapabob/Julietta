// Julietta - tensor.cpp : storage, tensor utilities, host RNG
#include "julietta/tensor.hpp"
#include "julietta/ops.hpp"
#include "julietta/cpu_kernels.hpp"

#ifdef JULIETTA_CUDA
#include <cuda_runtime.h>
#endif

#include <atomic>

namespace jt {

// ---------------------------------------------------------------------------
// Memory
// ---------------------------------------------------------------------------
void* alloc_mem(int64_t nbytes, Device dev) {
  if (nbytes <= 0) nbytes = 1;
  if (dev == Device::CPU) {
    void* p = std::malloc((size_t)nbytes);
    if (!p) throw std::runtime_error("Julietta: CPU allocation of " + std::to_string(nbytes) + " bytes failed");
    return p;
  } else {
#ifdef JULIETTA_CUDA
    void* p = nullptr;
    cudaError_t err = cudaMalloc(&p, (size_t)nbytes);
    if (err != cudaSuccess)
      throw std::runtime_error(std::string("Julietta: cudaMalloc failed: ") + cudaGetErrorString(err));
    return p;
#else
    throw std::runtime_error("Julietta: CUDA allocation requested but build has no CUDA");
#endif
  }
}

void free_mem(void* ptr, Device dev) {
  if (!ptr) return;
  if (dev == Device::CPU) std::free(ptr);
#ifdef JULIETTA_CUDA
  else cudaFree(ptr);
#endif
}

bool cuda_is_available() {
#ifdef JULIETTA_CUDA
  static int cached = -1;
  if (cached < 0) {
    int n = 0;
    cudaError_t err = cudaGetDeviceCount(&n);
    cached = (err == cudaSuccess) ? n : 0;
  }
  return cached > 0;
#else
  return false;
#endif
}

int cuda_device_count() {
#ifdef JULIETTA_CUDA
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess) return 0;
  return n;
#else
  return 0;
#endif
}

void cuda_synchronize() {
#ifdef JULIETTA_CUDA
  cudaDeviceSynchronize();
#endif
}

void cuda_set_device(int dev) {
#ifdef JULIETTA_CUDA
  cudaSetDevice(dev);
#endif
}

std::string cuda_device_name(int dev) {
#ifdef JULIETTA_CUDA
  cudaDeviceProp prop;
  if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) return prop.name;
#endif
  return "unknown";
}

void copy_bytes(void* dst, const void* src, int64_t nbytes, Device dst_dev, Device src_dev) {
  if (nbytes <= 0) return;
  if (dst_dev == Device::CPU && src_dev == Device::CPU) {
    std::memcpy(dst, src, (size_t)nbytes);
    return;
  }
#ifdef JULIETTA_CUDA
  enum cudaMemcpyKind kind = cudaMemcpyDefault;
  if (src_dev == Device::CPU && dst_dev == Device::CUDA) kind = cudaMemcpyHostToDevice;
  if (src_dev == Device::CUDA && dst_dev == Device::CPU) kind = cudaMemcpyDeviceToHost;
  if (src_dev == Device::CUDA && dst_dev == Device::CUDA) kind = cudaMemcpyDeviceToDevice;
  cudaError_t err = cudaMemcpy(dst, src, (size_t)nbytes, kind);
  if (err != cudaSuccess)
    throw std::runtime_error(std::string("Julietta: cudaMemcpy failed: ") + cudaGetErrorString(err));
#endif
}

Storage::Storage(int64_t nbytes_, Device dev) : nbytes(nbytes_), device(dev) {
  data = alloc_mem(nbytes, dev);
}
Storage::~Storage() { free_mem(data, device); }

// ---------------------------------------------------------------------------
// Tensor
// ---------------------------------------------------------------------------
TensorPtr Tensor::create(std::vector<int64_t> shape, Device dev, DType dtype) {
  auto t = std::make_shared<Tensor>();
  t->shape = shape;
  t->strides = contiguous_strides(shape);
  t->dtype = dtype;
  t->device = dev;
  int64_t n = numel_of(shape);
  int64_t itemsize = dtype == DType::Float32 ? 4 : 8;
  t->storage = std::make_shared<Storage>(n * itemsize, dev);
  return t;
}

TensorPtr Tensor::make_scalar(float v, Device dev) {
  auto t = Tensor::create({}, dev);
  t->fill_(v);
  return t;
}

TensorPtr Tensor::from_blob(void* ptr, int64_t nbytes, std::vector<int64_t> shape, Device dev,
                            DType dtype) {
  auto t = std::make_shared<Tensor>();
  t->shape = shape;
  t->strides = contiguous_strides(shape);
  t->dtype = dtype;
  t->device = dev;
  t->storage = std::shared_ptr<Storage>(new Storage());
  t->storage->data = ptr;
  t->storage->nbytes = nbytes;
  t->storage->device = dev;
  return t;
}

TensorPtr Tensor::contiguous() const {
  if (is_contiguous()) return std::const_pointer_cast<Tensor>(shared_from_this());
  auto out = Tensor::create(shape, device, dtype);
  if (numel() == 0) return out;
  // gather kernels expect the RAW storage base; `offset` is passed separately
  if (device == Device::CPU) {
    if (dtype == DType::Float32) {
      cpu_gather_strided(out->fdata(), reinterpret_cast<const float*>(storage->data),
                         strides.data(), shape.data(), (int)ndim(), offset);
    } else {
      // generic strided gather for int64 views
      const int64_t* src = reinterpret_cast<const int64_t*>(storage->data);
      int64_t* dst = out->idata();
      int nd = (int)ndim();
      std::vector<int64_t> idx(nd, 0);
      for (int64_t linear = 0; linear < numel(); ++linear) {
        int64_t off = offset;
        for (int d = 0; d < nd; ++d) off += idx[d] * strides[d];
        dst[linear] = src[off];
        for (int d = nd - 1; d >= 0; --d) {
          if (++idx[d] < shape[d]) break;
          idx[d] = 0;
        }
      }
    }
  } else {
#ifdef JULIETTA_CUDA
    if (dtype != DType::Float32)
      throw std::runtime_error("Julietta: non-contiguous int64 views on CUDA are not supported");
    JT_CUDA_CALL(g_cuda.gather_strided(numel(), out->fdata(),
                                       reinterpret_cast<const float*>(storage->data),
                                       strides.data(), shape.data(), (int)ndim(), offset));
#else
    throw std::runtime_error("Julietta: CUDA view copy requested but build has no CUDA");
#endif
  }
  return out;
}

TensorPtr Tensor::contiguous_op() const {
  if (is_contiguous()) return std::const_pointer_cast<Tensor>(shared_from_this());
  auto in = std::const_pointer_cast<Tensor>(shared_from_this());
  auto out = contiguous();  // plain copy, no node
  if (needs_grad({in})) {
    out->requires_grad = true;
    out->is_leaf = false;
    add_node(out, {in}, [in, out]() {
      if (out->grad) in->add_grad_(out->grad);
    });
  }
  return out;
}

void Tensor::zero_() {
  if (dtype == DType::Float32) {
    fill_(0.f);
  } else {
    std::vector<char> buf((size_t)nbytes(), 0);
    jt::copy_bytes(raw(), buf.data(), nbytes(), device, Device::CPU);
  }
}

void Tensor::fill_(float v) {
  if (dtype != DType::Float32) throw std::runtime_error("fill_ only for float tensors");
  if (device == Device::CPU) {
    float* p = fdata();
    for (int64_t i = 0; i < numel(); ++i) p[i] = v;
  } else {
#ifdef JULIETTA_CUDA
    JT_CUDA_CALL(g_cuda.fill(numel(), v, fdata()));
#endif
  }
}

TensorPtr Tensor::like_with(std::vector<float> data_host) const {
  if ((int64_t)data_host.size() != numel())
    throw std::runtime_error("like_with: size mismatch");
  auto out = Tensor::create(shape, device, dtype);
  jt::copy_bytes(out->raw(), data_host.data(), numel() * 4, device, Device::CPU);
  return out;
}

void Tensor::add_grad_(const TensorPtr& g) {
  if (!requires_grad) return;
  auto gc = g->contiguous();  // strided views copied (no tape: called during backward)
  if (!grad) {
    grad = gc;
  } else {
    auto s = add(grad, gc);
    grad = s->contiguous();
  }
}

TensorPtr zeros_like(const TensorPtr& t) {
  auto z = Tensor::create(t->shape, t->device, t->dtype);
  z->zero_();
  return z;
}

std::vector<int64_t> broadcast_shapes(const std::vector<int64_t>& a,
                                      const std::vector<int64_t>& b) {
  size_t nd = std::max(a.size(), b.size());
  std::vector<int64_t> out(nd, 1);
  for (size_t i = 0; i < nd; ++i) {
    int64_t da = i >= nd - a.size() ? a[i - (nd - a.size())] : 1;
    int64_t db = i >= nd - b.size() ? b[i - (nd - b.size())] : 1;
    if (da != db && da != 1 && db != 1)
      throw std::runtime_error("Julietta: cannot broadcast shapes");
    out[i] = std::max(da, db);
  }
  return out;
}

// ---------------------------------------------------------------------------
// host RNG (deterministic splitmix-based, shared with CUDA kernels)
// ---------------------------------------------------------------------------
static std::atomic<uint64_t> g_seed_counter{0x9e3779b97f4a7c15ULL};

uint64_t rng_seed_advance() {
  uint64_t s = g_seed_counter.load(std::memory_order_relaxed);
  while (!g_seed_counter.compare_exchange_weak(
      s, s * 6364136223846793005ULL + 1442695040888963407ULL, std::memory_order_relaxed)) {
  }
  return s;
}

void manual_seed(uint64_t seed) {
  g_seed_counter.store(seed * 6364136223846793005ULL + 1442695040888963407ULL,
                       std::memory_order_relaxed);
}

void host_randn(std::vector<float>& out, float mean, float stdv) {
  cpu_hash_randn(out.data(), (int64_t)out.size(), rng_seed_advance(), mean, stdv);
}

void host_rand(std::vector<float>& out, float lo, float hi) {
  cpu_hash_rand(out.data(), (int64_t)out.size(), rng_seed_advance(), lo, hi);
}

}  // namespace jt
