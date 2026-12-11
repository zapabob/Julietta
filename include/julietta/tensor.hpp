// Julietta - tensor.hpp : Tensor class
#pragma once
#include "julietta/common.hpp"
#include <atomic>
#include <sstream>

namespace jt {

class Tensor;
using TensorPtr = std::shared_ptr<Tensor>;

class Tensor : public std::enable_shared_from_this<Tensor> {
 public:
  std::vector<int64_t> shape;
  std::vector<int64_t> strides;  // in elements
  std::shared_ptr<Storage> storage;
  int64_t offset = 0;  // element offset into storage
  DType dtype = DType::Float32;
  Device device = Device::CPU;
  bool requires_grad = false;
  bool is_leaf = true;  // false for op outputs (grad freed after backward)
  std::shared_ptr<Tensor> grad;  // same shape/dtype as this

  Tensor() = default;

  static TensorPtr create(std::vector<int64_t> shape, Device dev = Device::CPU,
                          DType dtype = DType::Float32);
  static TensorPtr make_scalar(float v, Device dev = Device::CPU);
  static TensorPtr from_blob(void* ptr, int64_t nbytes, std::vector<int64_t> shape, Device dev,
                             DType dtype);  // takes ownership

  int64_t numel() const { return numel_of(shape); }
  int64_t ndim() const { return (int64_t)shape.size(); }
  bool is_float() const { return dtype == DType::Float32; }
  bool is_cuda() const { return device == Device::CUDA; }

  float* fdata() { return reinterpret_cast<float*>(storage->data) + offset; }
  const float* fdata() const { return reinterpret_cast<const float*>(storage->data) + offset; }
  int64_t* idata() { return reinterpret_cast<int64_t*>(storage->data) + offset; }
  const int64_t* idata() const {
    return reinterpret_cast<const int64_t*>(storage->data) + offset;
  }
  void* raw() { return reinterpret_cast<char*>(storage->data) + offset * itemsize(); }
  const void* raw() const {
    return reinterpret_cast<const char*>(storage->data) + offset * itemsize();
  }
  int64_t itemsize() const { return dtype == DType::Float32 ? 4 : 8; }
  int64_t nbytes() const { return numel() * itemsize(); }

  bool is_contiguous() const {
    auto st = contiguous_strides(shape);
    return st == strides;
  }

  TensorPtr contiguous() const;      // returns self if already contiguous (no tape node)
  TensorPtr contiguous_op() const;   // records autograd node if a copy is needed
  void zero_();                      // fill with zeros (data only)
  void fill_(float v);               // float tensors only
  void add_grad_(const TensorPtr& g);  // accumulate g into this->grad

  void set_shape_strides(std::vector<int64_t> shp) {
    shape = std::move(shp);
    strides = contiguous_strides(shape);
  }

  std::string repr() const {
    std::ostringstream os;
    os << "Tensor(shape=[";
    for (size_t i = 0; i < shape.size(); ++i) os << (i ? "," : "") << shape[i];
    os << "], dtype=" << dtype_name(dtype)
       << ", device=" << (device == Device::CUDA ? "cuda" : "cpu") << ", requires_grad="
       << (requires_grad ? "True" : "False") << ")";
    return os.str();
  }

  // shaped like `this` but with given data (host float pointer, this->numel items)
  TensorPtr like_with(std::vector<float> data_host) const;
};

// misc helpers ---------------------------------------------------------------
std::vector<int64_t> broadcast_shapes(const std::vector<int64_t>& a, const std::vector<int64_t>& b);
TensorPtr zeros_like(const TensorPtr& t);

// host RNG
void manual_seed(uint64_t seed);
void host_randn(std::vector<float>& out, float mean, float stdv);
void host_rand(std::vector<float>& out, float lo, float hi);
uint64_t rng_seed_advance();

}  // namespace jt
