// Julietta - bindings.cpp : pybind11 Python bindings for the Julietta core
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <cstring>
#include <sstream>

#include "julietta/ops.hpp"
#include "julietta/optim.hpp"

namespace py = pybind11;
using namespace jt;

namespace {

Device parse_device(const std::string& s) {
  if (s == "cpu") return Device::CPU;
  if (s == "cuda" || s == "gpu") return Device::CUDA;
  throw std::runtime_error("unknown device: " + s + " (use 'cpu' or 'cuda')");
}

std::string device_str(Device d) { return d == Device::CUDA ? "cuda" : "cpu"; }

DType parse_dtype(const std::string& s) {
  if (s == "float32" || s == "float") return DType::Float32;
  if (s == "int64" || s == "long") return DType::Int64;
  throw std::runtime_error("unknown dtype: " + s + " (use 'float32' or 'int64')");
}

std::vector<int64_t> to_shape(const py::object& obj) {
  try {
    auto ints = obj.cast<std::vector<int64_t>>();
    return ints;
  } catch (...) {
    int64_t n = obj.cast<int64_t>();
    return {n};
  }
}

py::object to_numpy(const TensorPtr& t) {
  TensorPtr c = t->contiguous();
  if (c->device == Device::CUDA) c = to_device(c, Device::CPU);
  std::vector<py::ssize_t> shape(c->shape.begin(), c->shape.end());
  if (c->dtype == DType::Float32) {
    py::array_t<float> arr(shape);
    std::memcpy(arr.mutable_data(), c->fdata(), (size_t)(c->numel() * 4));
    return arr;
  }
  py::array_t<int64_t> arr(shape);
  std::memcpy(arr.mutable_data(), c->idata(), (size_t)(c->numel() * 8));
  return arr;
}

TensorPtr tensor_from(py::handle data, const std::string& dtype_str, const std::string& dev_str) {
  DType dt = parse_dtype(dtype_str);
  Device dev = parse_device(dev_str);
  TensorPtr t;
  if (dt == DType::Float32) {
    py::array_t<float, py::array::forcecast | py::array::c_style> arr(
        py::reinterpret_borrow<py::object>(data));
    std::vector<int64_t> shape;
    for (py::ssize_t i = 0; i < arr.ndim(); ++i) shape.push_back((int64_t)arr.shape(i));
    int64_t n = numel_of(shape);
    t = Tensor::create(std::move(shape), dev);
    if (n > 0) {
      // numpy data is host memory: copy via host staging for CUDA
      std::vector<float> staging((size_t)n);
      std::memcpy(staging.data(), arr.data(), (size_t)(n * 4));
      t = from_host(staging, t->shape, dev);
    }
  } else {
    py::array_t<int64_t, py::array::forcecast | py::array::c_style> arr(
        py::reinterpret_borrow<py::object>(data));
    std::vector<int64_t> shape;
    for (py::ssize_t i = 0; i < arr.ndim(); ++i) shape.push_back((int64_t)arr.shape(i));
    int64_t n = numel_of(shape);
    std::vector<int64_t> staging((size_t)n);
    if (n > 0) std::memcpy(staging.data(), arr.data(), (size_t)(n * 8));
    t = from_host_i64(staging, std::move(shape), dev);
  }
  return t;
}

std::vector<TensorPtr> params_from(py::sequence seq) {
  std::vector<TensorPtr> ps;
  for (auto item : seq) ps.push_back(item.cast<TensorPtr>());
  return ps;
}

TensorPtr scalar_tensor(float v, Device dev) { return Tensor::make_scalar(v, dev); }

}  // namespace

PYBIND11_MODULE(_core, m) {
  m.doc() = "Julietta: a compact PyTorch-style tensor + autograd library in C++/CUDA";

  // ---------------------------------------------------------------- Tensor
  py::class_<Tensor, std::shared_ptr<Tensor>>(m, "Tensor")
      .def(py::init<>())
      .def_property_readonly("shape", [](const TensorPtr& t) {
        py::tuple s(t->shape.size());
        for (size_t i = 0; i < t->shape.size(); ++i) s[i] = py::int_(t->shape[i]);
        return s;
      })
      .def_property_readonly("ndim", [](const TensorPtr& t) { return (int)t->ndim(); })
      .def_property_readonly("size", [](const TensorPtr& t) { return t->numel(); })
      .def_property_readonly("dtype", [](const TensorPtr& t) { return dtype_name(t->dtype); })
      .def_property_readonly("device", [](const TensorPtr& t) { return device_str(t->device); })
      .def_property("requires_grad", [](const TensorPtr& t) { return t->requires_grad; },
                    [](TensorPtr& t, bool v) {
                      if (!t->is_leaf)
                        throw std::runtime_error(
                            "only leaf tensors (created by you) can toggle requires_grad");
                      t->requires_grad = v;
                      if (!v) t->grad = nullptr;
                    })
      .def_property("grad", [](const TensorPtr& t) -> py::object {
        if (!t->grad) return py::none();
        return py::cast(t->grad);
      },
                    [](TensorPtr& t, py::object v) {
                      if (v.is_none()) { t->grad = nullptr; return; }
                      t->grad = v.cast<TensorPtr>();
                    })
      .def("numpy", [](const TensorPtr& t) { return to_numpy(t); })
      .def("tolist", [](const TensorPtr& t) {
        py::object arr = to_numpy(t);
        return arr.attr("tolist")();
      })
      .def("item", [](const TensorPtr& t) -> py::object {
        if (t->numel() != 1) throw std::runtime_error("item() requires a single-element tensor");
        TensorPtr c = t->contiguous();
        if (c->device == Device::CUDA) c = to_device(c, Device::CPU);
        if (c->dtype == DType::Float32) return py::float_(c->fdata()[0]);
        return py::int_(c->idata()[0]);
      })
      .def("backward", [](const TensorPtr& t) { backward(t); })
      .def("zero_grad", [](TensorPtr& t) { t->grad = nullptr; })
      .def("contiguous", [](const TensorPtr& t) { return t->contiguous(); })
      .def("to",
           [](const TensorPtr& t, const std::string& dev) {
             return to_device(t, parse_device(dev));
           })
      .def("cpu", [](const TensorPtr& t) { return to_device(t, Device::CPU); })
      .def("cuda", [](const TensorPtr& t) { return to_device(t, Device::CUDA); })
      .def("float", [](const TensorPtr& t) {
        if (t->dtype == DType::Float32) return t;
        throw std::runtime_error("dtype conversion to float not supported yet");
      })
      .def("sum",
           [](const TensorPtr& t, py::object dim, bool keepdim) -> TensorPtr {
             if (dim.is_none()) return sum_all(t);
             return sum_dim(t, dim.cast<int>(), keepdim);
           },
           py::arg("dim") = py::none(), py::arg("keepdim") = false)
      .def("mean",
           [](const TensorPtr& t, py::object dim, bool keepdim) -> TensorPtr {
             if (dim.is_none()) return mean_all(t);
             return mean_dim(t, dim.cast<int>(), keepdim);
           },
           py::arg("dim") = py::none(), py::arg("keepdim") = false)
      .def("max",
           [](const TensorPtr& t, py::object dim, bool keepdim) -> TensorPtr {
             if (dim.is_none()) return max_dim(reshape(t, {t->numel()}), 0, false);
             return max_dim(t, dim.cast<int>(), keepdim);
           },
           py::arg("dim") = py::none(), py::arg("keepdim") = false)
      .def("argmax",
           [](const TensorPtr& t, py::object dim) -> TensorPtr {
             if (dim.is_none()) return argmax_dim(reshape(t, {t->numel()}), 0);
             return argmax_dim(t, dim.cast<int>());
           },
           py::arg("dim") = py::none())
      .def("reshape",
           [](const TensorPtr& t, py::args args) {
             if (args.size() == 1) return reshape(t, to_shape(args[0]));
             std::vector<int64_t> s;
             for (auto a : args) s.push_back(a.cast<int64_t>());
             return reshape(t, s);
           })
      .def("view", [](const TensorPtr& t, py::args args) {
        if (args.size() == 1) return reshape(t, to_shape(args[0]));
        std::vector<int64_t> s;
        for (auto a : args) s.push_back(a.cast<int64_t>());
        return reshape(t, s);
      })
      .def("transpose",
           [](const TensorPtr& t, int d0, int d1) { return transpose(t, d0, d1); },
           py::arg("dim0"), py::arg("dim1"))
      .def("softmax", [](const TensorPtr& t, int dim) { return softmax(t, dim); },
           py::arg("dim") = -1)
      .def("__add__", [](const TensorPtr& a, const TensorPtr& b) { return add(a, b); })
      .def("__add__", [](const TensorPtr& a, float s) { return add_scalar(a, s); })
      .def("__radd__", [](const TensorPtr& a, const TensorPtr& b) { return add(b, a); })
      .def("__radd__", [](const TensorPtr& a, float s) { return add_scalar(a, s); })
      .def("__iadd__", [](TensorPtr& a, const TensorPtr& b) -> TensorPtr {
        copy_inplace(a, add(a, b));
        return a;
      })
      .def("__iadd__", [](TensorPtr& a, float s) -> TensorPtr {
        copy_inplace(a, add_scalar(a, s));
        return a;
      })
      .def("__sub__", [](const TensorPtr& a, const TensorPtr& b) { return sub(a, b); })
      .def("__sub__", [](const TensorPtr& a, float s) { return sub_scalar(a, s); })
      .def("__rsub__", [](const TensorPtr& a, const TensorPtr& b) { return sub(b, a); })
      .def("__rsub__", [](const TensorPtr& a, float s) { return rsub_scalar(s, a); })
      .def("__isub__", [](TensorPtr& a, const TensorPtr& b) -> TensorPtr {
        copy_inplace(a, sub(a, b));
        return a;
      })
      .def("__isub__", [](TensorPtr& a, float s) -> TensorPtr {
        copy_inplace(a, sub_scalar(a, s));
        return a;
      })
      .def("__mul__", [](const TensorPtr& a, const TensorPtr& b) { return mul(a, b); })
      .def("__mul__", [](const TensorPtr& a, float s) { return mul_scalar(a, s); })
      .def("__rmul__", [](const TensorPtr& a, const TensorPtr& b) { return mul(b, a); })
      .def("__rmul__", [](const TensorPtr& a, float s) { return mul_scalar(a, s); })
      .def("__imul__", [](TensorPtr& a, const TensorPtr& b) -> TensorPtr {
        copy_inplace(a, mul(a, b));
        return a;
      })
      .def("__imul__", [](TensorPtr& a, float s) -> TensorPtr {
        copy_inplace(a, mul_scalar(a, s));
        return a;
      })
      .def("__truediv__", [](const TensorPtr& a, const TensorPtr& b) { return div(a, b); })
      .def("__truediv__", [](const TensorPtr& a, float s) { return div_scalar(a, s); })
      .def("__rtruediv__", [](const TensorPtr& a, const TensorPtr& b) { return div(b, a); })
      .def("__rtruediv__", [](const TensorPtr& a, float s) {
        return div(scalar_tensor(s, a->device), a);
      })
      .def("__pow__", [](const TensorPtr& a, const TensorPtr& b) { return pow(a, b); })
      .def("__pow__", [](const TensorPtr& a, float s) { return pow_scalar(a, s); })
      .def("__neg__", [](const TensorPtr& a) { return neg(a); })
      .def("__matmul__", [](const TensorPtr& a, const TensorPtr& b) { return matmul(a, b); })
      .def("__getitem__", [](const TensorPtr& t, int64_t i) {
        if (t->ndim() == 0) throw std::runtime_error("cannot index a 0-d tensor");
        if (i < 0) i += t->shape[0];
        if (i < 0 || i >= t->shape[0]) throw std::runtime_error("index out of range");
        auto v = slice(t, 0, i, 1);
        std::vector<int64_t> s(t->shape.begin() + 1, t->shape.end());
        if (s.empty()) s.push_back(1);
        return reshape(v, s);
      })
      .def("__repr__", [](const TensorPtr& t) {
        std::ostringstream os;
        os << "<Tensor shape=(";
        for (size_t i = 0; i < t->shape.size(); ++i) os << (i ? "," : "") << t->shape[i];
        os << ") dtype=" << dtype_name(t->dtype)
           << " device=" << device_str(t->device)
           << " requires_grad=" << (t->requires_grad ? "True" : "False") << ">";
        return os.str();
      });

  // ------------------------------------------------------------- functions
  m.def("tensor",
        [](py::handle data, const std::string& dtype, const std::string& device,
           bool requires_grad) {
          auto t = tensor_from(data, dtype, device);
          t->requires_grad = requires_grad;
          return t;
        },
        py::arg("data"), py::arg("dtype") = "float32", py::arg("device") = "cpu",
        py::arg("requires_grad") = false);

  m.def("zeros",
        [](py::object shape, const std::string& device, bool requires_grad) {
          auto t = zeros(to_shape(shape), parse_device(device));
          t->requires_grad = requires_grad;
          return t;
        },
        py::arg("shape"), py::arg("device") = "cpu", py::arg("requires_grad") = false);
  m.def("ones",
        [](py::object shape, const std::string& device, bool requires_grad) {
          auto t = ones(to_shape(shape), parse_device(device));
          t->requires_grad = requires_grad;
          return t;
        },
        py::arg("shape"), py::arg("device") = "cpu", py::arg("requires_grad") = false);
  m.def("full",
        [](py::object shape, float v, const std::string& device, bool requires_grad) {
          auto t = full(to_shape(shape), v, parse_device(device));
          t->requires_grad = requires_grad;
          return t;
        },
        py::arg("shape"), py::arg("value"), py::arg("device") = "cpu",
        py::arg("requires_grad") = false);
  m.def("randn",
        [](py::object shape, const std::string& device, float mean, float stdv,
           bool requires_grad) {
          auto t = randn(to_shape(shape), parse_device(device), mean, stdv);
          t->requires_grad = requires_grad;
          return t;
        },
        py::arg("shape"), py::arg("device") = "cpu", py::arg("mean") = 0.f,
        py::arg("stdv") = 1.f, py::arg("requires_grad") = false);
  m.def("rand",
        [](py::object shape, const std::string& device, float lo, float hi,
           bool requires_grad) {
          auto t = rand(to_shape(shape), parse_device(device), lo, hi);
          t->requires_grad = requires_grad;
          return t;
        },
        py::arg("shape"), py::arg("device") = "cpu", py::arg("low") = 0.f,
        py::arg("high") = 1.f, py::arg("requires_grad") = false);
  m.def("arange",
        [](int64_t n, const std::string& device) {
          return arange(n, parse_device(device));
        },
        py::arg("n"), py::arg("device") = "cpu");

  // scalar broadcast ops (also reachable via Tensor operators)
  m.def("add_scalar", [](const TensorPtr& t, float v) { return add_scalar(t, v); },
        py::arg("t"), py::arg("v"));
  m.def("sub_scalar", [](const TensorPtr& t, float v) { return sub_scalar(t, v); },
        py::arg("t"), py::arg("v"));
  m.def("rsub_scalar", [](float v, const TensorPtr& t) { return rsub_scalar(v, t); },
        py::arg("v"), py::arg("t"));
  m.def("mul_scalar", [](const TensorPtr& t, float v) { return mul_scalar(t, v); },
        py::arg("t"), py::arg("v"));
  m.def("div_scalar", [](const TensorPtr& t, float v) { return div_scalar(t, v); },
        py::arg("t"), py::arg("v"));
  m.def("pow_scalar", [](const TensorPtr& t, float v) { return pow_scalar(t, v); },
        py::arg("t"), py::arg("v"));
  m.def("from_numpy",
        [](py::array data, const std::string& device, bool requires_grad) {
          auto t = tensor_from(data, data.dtype().kind() == 'i' ? "int64" : "float32", device);
          t->requires_grad = requires_grad;
          return t;
        },
        py::arg("data"), py::arg("device") = "cpu", py::arg("requires_grad") = false);

  m.def("matmul", [](const TensorPtr& a, const TensorPtr& b) { return matmul(a, b); });
  m.def("add", [](const TensorPtr& a, const TensorPtr& b) { return add(a, b); });
  m.def("sub", [](const TensorPtr& a, const TensorPtr& b) { return sub(a, b); });
  m.def("mul", [](const TensorPtr& a, const TensorPtr& b) { return mul(a, b); });
  m.def("div", [](const TensorPtr& a, const TensorPtr& b) { return div(a, b); });
  m.def("neg", [](const TensorPtr& a) { return neg(a); });
  m.def("relu", [](const TensorPtr& a) { return relu(a); });
  m.def("gelu", [](const TensorPtr& a) { return gelu(a); });
  m.def("silu", [](const TensorPtr& a) { return silu(a); });
  m.def("sigmoid", [](const TensorPtr& a) { return sigmoid(a); });
  m.def("tanh", [](const TensorPtr& a) { return tanh(a); });
  m.def("exp", [](const TensorPtr& a) { return exp(a); });
  m.def("log", [](const TensorPtr& a) { return log(a); });
  m.def("sqrt", [](const TensorPtr& a) { return sqrt(a); });
  m.def("pow", [](const TensorPtr& a, const TensorPtr& b) { return pow(a, b); });
  m.def("linear",
        [](const TensorPtr& x, const TensorPtr& w, py::object b) {
          TensorPtr bb = b.is_none() ? nullptr : b.cast<TensorPtr>();
          return linear(x, w, bb);
        });
  m.def("softmax", [](const TensorPtr& x, int dim) { return softmax(x, dim); },
        py::arg("x"), py::arg("dim") = -1);
  m.def("layernorm",
        [](const TensorPtr& x, const TensorPtr& gamma, const TensorPtr& beta, float eps) {
          return layernorm(x, gamma, beta, eps);
        },
        py::arg("x"), py::arg("gamma"), py::arg("beta"), py::arg("eps") = 1e-5f);
  m.def("rmsnorm",
        [](const TensorPtr& x, const TensorPtr& gamma, float eps) {
          return rmsnorm(x, gamma, eps);
        },
        py::arg("x"), py::arg("gamma"), py::arg("eps") = 1e-6f);
  m.def("embedding",
        [](const TensorPtr& idx, const TensorPtr& w) { return embedding(idx, w); });
  m.def("dropout",
        [](const TensorPtr& x, float p, py::object train) {
          bool tr = train.is_none() ? is_training() : train.cast<bool>();
          return dropout(x, p, tr);
        },
        py::arg("x"), py::arg("p") = 0.5f, py::arg("train") = py::none());
  m.def("transpose",
        [](const TensorPtr& x, int d0, int d1) { return transpose(x, d0, d1); });
  m.def("reshape",
        [](const TensorPtr& x, py::object shape) { return reshape(x, to_shape(shape)); });
  m.def("concat",
        [](py::sequence xs, int dim) {
          std::vector<TensorPtr> ts;
          for (auto x : xs) ts.push_back(x.cast<TensorPtr>());
          return concat(ts, dim);
        },
        py::arg("tensors"), py::arg("dim") = 0);
  m.def("slice",
        [](const TensorPtr& x, int dim, int64_t start, int64_t length) {
          return slice(x, dim, start, length);
        },
        py::arg("x"), py::arg("dim"), py::arg("start"), py::arg("length"));
  m.def("sum", [](const TensorPtr& t, py::object dim, bool keepdim) -> TensorPtr {
         if (dim.is_none()) return sum_all(t);
         return sum_dim(t, dim.cast<int>(), keepdim);
       },
       py::arg("x"), py::arg("dim") = py::none(), py::arg("keepdim") = false);
  m.def("mean", [](const TensorPtr& t, py::object dim, bool keepdim) -> TensorPtr {
         if (dim.is_none()) return mean_all(t);
         return mean_dim(t, dim.cast<int>(), keepdim);
       },
       py::arg("x"), py::arg("dim") = py::none(), py::arg("keepdim") = false);
  m.def("max", [](const TensorPtr& t, py::object dim, bool keepdim) -> TensorPtr {
         if (dim.is_none()) return max_dim(reshape(t, {t->numel()}), 0, false);
         return max_dim(t, dim.cast<int>(), keepdim);
       },
       py::arg("x"), py::arg("dim") = py::none(), py::arg("keepdim") = false);
  m.def("argmax", [](const TensorPtr& t, py::object dim) -> TensorPtr {
         if (dim.is_none()) return argmax_dim(reshape(t, {t->numel()}), 0);
         return argmax_dim(t, dim.cast<int>());
       },
       py::arg("x"), py::arg("dim") = py::none());
  m.def("cross_entropy",
        [](const TensorPtr& logits, const TensorPtr& targets) {
          return softmax_xent(logits, targets);
        });
  m.def("mse_loss", [](const TensorPtr& pred, const TensorPtr& target) {
    return mse_loss(pred, target);
  });

  m.def("set_grad_enabled", [](bool on) { set_grad_enabled(on); });
  m.def("is_grad_enabled", []() { return grad_enabled(); });
  m.def("set_training", [](bool on) { set_training(on); });
  m.def("is_training", []() { return is_training(); });
  m.def("manual_seed", [](uint64_t seed) { manual_seed(seed); });
  m.def("cuda_available", []() { return cuda_is_available(); });
  m.def("cuda_device_count", []() { return cuda_device_count(); });
  m.def("cuda_device_name",
        [](int dev) {
          if (dev >= cuda_device_count()) throw std::runtime_error("no such CUDA device");
          return cuda_device_name(dev);
        });
  m.def("synchronize", []() { cuda_synchronize(); });

  // ------------------------------------------------------------ optimizers
  py::class_<Optimizer, std::shared_ptr<Optimizer>>(m, "Optimizer")
      .def("step", &Optimizer::step)
      .def("zero_grad", &Optimizer::zero_grad);

  py::class_<SGD, Optimizer, std::shared_ptr<SGD>>(m, "SGD")
      .def(py::init([](py::sequence params, float lr, float momentum) {
             return std::make_shared<SGD>(params_from(params), lr, momentum);
           }),
           py::arg("params"), py::arg("lr") = 0.01f, py::arg("momentum") = 0.f);

  py::class_<AdamW, Optimizer, std::shared_ptr<AdamW>>(m, "AdamW")
      .def_readwrite("lr", &AdamW::lr)
      .def_readwrite("weight_decay", &AdamW::weight_decay)
      .def(py::init([](py::sequence params, float lr, py::tuple betas, float eps,
                       float weight_decay) {
             return std::make_shared<AdamW>(params_from(params), lr, betas[0].cast<float>(),
                                            betas[1].cast<float>(), eps, weight_decay);
           }),
           py::arg("params"), py::arg("lr") = 1e-3f, py::arg("betas") = py::make_tuple(0.9f, 0.999f),
           py::arg("eps") = 1e-8f, py::arg("weight_decay") = 0.01f);

  m.attr("__version__") = JULIETTA_VERSION;
#ifdef JULIETTA_CUDA
  m.attr("cuda_built") = true;
#else
  m.attr("cuda_built") = false;
#endif
}
