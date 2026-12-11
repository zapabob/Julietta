// Julietta - optim.hpp : optimizers (SGD / AdamW). Parameter containers live Python-side.
#pragma once
#include "julietta/autograd.hpp"

#include <vector>

namespace jt {

// Optimizers ----------------------------------------------------------------
class Optimizer {
 public:
  std::vector<TensorPtr> params;
  virtual ~Optimizer() = default;
  virtual void step() = 0;
  void zero_grad() {
    for (auto& p : params) p->grad = nullptr;
  }
};

class SGD : public Optimizer {
 public:
  float lr, momentum = 0.f;
  std::vector<TensorPtr> velocities;  // momentum buffers
  explicit SGD(std::vector<TensorPtr> ps, float lr_, float momentum_ = 0.f)
      : lr(lr_), momentum(momentum_) {
    params = std::move(ps);
  }
  void step() override;
};

class AdamW : public Optimizer {
 public:
  float lr, b1, b2, eps, weight_decay;
  int64_t t = 0;
  std::vector<TensorPtr> m, v;  // exp avg / exp avg sq
  explicit AdamW(std::vector<TensorPtr> ps, float lr_ = 1e-3f, float b1_ = 0.9f,
                 float b2_ = 0.999f, float eps_ = 1e-8f, float wd = 0.01f);
  void step() override;
};

}  // namespace jt
