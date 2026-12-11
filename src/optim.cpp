// Julietta - optim.cpp : SGD / AdamW optimizers
#include "julietta/optim.hpp"
#include "julietta/ops.hpp"

#include <cmath>

namespace jt {

void SGD::step() {
  NoGradGuard ng;
  for (size_t i = 0; i < params.size(); ++i) {
    auto& p = params[i];
    if (!p->grad) continue;
    TensorPtr update = p->grad;
    if (momentum != 0.f) {
      if (velocities.size() <= i) velocities.resize(i + 1);
      if (!velocities[i])
        velocities[i] = mul_scalar(p->grad, lr);
      else
        velocities[i] = add(mul_scalar(velocities[i], momentum), mul_scalar(p->grad, lr));
      update = velocities[i];
    } else {
      update = mul_scalar(p->grad, lr);
    }
    copy_inplace(p, sub(p, update));
  }
}

AdamW::AdamW(std::vector<TensorPtr> ps, float lr_, float b1_, float b2_, float eps_, float wd)
    : lr(lr_), b1(b1_), b2(b2_), eps(eps_), weight_decay(wd) {
  params = std::move(ps);
  m.resize(params.size());
  v.resize(params.size());
  for (size_t i = 0; i < params.size(); ++i) {
    m[i] = zeros_like(params[i]);
    v[i] = zeros_like(params[i]);
  }
}

void AdamW::step() {
  NoGradGuard ng;
  t++;
  float bc1 = 1.f - std::pow(b1, (float)t);
  float bc2 = 1.f - std::pow(b2, (float)t);
  for (size_t i = 0; i < params.size(); ++i) {
    auto& p = params[i];
    if (!p->grad) continue;
    auto g = p->grad;
    m[i] = add(mul_scalar(m[i], b1), mul_scalar(g, 1.f - b1));
    v[i] = add(mul_scalar(v[i], b2), mul_scalar(mul(g, g), 1.f - b2));
    auto mhat = div_scalar(m[i], bc1);
    auto vhat = div_scalar(v[i], bc2);
    auto step_t = div(mhat, add(sqrt(vhat), Tensor::make_scalar(eps, p->device)));
    if (weight_decay != 0.f)
      step_t = add(step_t, mul_scalar(p, weight_decay));
    copy_inplace(p, sub(p, mul_scalar(step_t, lr)));
  }
}

}  // namespace jt
