// Julietta - autograd.hpp : tape-based reverse-mode autodiff
#pragma once
#include "julietta/tensor.hpp"

namespace jt {

struct GraphNode {
  TensorPtr out;
  std::vector<TensorPtr> inputs;   // retained so producer tensors stay alive on the tape
  std::function<void()> backward;  // reads out->grad, accumulates into inputs' grads
};

std::vector<GraphNode>& tape();
bool grad_enabled();
void set_grad_enabled(bool on);

struct NoGradGuard {
  bool prev;
  NoGradGuard() : prev(grad_enabled()) { set_grad_enabled(false); }
  ~NoGradGuard() { set_grad_enabled(prev); }
};

// does any input require grad (and grad enabled)?
bool needs_grad(const std::vector<TensorPtr>& ins);

// record a node if any input requires grad
void add_node(const TensorPtr& out, std::vector<TensorPtr> ins, std::function<void()> bw);

// backward from a scalar loss tensor; clears the tape afterwards
void backward(const TensorPtr& loss);

// reduce grad shaped by broadcasting down to `shape`
TensorPtr unbroadcast(const TensorPtr& g, const std::vector<int64_t>& shape);

// global train/eval flag (affects dropout)
bool is_training();
void set_training(bool on);

struct TrainGuard {
  bool prev;
  explicit TrainGuard(bool on) : prev(is_training()) { set_training(on); }
  ~TrainGuard() { set_training(prev); }
};

}  // namespace jt
