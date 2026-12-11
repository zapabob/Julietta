// Julietta - autograd.cpp : tape, backward engine
#include "julietta/autograd.hpp"
#include "julietta/ops.hpp"

#include <unordered_map>

namespace jt {

namespace {
thread_local std::vector<GraphNode> g_tape;
thread_local bool g_grad_enabled = true;
thread_local bool g_training = true;
}  // namespace

std::vector<GraphNode>& tape() { return g_tape; }
bool grad_enabled() { return g_grad_enabled; }
void set_grad_enabled(bool on) { g_grad_enabled = on; }
bool is_training() { return g_training; }
void set_training(bool on) { g_training = on; }

bool needs_grad(const std::vector<TensorPtr>& ins) {
  if (!g_grad_enabled) return false;
  for (auto& t : ins)
    if (t && t->requires_grad) return true;
  return false;
}

void add_node(const TensorPtr& out, std::vector<TensorPtr> ins, std::function<void()> bw) {
  if (!out->requires_grad) return;
  GraphNode node;
  node.out = out;
  node.inputs = std::move(ins);
  node.backward = std::move(bw);
  g_tape.push_back(std::move(node));
}

void backward(const TensorPtr& loss) {
  if (loss->numel() != 1)
    throw std::runtime_error("backward() expects a scalar tensor (use .sum() / .mean())");
  if (!loss->requires_grad)
    throw std::runtime_error("tensor does not require grad");
  if (loss->dtype != DType::Float32)
    throw std::runtime_error("backward() requires a float tensor");

  // seed
  if (!loss->grad) {
    loss->grad = Tensor::create({}, loss->device);
    loss->grad->fill_(1.f);
  }

  // closures compose backward expressions from ops; disable recording so they
  // never append to the tape we are currently iterating
  bool prev_grad = grad_enabled();
  set_grad_enabled(false);
  try {
    auto& tp = tape();

    // Map tensor identity -> latest tape node producing it (node outs are unique).
    std::unordered_map<const Tensor*, size_t> owner;
    owner.reserve(tp.size());
    for (size_t i = 0; i < tp.size(); ++i) owner.emplace(tp[i].out.get(), i);

    // Reachability from the loss: only the sub-graph feeding `loss` runs, so a
    // second backward() on a different loss keeps its pending tape nodes.
    std::vector<char> reach(tp.size(), 0);
    std::vector<const Tensor*> stack;
    if (auto it = owner.find(loss.get()); it != owner.end()) {
      reach[it->second] = 1;
      stack.push_back(loss.get());
    }
    while (!stack.empty()) {
      const Tensor* cur = stack.back();
      stack.pop_back();
      auto o = owner.find(cur);
      if (o == owner.end()) continue;
      for (const auto& in : tp[o->second].inputs) {
        if (!in) continue;
        if (auto i2 = owner.find(in.get()); i2 != owner.end() && !reach[i2->second]) {
          reach[i2->second] = 1;
          stack.push_back(in.get());
        }
      }
    }

    // Execute reachable nodes in reverse creation order (inputs are always
    // created before the nodes that consume them, so this is topological).
    for (int64_t i = (int64_t)tp.size() - 1; i >= 0; --i) {
      if (!reach[i]) continue;
      GraphNode& node = tp[i];
      if (node.out->grad) node.backward();
      // free intermediate grads and the closure (keep grads only on leaves)
      if (!node.out->is_leaf) node.out->grad = nullptr;
      node.backward = nullptr;
      node.inputs.clear();
      node.out = nullptr;
    }
    // compact the tape: drop executed nodes, keep pending ones
    size_t w = 0;
    for (size_t i = 0; i < tp.size(); ++i)
      if (tp[i].out) tp[w++] = std::move(tp[i]);
    tp.resize(w);
  } catch (...) {
    // never leak the disabled-recording flag or a half-consumed tape
    tape().clear();
    set_grad_enabled(prev_grad);
    throw;
  }
  set_grad_enabled(prev_grad);
}

TensorPtr unbroadcast(const TensorPtr& g, const std::vector<int64_t>& shape) {
  TensorPtr cur = g->contiguous();
  // drop extra leading dims
  while (cur->ndim() > (int64_t)shape.size()) cur = sum_dim(cur, 0, false);
  // sum over dims that became 1
  for (int64_t i = 0; i < (int64_t)shape.size(); ++i) {
    if (shape[i] == 1 && cur->shape[i] != 1) cur = sum_dim(cur, (int)i, true);
  }
  if (cur->shape != shape) cur = reshape(cur, shape);
  return cur;
}

}  // namespace jt
