// Julietta - ops.cpp : differentiable operations (CPU + CUDA dispatch + autograd)
#include "julietta/ops.hpp"
#include "julietta/cpu_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace jt {

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------
static TensorPtr new_out(const std::vector<int64_t>& shape, Device dev, bool rg,
                         DType dtype = DType::Float32) {
  auto out = Tensor::create(shape, dev, dtype);
  out->requires_grad = rg;
  if (rg) out->is_leaf = false;
  return out;
}

static void strides_in_space(const TensorPtr& t, size_t nd, std::vector<int64_t>& st) {
  st.assign(nd, 0);
  for (size_t i = 0; i < nd; ++i) {
    size_t j = i - (nd - t->shape.size());
    if (i >= nd - t->shape.size() && t->shape[j] != 1) st[i] = t->strides[j];
  }
}

static void run_cpu_ew(const TensorPtr& a, const TensorPtr& b, const TensorPtr& out, int op) {
  switch (op) {
    case EW_ADD: cpu_badd(a, b, out); break;
    case EW_SUB: cpu_bsub(a, b, out); break;
    case EW_MUL: cpu_bmul(a, b, out); break;
    case EW_DIV: cpu_bdiv(a, b, out); break;
    case EW_POW: cpu_bpow(a, b, out); break;
  }
}

static void run_cuda_ew(const TensorPtr& a, const TensorPtr& b, const TensorPtr& out, int op) {
  int nd = (int)out->ndim();
  std::vector<int64_t> sa, sb;
  strides_in_space(a, nd, sa);
  strides_in_space(b, nd, sb);
  JT_CUDA_CALL(g_cuda.ew_binary(out->numel(), nd, out->shape.data(), sa.data(), sb.data(),
                                a->fdata(), b->fdata(), out->fdata(), op));
}

static void run_cpu_ew1(const TensorPtr& a, const TensorPtr& out, int op) {
  switch (op) {
    case EU_NEG: cpu_neg(a, out); break;
    case EU_EXP: cpu_exp(a, out); break;
    case EU_LOG: cpu_log(a, out); break;
    case EU_SQRT: cpu_sqrt(a, out); break;
    case EU_TANH: cpu_tanh(a, out); break;
    case EU_RELU: cpu_relu(a, out); break;
    case EU_RELU_MASK: cpu_relu_mask(a, out); break;
    case EU_SIGMOID: cpu_sigmoid(a, out); break;
    case EU_GELU: cpu_gelu(a, out); break;
    case EU_SILU: cpu_silu(a, out); break;
  }
}

static void run_cuda_ew1(const TensorPtr& a, const TensorPtr& out, int op) {
  int nd = (int)out->ndim();
  std::vector<int64_t> sa;
  strides_in_space(a, nd, sa);
  JT_CUDA_CALL(g_cuda.ew_unary(out->numel(), nd, out->shape.data(), sa.data(), a->fdata(),
                               out->fdata(), op));
}

// generic broadcast elementwise binary
static TensorPtr ew2(const TensorPtr& a, const TensorPtr& b, int op) {
  if (a->device != b->device) throw std::runtime_error("Julietta: device mismatch in binary op");
  if (!a->is_float() || !b->is_float())
    throw std::runtime_error("Julietta: binary ops require float tensors");
  auto out_shape = broadcast_shapes(a->shape, b->shape);
  bool rg = needs_grad({a, b});
  auto out = new_out(out_shape, a->device, rg);
  if (a->device == Device::CPU)
    run_cpu_ew(a, b, out, op);
  else
    run_cuda_ew(a, b, out, op);
  if (rg) {
    TensorPtr oa = out, aa = a, bb = b;
    add_node(out, {a, b}, [oa, aa, bb, op]() {
      auto g = oa->grad;
      TensorPtr ga, gb;
      switch (op) {
        case EW_ADD: ga = g; gb = g; break;
        case EW_SUB: ga = g; gb = neg(g); break;
        case EW_MUL: ga = mul(g, bb); gb = mul(g, aa); break;
        case EW_DIV: {
          ga = div(g, bb);
          if (bb->requires_grad) {
            gb = div(neg(mul(g, aa)), pow_scalar(bb, 2.f));
          }
          break;
        }
        case EW_POW: {
          ga = mul(g, mul(bb, pow(aa, sub_scalar(bb, 1.f))));
          if (bb->requires_grad) gb = mul(g, mul(oa, log(aa)));
          break;
        }
      }
      if (aa->requires_grad && ga) aa->add_grad_(unbroadcast(ga, aa->shape));
      if (bb->requires_grad && gb) bb->add_grad_(unbroadcast(gb, bb->shape));
    });
  }
  return out;
}

static TensorPtr ew1(const TensorPtr& a, int op) {
  bool rg = needs_grad({a});
  auto out = new_out(a->shape, a->device, rg);
  if (a->device == Device::CPU)
    run_cpu_ew1(a, out, op);
  else
    run_cuda_ew1(a, out, op);
  if (rg) {
    TensorPtr oa = out, aa = a;
    add_node(out, {a}, [oa, aa, op]() {
      auto g = oa->grad;
      TensorPtr ga;
      switch (op) {
        case EU_NEG: ga = neg(g); break;
        case EU_EXP: ga = mul(g, oa); break;
        case EU_LOG: ga = div(g, aa); break;
        case EU_SQRT: ga = div(mul_scalar(g, 0.5f), oa); break;
        case EU_TANH: {
          auto one = ones({}, aa->device);
          ga = mul(g, sub(one, mul(oa, oa)));
          break;
        }
        case EU_RELU: {
          auto mask = ew1(oa, EU_RELU_MASK);
          ga = mul(g, mask);
          break;
        }
        case EU_RELU_MASK: ga = zeros_like(g); break;
        case EU_SIGMOID: {
          auto one = ones({}, aa->device);
          ga = mul(g, mul(oa, sub(one, oa)));
          break;
        }
        case EU_GELU: {
          // d/dx 0.5*x*(1+tanh(u))  with  u = c*(x + 0.044715*x^3),  c = sqrt(2/pi)
          //     = 0.5*(1 + tanh(u)) + 0.5*x*sech(u)^2*u'
          const float c = 0.7978845608028654f;  // sqrt(2/pi)
          const float a3 = 3.f * 0.044715f;
          auto u = mul_scalar(add(aa, mul_scalar(pow_scalar(aa, 3.f), 0.044715f)), c);
          auto th = tanh(u);
          auto one = ones({}, aa->device);
          auto sech2 = sub(one, mul(th, th));
          auto du = mul_scalar(add(one, mul_scalar(pow_scalar(aa, 2.f), a3)), c);
          auto dy = add(mul_scalar(add(one, th), 0.5f),
                        mul(mul(mul_scalar(aa, 0.5f), sech2), du));
          ga = mul(g, dy);
          break;
        }
        case EU_SILU: {
          auto sig = sigmoid(aa);
          auto one = ones({}, aa->device);
          ga = mul(g, mul(sig, add(one, mul(aa, sub(one, sig)))));
          break;
        }
      }
      if (ga) aa->add_grad_(ga);
    });
  }
  return out;
}

// ---------------------------------------------------------------------------
// elementwise public API
// ---------------------------------------------------------------------------
TensorPtr add(const TensorPtr& a, const TensorPtr& b) { return ew2(a, b, EW_ADD); }
TensorPtr sub(const TensorPtr& a, const TensorPtr& b) { return ew2(a, b, EW_SUB); }
TensorPtr mul(const TensorPtr& a, const TensorPtr& b) { return ew2(a, b, EW_MUL); }
TensorPtr div(const TensorPtr& a, const TensorPtr& b) { return ew2(a, b, EW_DIV); }
TensorPtr pow(const TensorPtr& a, const TensorPtr& b) { return ew2(a, b, EW_POW); }
TensorPtr neg(const TensorPtr& a) { return ew1(a, EU_NEG); }
TensorPtr exp(const TensorPtr& a) { return ew1(a, EU_EXP); }
TensorPtr log(const TensorPtr& a) { return ew1(a, EU_LOG); }
TensorPtr sqrt(const TensorPtr& a) { return ew1(a, EU_SQRT); }
TensorPtr tanh(const TensorPtr& a) { return ew1(a, EU_TANH); }
TensorPtr relu(const TensorPtr& a) { return ew1(a, EU_RELU); }
TensorPtr sigmoid(const TensorPtr& a) { return ew1(a, EU_SIGMOID); }
TensorPtr gelu(const TensorPtr& a) { return ew1(a, EU_GELU); }
TensorPtr silu(const TensorPtr& a) { return ew1(a, EU_SILU); }

static TensorPtr scalar_tensor(float v, Device dev) { return Tensor::make_scalar(v, dev); }

TensorPtr add_scalar(const TensorPtr& a, float s) { return add(a, scalar_tensor(s, a->device)); }
TensorPtr sub_scalar(const TensorPtr& a, float s) { return sub(a, scalar_tensor(s, a->device)); }
TensorPtr rsub_scalar(float s, const TensorPtr& a) {
  return sub(scalar_tensor(s, a->device), a);
}
TensorPtr mul_scalar(const TensorPtr& a, float s) { return mul(a, scalar_tensor(s, a->device)); }
TensorPtr div_scalar(const TensorPtr& a, float s) { return div(a, scalar_tensor(s, a->device)); }
TensorPtr pow_scalar(const TensorPtr& a, float s) { return pow(a, scalar_tensor(s, a->device)); }

// ---------------------------------------------------------------------------
// matmul
// ---------------------------------------------------------------------------
static void run_bmm(const TensorPtr& a, const TensorPtr& b, const TensorPtr& out) {
  if (a->device == Device::CPU) {
    cpu_bmm(a, b, out);
    return;
  }
  const auto& o_sh = out->shape;
  size_t ndb = o_sh.size() - 2;
  int64_t nbatch = 1;
  for (size_t i = 0; i < ndb; ++i) nbatch *= o_sh[i];
  int64_t M = o_sh[ndb], K = a->shape.back(), N = o_sh[ndb + 1];
  // batch shape/strides padded to ndb (0 stride where broadcast / absent)
  auto pad = [&](const TensorPtr& t, std::vector<int64_t>& sh, std::vector<int64_t>& st) {
    sh.assign(ndb, 1);
    st.assign(ndb, 0);
    size_t tn = t->shape.size() - 2;
    auto cst = contiguous_strides(t->shape);
    for (size_t i = 0; i < tn; ++i) {
      size_t j = i - (ndb - tn);
      sh[j] = t->shape[i];
      st[j] = t->shape[i] == 1 ? 0 : cst[i];
    }
  };
  std::vector<int64_t> ash, ast, bsh, bst;
  pad(a, ash, ast);
  pad(b, bsh, bst);
  JT_CUDA_CALL(g_cuda.bmm(nbatch, (int)ndb, M, K, N, ash.data(), ast.data(), a->fdata(),
                          bsh.data(), bst.data(), b->fdata(), out->fdata()));
}

// Raw view of `v` with the last two dims un-swapped (inverse of transpose(v, -1, -2)).
// Shares storage, records no tape node; grads reach the user tensor via matmul's node.
static TensorPtr untransposed_view(const TensorPtr& v) {
  if (v->ndim() < 2) return nullptr;
  auto t = std::make_shared<Tensor>();
  t->shape = v->shape;
  t->strides = v->strides;
  t->storage = v->storage;
  t->offset = v->offset;
  t->dtype = v->dtype;
  t->device = v->device;
  int64_t nd = v->ndim();
  std::swap(t->shape[nd - 1], t->shape[nd - 2]);
  std::swap(t->strides[nd - 1], t->strides[nd - 2]);
  t->requires_grad = false;
  t->is_leaf = true;
  return t;
}

TensorPtr matmul(const TensorPtr& a_, const TensorPtr& b_) {
  if (a_->device != b_->device)
    throw std::runtime_error("Julietta: device mismatch in matmul");
  if (!a_->is_float() || !b_->is_float())
    throw std::runtime_error("Julietta: matmul requires float tensors");
  if (a_->ndim() < 2 || b_->ndim() < 2)
    throw std::runtime_error("Julietta: matmul requires tensors with >= 2 dims");
  int64_t M = a_->shape[a_->ndim() - 2];
  int64_t K = a_->shape[a_->ndim() - 1];
  int64_t K2 = b_->shape[b_->ndim() - 2];
  int64_t N = b_->shape[b_->ndim() - 1];
  bool rg = needs_grad({a_, b_});
  // Accept a transposed VIEW as the second operand when only the un-transposed
  // layout is shape-compatible: matmul(a, transpose(b0, -2, -1)) == a @ b0.
  // This is the "B stored transposed" fast path (BLAS transb semantics).
  TensorPtr b_used = b_;
  bool b_untransposed = false;
  if (K != K2 && !b_->is_contiguous()) {
    TensorPtr b0 = untransposed_view(b_);
    if (b0 && b0->shape[b0->ndim() - 2] == K) {
      b_used = b0;
      b_untransposed = true;
      K2 = b0->shape[b0->ndim() - 2];
      N = b0->shape[b0->ndim() - 1];
    }
  }
  if (K != K2)
    throw std::runtime_error("Julietta: matmul inner dims mismatch: (" + std::to_string(M) +
                             "," + std::to_string(K) + ") @ (" + std::to_string(K2) + "," +
                             std::to_string(N) + ")");
  // batch dims broadcast (of the user-visible tensors)
  std::vector<int64_t> ab(a_->shape.begin(), a_->shape.end() - 2);
  std::vector<int64_t> bb(b_->shape.begin(), b_->shape.end() - 2);
  auto batch = broadcast_shapes(ab, bb);
  std::vector<int64_t> out_shape = batch;
  out_shape.push_back(M);
  out_shape.push_back(N);

  auto a = a_->contiguous_op();
  auto b = b_used->contiguous_op();
  auto out = new_out(out_shape, a->device, rg);
  run_bmm(a, b, out);

  if (rg) {
    TensorPtr oa = out, A = a, B = b, U = b_;
    // register the materialized copies too: their relay nodes are part of the
    // graph (reachability + grad flow copy -> original view)
    add_node(out, {a_, b_, a, b}, [oa, A, B, U, b_untransposed]() {
      auto g = oa->grad;
      auto gA = matmul(g, transpose(B, -1, -2));
      auto gB = matmul(transpose(A, -1, -2), g);
      if (A->requires_grad) A->add_grad_(unbroadcast(gA, A->shape));
      if (b_untransposed) {
        // B was the un-transposed view of U: dL/dU = (dL/dB)^T
        if (U->requires_grad)
          U->add_grad_(unbroadcast(transpose(gB, -1, -2), U->shape));
      } else if (B->requires_grad) {
        B->add_grad_(unbroadcast(gB, B->shape));
      }
    });
  }
  return out;
}

TensorPtr linear(const TensorPtr& x, const TensorPtr& w, const TensorPtr& b) {
  auto y = matmul(x, transpose(w, 0, 1));
  if (b) return add(y, b);
  return y;
}

// ---------------------------------------------------------------------------
// softmax / norms / embedding / dropout
// ---------------------------------------------------------------------------
TensorPtr softmax(const TensorPtr& x, int dim) {
  int64_t nd = x->ndim();
  if (dim < 0) dim += (int)nd;
  if (dim < 0 || dim >= nd) throw std::runtime_error("softmax: bad dim");
  TensorPtr xt = (dim == nd - 1) ? x : transpose(x, dim, (int)nd - 1);
  auto xc = xt->contiguous_op();
  int64_t cols = xc->shape.back();
  int64_t rows = xc->numel() / cols;
  bool rg = needs_grad({xc});
  auto out = new_out(xc->shape, xc->device, rg);
  if (xc->device == Device::CPU) {
    cpu_softmax(rows, cols, xc->fdata(), out->fdata());
  } else {
    JT_CUDA_CALL(g_cuda.softmax(rows, cols, xc->fdata(), out->fdata()));
  }
  if (rg) {
    TensorPtr oa = out, xin = xc;
    int64_t c = cols, r = rows;
    add_node(out, {xc}, [oa, xin, r, c]() {
      auto g = oa->grad;
      auto dx = new_out(xin->shape, xin->device, false);
      if (xin->device == Device::CPU) {
        cpu_softmax_bwd(r, c, oa->fdata(), g->fdata(), dx->fdata());
      } else {
        JT_CUDA_CALL(g_cuda.softmax_bwd(r, c, oa->fdata(), g->fdata(), dx->fdata()));
      }
      xin->add_grad_(dx);
    });
  }
  if (dim == nd - 1) return out;
  return transpose(out, dim, (int)nd - 1);
}

TensorPtr layernorm(const TensorPtr& x, const TensorPtr& gamma, const TensorPtr& beta, float eps) {
  auto xc = x->contiguous_op();
  int64_t cols = xc->shape.back();
  int64_t rows = xc->numel() / cols;
  bool rg = needs_grad({xc, gamma, beta});
  auto out = new_out(xc->shape, xc->device, rg);
  if (xc->device == Device::CPU) {
    cpu_layernorm(rows, cols, eps, xc->fdata(), gamma->fdata(), beta->fdata(), out->fdata());
  } else {
    JT_CUDA_CALL(g_cuda.layernorm(rows, cols, eps, xc->fdata(), gamma->fdata(), beta->fdata(),
                                  out->fdata()));
  }
  if (rg) {
    TensorPtr oa = out, xin = xc, gam = gamma, bet = beta;
    int64_t c = cols, r = rows;
    float e = eps;
    add_node(out, {xc, gamma, beta}, [oa, xin, gam, bet, r, c, e]() {
      auto g = oa->grad;
      auto dx = new_out(xin->shape, xin->device, false);
      auto dgamma = zeros({c}, xin->device);
      auto dbeta = zeros({c}, xin->device);
      if (xin->device == Device::CPU) {
        cpu_layernorm_bwd(r, c, e, xin->fdata(), gam->fdata(), g->fdata(), dx->fdata(),
                          dgamma->fdata(), dbeta->fdata());
      } else {
        JT_CUDA_CALL(g_cuda.layernorm_bwd(r, c, e, xin->fdata(), gam->fdata(), g->fdata(),
                                          dx->fdata(), dgamma->fdata(), dbeta->fdata()));
      }
      xin->add_grad_(dx);
      if (gam->requires_grad) gam->add_grad_(dgamma);
      if (bet->requires_grad) bet->add_grad_(dbeta);
    });
  }
  return out;
}

TensorPtr rmsnorm(const TensorPtr& x, const TensorPtr& gamma, float eps) {
  auto xc = x->contiguous_op();
  int64_t cols = xc->shape.back();
  int64_t rows = xc->numel() / cols;
  bool rg = needs_grad({xc, gamma});
  auto out = new_out(xc->shape, xc->device, rg);
  if (xc->device == Device::CPU) {
    cpu_rmsnorm(rows, cols, eps, xc->fdata(), gamma->fdata(), out->fdata());
  } else {
    JT_CUDA_CALL(g_cuda.rmsnorm(rows, cols, eps, xc->fdata(), gamma->fdata(), out->fdata()));
  }
  if (rg) {
    TensorPtr oa = out, xin = xc, gam = gamma;
    int64_t c = cols, r = rows;
    float e = eps;
    add_node(out, {xc, gamma}, [oa, xin, gam, r, c, e]() {
      auto g = oa->grad;
      auto dx = new_out(xin->shape, xin->device, false);
      auto dgamma = zeros({c}, xin->device);
      if (xin->device == Device::CPU) {
        cpu_rmsnorm_bwd(r, c, e, xin->fdata(), gam->fdata(), g->fdata(), dx->fdata(),
                        dgamma->fdata());
      } else {
        JT_CUDA_CALL(g_cuda.rmsnorm_bwd(r, c, e, xin->fdata(), gam->fdata(), g->fdata(),
                                        dx->fdata(), dgamma->fdata()));
      }
      xin->add_grad_(dx);
      if (gam->requires_grad) gam->add_grad_(dgamma);
    });
  }
  return out;
}

TensorPtr embedding(const TensorPtr& indices, const TensorPtr& weight) {
  if (indices->dtype != DType::Int64)
    throw std::runtime_error("embedding: indices must be an int64 tensor");
  if (indices->device != weight->device)
    throw std::runtime_error("embedding: device mismatch");
  int64_t vocab = weight->shape[0];
  int64_t emb = weight->shape[1];
  auto ic = indices->contiguous_op();
  int64_t n = ic->numel();
  std::vector<int64_t> out_shape = ic->shape;
  out_shape.push_back(emb);
  bool rg = needs_grad({ic, weight});
  auto out = new_out(out_shape, weight->device, rg);
  if (weight->device == Device::CPU) {
    cpu_embedding_fwd(n, vocab, emb, ic->idata(), weight->fdata(), out->fdata());
  } else {
    JT_CUDA_CALL(g_cuda.embedding_fwd(n, emb, ic->idata(), weight->fdata(), out->fdata()));
  }
  if (rg) {
    TensorPtr oa = out, win = weight, icap = ic;
    int64_t v = vocab, e = emb;
    add_node(out, {ic, weight}, [oa, win, icap, v, e]() {
      auto g = oa->grad;
      auto dw = zeros({v, e}, win->device);
      if (win->device == Device::CPU) {
        cpu_embedding_bwd(icap->numel(), v, e, icap->idata(), g->fdata(), dw->fdata());
      } else {
        JT_CUDA_CALL(g_cuda.embedding_bwd(icap->numel(), v, e, icap->idata(), g->fdata(),
                                          dw->fdata()));
      }
      win->add_grad_(dw);
    });
  }
  return out;
}

TensorPtr dropout(const TensorPtr& x, float p, bool train) {
  if (!train || p <= 0.f) return x;
  if (p >= 1.f) throw std::runtime_error("dropout: p must be < 1");
  auto mask = new_out(x->shape, x->device, false);
  uint64_t seed = rng_seed_advance();
  if (x->device == Device::CPU) {
    cpu_dropout_mask(mask->fdata(), x->numel(), seed, p);
  } else {
    JT_CUDA_CALL(g_cuda.dropout_mask(x->numel(), seed, p, mask->fdata()));
  }
  return mul(x, mask);
}

// ---------------------------------------------------------------------------
// reductions
// ---------------------------------------------------------------------------
static void decompose(const std::vector<int64_t>& shape, int dim, int64_t& outer, int64_t& D,
                      int64_t& inner) {
  outer = 1;
  for (int i = 0; i < dim; ++i) outer *= shape[i];
  D = shape[dim];
  inner = 1;
  for (size_t i = (size_t)dim + 1; i < shape.size(); ++i) inner *= shape[i];
}

TensorPtr sum_dim(const TensorPtr& x, int dim, bool keepdim) {
  int64_t nd = x->ndim();
  if (dim < 0) dim += (int)nd;
  if (dim < 0 || dim >= nd) throw std::runtime_error("sum: bad dim");
  auto xc = x->contiguous_op();
  int64_t outer, D, inner;
  decompose(xc->shape, dim, outer, D, inner);
  std::vector<int64_t> out_shape;
  for (int i = 0; i < nd; ++i) {
    if (i == dim) {
      if (keepdim) out_shape.push_back(1);
    } else {
      out_shape.push_back(xc->shape[i]);
    }
  }
  bool rg = needs_grad({xc});
  auto out = new_out(out_shape, xc->device, rg);
  if (xc->device == Device::CPU) {
    cpu_sum_reduce(outer, D, inner, xc->fdata(), out->fdata(), false);
  } else {
    JT_CUDA_CALL(g_cuda.sum_reduce(outer, D, inner, xc->fdata(), out->fdata(), false));
  }
  if (rg) {
    TensorPtr oa = out, xin = xc;
    add_node(out, {xc}, [oa, xin]() {
      auto g = oa->grad;
      // broadcast g (right-aligned) against ones of x's shape: inserts a 1 at
      // the reduced dim (when keepdim) or left-pads (when dropped), then tiles
      auto ones_t = ones(xin->shape, xin->device);
      xin->add_grad_(reshape(mul(g, ones_t), xin->shape));
    });
  }
  return out;
}

TensorPtr sum_all(const TensorPtr& x) {
  TensorPtr cur = x;
  for (int64_t d = x->ndim() - 1; d >= 0; --d) cur = sum_dim(cur, 0, false);
  return cur;
}

TensorPtr mean_dim(const TensorPtr& x, int dim, bool keepdim) {
  int64_t d = dim < 0 ? dim + (int64_t)x->ndim() : dim;
  int64_t D = x->shape[d];
  return mul_scalar(sum_dim(x, dim, keepdim), 1.f / (float)D);
}

TensorPtr mean_all(const TensorPtr& x) {
  return div_scalar(sum_all(x), (float)x->numel());
}

TensorPtr max_dim(const TensorPtr& x, int dim, bool keepdim) {
  int64_t nd = x->ndim();
  if (dim < 0) dim += (int)nd;
  if (dim < 0 || dim >= nd) throw std::runtime_error("max: bad dim");
  auto xc = x->contiguous_op();
  int64_t outer, D, inner;
  decompose(xc->shape, dim, outer, D, inner);
  std::vector<int64_t> out_shape;
  for (int i = 0; i < nd; ++i) {
    if (i == dim) {
      if (keepdim) out_shape.push_back(1);
    } else {
      out_shape.push_back(xc->shape[i]);
    }
  }
  bool rg = needs_grad({xc});
  auto vals = new_out(out_shape, xc->device, rg);
  auto idxs = new_out(out_shape, xc->device, false, DType::Int64);
  if (xc->device == Device::CPU) {
    cpu_max_reduce(outer, D, inner, xc->fdata(), vals->fdata(), idxs->idata());
  } else {
    JT_CUDA_CALL(g_cuda.max_reduce(outer, D, inner, xc->fdata(), vals->fdata(), idxs->idata()));
  }
  if (rg) {
    TensorPtr va = vals, xin = xc, ix = idxs;
    int64_t o = outer, d = D, in = inner;
    add_node(vals, {xc}, [va, xin, ix, o, d, in]() {
      auto g = va->grad;
      auto dx = zeros(xin->shape, xin->device);
      if (xin->device == Device::CPU) {
        cpu_scatter_max_bwd(o, d, in, ix->idata(), g->fdata(), dx->fdata());
      } else {
        JT_CUDA_CALL(g_cuda.scatter_max_bwd(o, d, in, ix->idata(), g->fdata(), dx->fdata()));
      }
      xin->add_grad_(dx);
    });
  }
  return vals;
}

TensorPtr argmax_dim(const TensorPtr& x, int dim) {
  int64_t nd = x->ndim();
  if (dim < 0) dim += (int)nd;
  if (dim < 0 || dim >= nd) throw std::runtime_error("argmax: bad dim");
  auto xc = x->contiguous_op();
  int64_t outer, D, inner;
  decompose(xc->shape, dim, outer, D, inner);
  std::vector<int64_t> out_shape;
  for (int i = 0; i < nd; ++i)
    if (i != dim) out_shape.push_back(xc->shape[i]);
  auto idxs = new_out(out_shape, xc->device, false, DType::Int64);
  auto vals = new_out(out_shape, xc->device, false);
  if (xc->device == Device::CPU) {
    cpu_max_reduce(outer, D, inner, xc->fdata(), vals->fdata(), idxs->idata());
  } else {
    JT_CUDA_CALL(g_cuda.max_reduce(outer, D, inner, xc->fdata(), vals->fdata(), idxs->idata()));
  }
  return idxs;
}

// ---------------------------------------------------------------------------
// shape ops (views with grad tracking)
// ---------------------------------------------------------------------------
TensorPtr transpose(const TensorPtr& x, int d0, int d1) {
  int64_t nd = x->ndim();
  if (d0 < 0) d0 += (int)nd;
  if (d1 < 0) d1 += (int)nd;
  if (d0 < 0 || d1 < 0 || d0 >= nd || d1 >= nd)
    throw std::runtime_error("transpose: bad dims");
  auto out = std::make_shared<Tensor>();
  out->shape = x->shape;
  out->strides = x->strides;
  out->storage = x->storage;
  out->offset = x->offset;
  out->dtype = x->dtype;
  out->device = x->device;
  std::swap(out->shape[d0], out->shape[d1]);
  std::swap(out->strides[d0], out->strides[d1]);
  bool rg = grad_enabled() && x->requires_grad;
  out->requires_grad = rg;
  if (rg) {
    out->is_leaf = false;
    TensorPtr xin = x, oa = out;
    int dd0 = d0, dd1 = d1;
    add_node(out, {x}, [xin, oa, dd0, dd1]() {
      if (oa->grad) xin->add_grad_(transpose(oa->grad, dd0, dd1));
    });
  }
  return out;
}

TensorPtr reshape(const TensorPtr& x, std::vector<int64_t> shape) {
  int64_t n = numel_of(shape);
  if (n != x->numel())
    throw std::runtime_error("reshape: element count mismatch");
  TensorPtr base = x->is_contiguous() ? x : x->contiguous_op();
  auto out = std::make_shared<Tensor>();
  out->shape = std::move(shape);
  out->strides = contiguous_strides(out->shape);
  out->storage = base->storage;
  out->offset = base->offset;
  out->dtype = base->dtype;
  out->device = base->device;
  bool rg = grad_enabled() && base->requires_grad;
  out->requires_grad = rg;
  if (rg) {
    out->is_leaf = false;
    TensorPtr xin = x, oa = out;
    add_node(out, {x}, [xin, oa]() {
      if (oa->grad) xin->add_grad_(reshape(oa->grad, xin->shape));
    });
  }
  return out;
}

TensorPtr concat(const std::vector<TensorPtr>& xs, int dim) {
  if (xs.empty()) throw std::runtime_error("concat: empty list");
  for (auto& t : xs)
    if (t->device != xs[0]->device) throw std::runtime_error("concat: device mismatch");
  int64_t nd = xs[0]->ndim();
  if (dim < 0) dim += (int)nd;
  if (dim < 0 || dim >= nd) throw std::runtime_error("concat: bad dim");
  for (auto& t : xs)
    if (t->ndim() != nd) throw std::runtime_error("concat: ndim mismatch");
  std::vector<int64_t> out_shape = xs[0]->shape;
  int64_t total = 0;
  for (auto& t : xs) {
    for (int i = 0; i < nd; ++i) {
      if (i != dim && t->shape[i] != out_shape[i])
        throw std::runtime_error("concat: shape mismatch on non-concat dim");
    }
    total += t->shape[dim];
  }
  out_shape[dim] = total;

  std::vector<TensorPtr> pieces;
  pieces.reserve(xs.size());
  for (auto& t : xs) pieces.push_back(t->contiguous_op());
  bool rg = needs_grad(pieces);
  auto out = new_out(out_shape, xs[0]->device, rg);

  int64_t start = 0;
  for (auto& p : pieces) {
    int64_t len = p->shape[dim];
    int64_t dst_offset = start * out->strides[dim];
    int64_t total_n = p->numel();
    if (p->device == Device::CPU) {
      cpu_scatter_strided(out->fdata(), p->fdata(), out->strides.data(), p->shape.data(),
                          (int)nd, dst_offset);
    } else {
      JT_CUDA_CALL(g_cuda.scatter_strided(total_n, out->fdata(), p->fdata(), out->strides.data(),
                                          p->shape.data(), (int)nd, dst_offset));
    }
    start += len;
  }

  if (rg) {
    std::vector<TensorPtr> caps = pieces;
    TensorPtr oa = out;
    int dd = dim;
    add_node(out, pieces, [oa, caps, dd]() {
      auto g = oa->grad;
      int64_t s = 0;
      for (auto& p : caps) {
        int64_t len = p->shape[dd];
        if (p->requires_grad) p->add_grad_(slice(g, dd, s, len));
        s += len;
      }
    });
  }
  return out;
}

TensorPtr slice(const TensorPtr& x, int dim, int64_t start, int64_t length) {
  int64_t nd = x->ndim();
  if (dim < 0) dim += (int)nd;
  if (dim < 0 || dim >= nd) throw std::runtime_error("slice: bad dim");
  if (start < 0 || length < 0 || start + length > x->shape[dim])
    throw std::runtime_error("slice: out of bounds");
  auto out = std::make_shared<Tensor>();
  out->shape = x->shape;
  out->strides = x->strides;
  out->storage = x->storage;
  out->offset = x->offset + start * x->strides[dim];
  out->dtype = x->dtype;
  out->device = x->device;
  out->shape[dim] = length;
  bool rg = grad_enabled() && x->requires_grad;
  out->requires_grad = rg;
  if (rg) {
    out->is_leaf = false;
    TensorPtr xin = x, oa = out;
    int dd = dim;
    int64_t st = start;
    add_node(out, {x}, [xin, oa, dd, st]() {
      if (!oa->grad) return;
      auto g = oa->grad;
      auto dx = zeros(xin->shape, xin->device);
      int64_t total = g->numel();
      if (g->device == Device::CPU) {
        cpu_scatter_strided(dx->fdata(), g->fdata(), xin->strides.data(), g->shape.data(),
                            (int)g->ndim(), st * xin->strides[dd]);
      } else {
        JT_CUDA_CALL(g_cuda.scatter_strided(total, dx->fdata(), g->fdata(), xin->strides.data(),
                                            g->shape.data(), (int)g->ndim(),
                                            st * xin->strides[dd]));
      }
      xin->add_grad_(dx);
    });
  }
  return out;
}

// ---------------------------------------------------------------------------
// losses
// ---------------------------------------------------------------------------
TensorPtr softmax_xent(const TensorPtr& logits, const TensorPtr& targets) {
  if (logits->ndim() != 2)
    throw std::runtime_error("softmax_xent: logits must be 2D (N, V)");
  if (targets->dtype != DType::Int64 || targets->ndim() != 1 || targets->numel() != logits->shape[0])
    throw std::runtime_error("softmax_xent: targets must be int64 (N,)");
  if (logits->device != targets->device)
    throw std::runtime_error("softmax_xent: device mismatch");
  int64_t N = logits->shape[0], V = logits->shape[1];
  auto lc = logits->contiguous_op();
  auto tc = targets->contiguous_op();
  bool rg = needs_grad({lc});
  auto loss = new_out({}, lc->device, rg);
  TensorPtr dlogits;
  float inv = 1.f / (float)N;
  if (lc->device == Device::CPU) {
    cpu_cross_entropy(N, V, lc->fdata(), tc->idata(), loss->fdata(),
                      rg ? (dlogits = zeros(lc->shape, lc->device))->fdata() : nullptr, inv);
  } else {
    if (rg) dlogits = zeros(lc->shape, lc->device);
    JT_CUDA_CALL(g_cuda.cross_entropy(N, V, lc->fdata(), tc->idata(), loss->fdata(),
                                      rg ? dlogits->fdata() : nullptr, inv));
  }
  if (rg) {
    TensorPtr la = loss, lin = lc, dl = dlogits;
    add_node(loss, {lc}, [la, lin, dl]() {
      if (la->grad && dl) lin->add_grad_(dl);
    });
  }
  return loss;
}

TensorPtr mse_loss(const TensorPtr& pred, const TensorPtr& target) {
  if (pred->shape != target->shape)
    throw std::runtime_error("mse_loss: shape mismatch");
  auto d = sub(pred, target);
  return mean_all(mul(d, d));
}

// ---------------------------------------------------------------------------
// creation
// ---------------------------------------------------------------------------
TensorPtr zeros(std::vector<int64_t> shape, Device dev) {
  auto t = Tensor::create(std::move(shape), dev);
  t->zero_();
  return t;
}

TensorPtr ones(std::vector<int64_t> shape, Device dev) { return full(std::move(shape), 1.f, dev); }

TensorPtr full(std::vector<int64_t> shape, float v, Device dev) {
  auto t = Tensor::create(std::move(shape), dev);
  t->fill_(v);
  return t;
}

TensorPtr randn(std::vector<int64_t> shape, Device dev, float mean, float stdv) {
  auto t = Tensor::create(std::move(shape), dev);
  uint64_t seed = rng_seed_advance();
  if (dev == Device::CPU) {
    cpu_hash_randn(t->fdata(), t->numel(), seed, mean, stdv);
  } else {
    JT_CUDA_CALL(g_cuda.randn(t->numel(), seed, mean, stdv, t->fdata()));
  }
  return t;
}

TensorPtr rand(std::vector<int64_t> shape, Device dev, float lo, float hi) {
  auto t = Tensor::create(std::move(shape), dev);
  uint64_t seed = rng_seed_advance();
  if (dev == Device::CPU) {
    cpu_hash_rand(t->fdata(), t->numel(), seed, lo, hi);
  } else {
    JT_CUDA_CALL(g_cuda.rand_uniform(t->numel(), seed, lo, hi, t->fdata()));
  }
  return t;
}

TensorPtr arange(int64_t n, Device dev) {
  // integer indices (PyTorch semantics): consumed by embedding() etc.
  return iota_i64(n, dev);
}

TensorPtr iota_i64(int64_t n, Device dev) {
  auto t = Tensor::create({n}, dev, DType::Int64);
  std::vector<int64_t> h((size_t)n);
  for (int64_t i = 0; i < n; ++i) h[(size_t)i] = i;
  copy_bytes(t->raw(), h.data(), n * 8, dev, Device::CPU);
  return t;
}

TensorPtr from_host(const std::vector<float>& data, std::vector<int64_t> shape, Device dev) {
  if ((int64_t)data.size() != numel_of(shape))
    throw std::runtime_error("from_host: size mismatch");
  auto t = Tensor::create(std::move(shape), dev);
  copy_bytes(t->raw(), data.data(), (int64_t)data.size() * 4, dev, Device::CPU);
  return t;
}

TensorPtr from_host_i64(const std::vector<int64_t>& data, std::vector<int64_t> shape,
                        Device dev) {
  if ((int64_t)data.size() != numel_of(shape))
    throw std::runtime_error("from_host_i64: size mismatch");
  auto t = Tensor::create(std::move(shape), dev, DType::Int64);
  copy_bytes(t->raw(), data.data(), (int64_t)data.size() * 8, dev, Device::CPU);
  return t;
}

// ---------------------------------------------------------------------------
// device transfer / in-place
// ---------------------------------------------------------------------------
TensorPtr to_device(const TensorPtr& x, Device dev) {
  if (x->device == dev) return x;
  auto out = Tensor::create(x->shape, dev, x->dtype);
  copy_bytes(out->raw(), x->raw(), x->nbytes(), dev, x->device);
  return out;
}

void copy_inplace(const TensorPtr& dst, const TensorPtr& src) {
  if (dst->shape != src->shape)
    throw std::runtime_error("copy_inplace: shape mismatch");
  if (dst->device != src->device)
    throw std::runtime_error("copy_inplace: device mismatch");
  if (dst->dtype != src->dtype)
    throw std::runtime_error("copy_inplace: dtype mismatch");
  if (src->device == Device::CPU) {
    if (src->is_contiguous() && dst->is_contiguous()) {
      std::memcpy(dst->raw(), src->raw(), (size_t)dst->nbytes());
    } else if (dst->is_contiguous()) {
      // fdata() is already offset-adjusted; the kernels add `src_offset` again,
      // so pass 0 (the extra position within the passed pointer, not the view offset)
      cpu_gather_strided(dst->fdata(), src->fdata(), src->strides.data(), dst->shape.data(),
                         (int)dst->ndim(), 0);
    } else {
      cpu_scatter_strided(dst->fdata(), src->fdata(), dst->strides.data(), src->shape.data(),
                          (int)dst->ndim(), 0);
    }
  } else {
    JT_CUDA_CALL(g_cuda.gather_strided(dst->numel(), dst->fdata(), src->fdata(),
                                       src->strides.data(), dst->shape.data(), (int)dst->ndim(),
                                       0));
  }
}

void copy_scalar_inplace(const TensorPtr& dst, float v) { dst->fill_(v); }

}  // namespace jt
