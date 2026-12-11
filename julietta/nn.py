"""Neural-network modules for Julietta (PyTorch-like Module system)."""

import math

import julietta._core as _core
import julietta as jt


class Module:
    """Minimal PyTorch-style module base: parameter discovery, train/eval."""

    def __init__(self):
        self.training = True

    def forward(self, *args, **kwargs):
        raise NotImplementedError

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def parameters(self):
        seen = set()
        params = []

        def collect(obj):
            if isinstance(obj, jt.Tensor):
                if obj.requires_grad and id(obj) not in seen:
                    seen.add(id(obj))
                    params.append(obj)
            elif isinstance(obj, Module):
                for v in list(obj.__dict__.values()):
                    collect(v)
            elif isinstance(obj, (list, tuple)):
                for v in obj:
                    collect(v)
            elif isinstance(obj, dict):
                for v in obj.values():
                    collect(v)

        collect(self)
        return params

    def zero_grad(self):
        for p in self.parameters():
            p.zero_grad()

    def to(self, device):
        """Move every parameter/buffer to ``device`` (no-op if already there)."""

        def move(obj):
            if isinstance(obj, jt.Tensor):
                if obj.device == device:
                    return obj
                new = jt.from_numpy(obj.numpy(), device=device)
                new.requires_grad = obj.requires_grad
                return new
            if isinstance(obj, Module):
                for k, v in list(vars(obj).items()):
                    new = move(v)
                    if new is not v:
                        setattr(obj, k, new)
                return obj
            if isinstance(obj, list):
                out = [move(v) for v in obj]
                return out if any(a is not b for a, b in zip(out, obj)) else obj
            if isinstance(obj, tuple):
                out = tuple(move(v) for v in obj)
                return out if any(a is not b for a, b in zip(out, obj)) else obj
            if isinstance(obj, dict):
                out = {k: move(v) for k, v in obj.items()}
                return out if out is not obj else obj
            return obj

        move(self)
        return self

    def train(self, mode=True):
        _core.set_training(mode)
        self.training = mode
        for v in list(self.__dict__.values()):
            if isinstance(v, Module):
                v.train(mode)
            elif isinstance(v, (list, tuple)):
                for item in v:
                    if isinstance(item, Module):
                        item.train(mode)
        return self

    def eval(self):
        return self.train(False)

    def num_parameters(self):
        return sum(int(p.size) for p in self.parameters())


class Linear(Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        bound = 1.0 / math.sqrt(in_features)
        self.weight = jt.rand([out_features, in_features]) * (2 * bound) - bound
        self.weight.requires_grad = True
        if bias:
            self.bias = jt.zeros([out_features])
            self.bias.requires_grad = True
        else:
            self.bias = None

    def forward(self, x):
        return jt.linear(x, self.weight, self.bias)


class Embedding(Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.weight = jt.randn([num_embeddings, embedding_dim]) * 0.02
        self.weight.requires_grad = True

    def forward(self, indices):
        return jt.embedding(indices, self.weight)


class LayerNorm(Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.gamma = jt.ones([dim])
        self.gamma.requires_grad = True
        self.beta = jt.zeros([dim])
        self.beta.requires_grad = True

    def forward(self, x):
        return jt.layernorm(x, self.gamma, self.beta, self.eps)


class RMSNorm(Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.gamma = jt.ones([dim])
        self.gamma.requires_grad = True

    def forward(self, x):
        return jt.rmsnorm(x, self.gamma, self.eps)


class Dropout(Module):
    def __init__(self, p=0.5):
        super().__init__()
        self.p = p

    def forward(self, x):
        return jt.dropout(x, self.p, self.training)


def causal_mask(block_size, device):
    """Upper-triangular -1e9 causal mask, broadcast over (B, H, T, T)."""
    import numpy as np

    m = np.full((block_size, block_size), -1e9, dtype=np.float32)
    m[np.tril_indices(block_size)] = 0.0
    return jt.from_numpy(m, device=device)


class MultiHeadAttention(Module):
    def __init__(self, n_embd, n_head, dropout=0.0, block_size=1024):
        super().__init__()
        if n_embd % n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        self.n_embd = n_embd
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.attn_drop = dropout
        self.qkv = Linear(n_embd, 3 * n_embd, bias=True)
        self.proj = Linear(n_embd, n_embd, bias=True)
        self._mask = {}

    def forward(self, x):
        B, T, C = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
        H, E = self.n_head, self.head_dim
        qkv = self.qkv(x)  # (B, T, 3C)
        q = _core.slice(qkv, 2, 0, C)
        k = _core.slice(qkv, 2, C, C)
        v = _core.slice(qkv, 2, 2 * C, C)
        # (B, T, H, E) -> (B, H, T, E)
        q = _core.transpose(_core.reshape(q, [B, T, H, E]), 1, 2)
        k = _core.transpose(_core.reshape(k, [B, T, H, E]), 1, 2)
        v = _core.transpose(_core.reshape(v, [B, T, H, E]), 1, 2)
        att = jt.matmul(q, _core.transpose(k, -2, -1)) * (1.0 / math.sqrt(E))
        key = (T, x.device)
        if key not in self._mask:
            self._mask[key] = causal_mask(T, x.device)
        att = att + self._mask[key]  # broadcast (T, T)
        att = jt.softmax(att, -1)
        if self.attn_drop > 0 and self.training:
            att = jt.dropout(att, self.attn_drop, True)
        y = jt.matmul(att, v)                       # (B, H, T, E)
        y = _core.reshape(_core.transpose(y, 1, 2), [B, T, C])
        return self.proj(y)


class GELU(Module):
    def forward(self, x):
        return _core.gelu(x)


class MLP(Module):
    def __init__(self, n_embd, dropout=0.0):
        super().__init__()
        self.fc1 = Linear(n_embd, 4 * n_embd)
        self.fc2 = Linear(4 * n_embd, n_embd)
        self.drop = dropout

    def forward(self, x):
        h = _core.gelu(self.fc1(x))
        if self.drop > 0 and self.training:
            h = jt.dropout(h, self.drop, True)
        return self.fc2(h)


class TransformerBlock(Module):
    def __init__(self, n_embd, n_head, dropout=0.0, block_size=1024):
        super().__init__()
        self.ln1 = LayerNorm(n_embd)
        self.attn = MultiHeadAttention(n_embd, n_head, dropout, block_size)
        self.ln2 = LayerNorm(n_embd)
        self.mlp = MLP(n_embd, dropout)
        self.drop = dropout

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        if self.drop > 0 and self.training:
            x = jt.dropout(x, self.drop, True)
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(Module):
    """Decoder-only transformer (GPT-2 style, pre-LN)."""

    def __init__(self, vocab_size, n_embd=128, n_head=4, n_layer=4, block_size=128,
                 dropout=0.0):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_embd = n_embd
        self.n_head = n_head
        self.n_layer = n_layer
        self.block_size = block_size
        self.dropout = dropout
        self.tok_emb = Embedding(vocab_size, n_embd)
        self.pos_emb = Embedding(block_size, n_embd)
        self.blocks = [TransformerBlock(n_embd, n_head, dropout, block_size)
                       for _ in range(n_layer)]
        self.ln_f = LayerNorm(n_embd)
        self.head = Linear(n_embd, vocab_size, bias=False)

    def forward(self, idx):
        B, T = int(idx.shape[0]), int(idx.shape[1])
        if T > self.block_size:
            raise ValueError("sequence length {} > block_size {}".format(T, self.block_size))
        tok = self.tok_emb(idx)
        pos = self.pos_emb(_core.arange(T, idx.device))
        pos = _core.reshape(pos, [1, T, self.n_embd])
        x = tok + pos
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        return self.head(x)
