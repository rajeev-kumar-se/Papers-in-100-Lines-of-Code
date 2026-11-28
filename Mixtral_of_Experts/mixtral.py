# Mixtral of Experts:
# Paper: "Mixtral of Experts" (Jiang et al., 2024)
# Link: https://arxiv.org/abs/2401.04088
#
# 1. Model (sparse Mixture-of-Experts Transformer):
#     a. Token embedding.
#     b. Stack of transformer blocks, each with:
#        i.   RMSNorm
#        ii.  Grouped-Query Attention with RoPE (causal)
#        iii. RMSNorm
#        iv.  Sparse MoE feed-forward: router picks top-2 of N SwiGLU experts
# 2. TRAINING:
#     a. Next-token prediction (cross-entropy) on a tiny text corpus.
# 3. INFERENCE:
#     a. Autoregressive sampling, one token at a time.
import math  # for sqrt in attention scaling
import torch  # core tensor library
import torch.nn as nn  # neural network modules
import torch.nn.functional as F  # functional ops (softmax, silu, cross_entropy)
from tqdm import tqdm  # progress bar for training

# torch.device = where tensor operations will be performed (CPU or GPU)
# torch.cuda.is_available() = True only when a CUDA GPU is present.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------- RMSNorm ----------
# RMSNorm: normalize by root-mean-square, then apply a learnable scale.
# Unlike LayerNorm it does not subtract the mean; only rescales by RMS.
class RMSNorm(nn.Module):
    def __init__(self, s, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(s)); self.e = eps  # scale; epsilon avoids div-by-zero

    def forward(self, x):
        # mean of squares -> RMS -> normalize -> learnable scale
        return x / (x * x).mean(-1, keepdim=True).add(self.e).sqrt() * self.w


# ---------- Rotary Positional Embeddings (RoPE) ----------
# RoPE: rotate q and k by position-dependent angles so attention becomes
# position-aware. Applied to queries and keys only (not values).
def rope(x):
    b, h, t, d = x.shape; half = d // 2  # (batch, heads, seq, head_dim)
    f = 1.0 / (10000.0 ** (torch.arange(0, half, device=x.device).float() / half))  # freqs
    a = torch.outer(torch.arange(t, device=x.device).float(), f)  # (seq, half) angles
    c, s = a.cos()[None, None], a.sin()[None, None]  # broadcast over batch/heads
    x1, x2 = x[..., :half], x[..., half:]  # split head_dim
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], -1)  # 2D rotation


# ---------- Grouped-Query Attention (causal) ----------
# GQA: use fewer key/value heads than query heads to save memory/compute.
# Each KV head is shared by a group of query heads.
class Attn(nn.Module):
    def __init__(self, dim, nh, nkv):
        super().__init__()
        self.nh, self.hd, self.g = nh, dim // nh, nh // nkv
        self.wq = nn.Linear(dim, nh * (dim // nh), bias=False); self.wk = nn.Linear(dim, nkv * (dim // nh), bias=False)
        self.wv = nn.Linear(dim, nkv * (dim // nh), bias=False); self.wo = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        b, t, d = x.shape
        q = self.wq(x).view(b, t, self.nh, self.hd).transpose(1, 2)  # (b, nh, t, hd)
        kvh = self.nh // self.g
        k = self.wk(x).view(b, t, kvh, self.hd).transpose(1, 2); v = self.wv(x).view(b, t, kvh, self.hd).transpose(1, 2)
        q, k = rope(q), rope(k)  # position-aware q,k
        k, v = k.repeat_interleave(self.g, 1), v.repeat_interleave(self.g, 1)  # group repeat
        s = (q @ k.transpose(-2, -1)) / math.sqrt(self.hd)  # scores
        m = torch.tril(torch.ones(t, t, device=x.device)).view(1, 1, t, t)  # causal mask
        a = F.softmax(s.masked_fill(m == 0, float("-inf")), -1)  # masked softmax
        return self.wo((a @ v).transpose(1, 2).contiguous().view(b, t, d))  # out proj


# ---------- SwiGLU Expert ----------
# SwiGLU FFN: (silu(gate) * up) then down projection.
# Used by Mixtral for each expert.
class Expert(nn.Module):
    def __init__(self, dim, h):
        super().__init__()
        self.a = nn.Linear(dim, h, bias=False); self.b = nn.Linear(h, dim, bias=False); self.c = nn.Linear(dim, h, bias=False)

    def forward(self, x):
        return self.b(F.silu(self.a(x)) * self.c(x))  # silu(gate)*up -> down


# ---------- Sparse Mixture of Experts ----------
# MoE: router (gate) produces logits over experts; keep top-k per token;
# run only those experts and combine with normalized router weights.
class MoE(nn.Module):
    def __init__(self, dim, h, E=8, k=2):
        super().__init__()
        self.E, self.k = E, k  # num experts, top-k
        self.experts = nn.ModuleList([Expert(dim, h) for _ in range(E)])  # expert FFNs
        self.gate = nn.Linear(dim, E, bias=False)  # router

    def forward(self, x):
        b, t, d = x.shape; xf = x.view(-1, d)  # flatten tokens
        p = F.softmax(self.gate(xf), -1)  # router probs
        w, i = torch.topk(p, self.k, -1); w = w / w.sum(-1, keepdim=True)  # top-k + renorm
        out = torch.zeros_like(xf)  # accumulator
        for e in range(self.E):
            m = (i == e)
            if not m.any(): continue
            ti, sl = m.nonzero(as_tuple=True)  # token & slot idx
            out = out.index_add(0, ti, w[ti, sl].unsqueeze(-1) * self.experts[e](xf[ti]))  # run expert
        return out.view(b, t, d)  # reshape


# ---------- Transformer Block ----------
# Block: pre-norm attention + residual, then pre-norm MoE + residual.
class Block(nn.Module):
    def __init__(self, dim, nh, nkv, h, E, k):
        super().__init__()
        self.n1 = RMSNorm(dim); self.a = Attn(dim, nh, nkv)  # norm + attn
        self.n2 = RMSNorm(dim); self.m = MoE(dim, h, E, k)     # norm + MoE

    def forward(self, x):
        x = x + self.a(self.n1(x))  # attention residual
        x = x + self.m(self.n2(x))  # MoE residual
        return x


# ---------- Mixtral Model ----------
# Full model: embedding + stacked blocks + final norm + LM head.
class Mixtral(nn.Module):
    def __init__(self, vocab, dim=64, L=2, nh=4, nkv=2, h=128, E=8, k=2):
        super().__init__()
        self.tok = nn.Embedding(vocab, dim)
        self.blocks = nn.ModuleList([Block(dim, nh, nkv, h, E, k) for _ in range(L)])
        self.norm = RMSNorm(dim); self.head = nn.Linear(dim, vocab, bias=False)

    def forward(self, idx):
        x = self.tok(idx)  # embed
        for blk in self.blocks: x = blk(x)  # transformer blocks
        return self.head(self.norm(x))  # norm + vocab logits


# ---------- Tiny text corpus ----------
# Small repeated corpus for character-level next-token training.
text = ("Mixtral of experts is a sparse mixture of experts language model. "
        "It uses grouped query attention with rotary positional embeddings. "
        "Each transformer block replaces the dense feed forward network with "
        "a sparse mixture of experts where a router selects the top two experts "
        "out of eight for every token. This keeps inference cost low while "
        "increasing total parameter count. ") * 4

# character-level tokenizer: build char <-> id maps
chars = sorted(set(text)); stoi = {c: i for i, c in enumerate(chars)}; itos = {i: c for i, c in enumerate(chars)}
vocab = len(chars); data = torch.tensor([stoi[c] for c in text], dtype=torch.long, device=device)

if __name__ == "__main__":
    seq_len, batch_size, n_steps = 64, 16, 300  # hyperparameters
    model = Mixtral(vocab=vocab).to(device); optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)

    for step in tqdm(range(n_steps), desc="training"):
        starts = torch.randint(0, len(data) - seq_len - 1, (batch_size,), device=device)
        x = torch.stack([data[s:s + seq_len] for s in starts]); y = torch.stack([data[s + 1:s + seq_len + 1] for s in starts])
        loss = F.cross_entropy(model(x).reshape(-1, vocab), y.reshape(-1))  # forward
        optimizer.zero_grad(); loss.backward(); optimizer.step()  # backprop
        if step % 50 == 0: tqdm.write(f"step {step:4d} | loss {loss.item():.4f}")

    @torch.no_grad()
    def generate(start="M", n=200, temperature=0.8):
        idx = torch.tensor([[stoi.get(start, 0)]], device=device); out = start
        for _ in range(n):
            logits = model(idx[:, -64:])[:, -1, :] / temperature; probs = F.softmax(logits, -1)
            nxt = torch.multinomial(probs, 1); idx = torch.cat([idx, nxt], 1); out += itos[nxt.item()]
        return out

    print("\n--- generated text ---"); print(generate())