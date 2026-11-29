# OLMoE: Open Mixture-of-Experts Language Models:
# Paper: "OLMoE: Open Mixture-of-Experts Language Models" (Muennighoff et al., 2024)
# Link: https://arxiv.org/abs/2409.02060
# Code: https://github.com/allenai/OLMoE
#
# 1. Model (decoder-only sparse MoE transformer):
#     a. Token embedding.
#     b. Stack of transformer blocks, each with:
#        i.   RMSNorm
#        ii.  Multi-head attention with RoPE and QK-Norm (causal)
#        iii. RMSNorm
#        iv.  Dropless MoE feed-forward: router picks top-8 of 64 SwiGLU experts
#     c. Final RMSNorm + LM head.
# 2. TRAINING:
#     a. Next-token prediction (cross-entropy) on a tiny text corpus.
#     b. Auxiliary losses: load balancing (0.01) + router z-loss (0.001).
# 3. INFERENCE:
#     a. Autoregressive sampling, one token at a time.
import math  # for sqrt in attention scaling
import torch  # core tensor library
import torch.nn as nn  # neural network modules
import torch.nn.functional as F  # functional ops (softmax, silu, cross_entropy)
from tqdm import tqdm  # progress bar for training

# torch.device = where tensor operations will be performed (CPU or GPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------- RMSNorm ----------
# RMSNorm: normalize by root-mean-square, then apply a learnable scale.
# Unlike LayerNorm it does not subtract the mean; only rescales by RMS.
class RMSNorm(nn.Module):
    def __init__(self, s, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(s))
        self.eps = eps
    def forward(self, x):
        # x / (x * x).mean(-1, keepdim=True).add(self.e).sqrt() * self.w
        # Step 1: Square every element
        x_squared = x ** 2
        # Step 2: Calculate mean of squares along the last dimension
        mean_squared = x_squared.mean(dim=-1, keepdim=True)
        # Step 3: Calculate RMS
        rms = torch.sqrt(mean_squared + self.eps)
        # Step 4: Normalize input
        normalized_x = x / rms
        # Step 5: Apply learnable scale
        output = normalized_x * self.w
        return output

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


# ---------- Multi-Head Attention (causal, with QK-Norm) ----------
# OLMoE uses full multi-head attention (as many KV heads as query heads).
# QK-Norm: RMSNorm on the whole q and k projections before splitting heads;
# this keeps attention logits from growing too large during training.
class Attn(nn.Module):
    def __init__(self, dim, nh):
        super().__init__()
        self.nh, self.hd = nh, dim // nh
        self.wq = nn.Linear(dim, dim, bias=False); self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False); self.wo = nn.Linear(dim, dim, bias=False)
        self.qn = RMSNorm(dim); self.kn = RMSNorm(dim)  # QK-Norm

    def forward(self, x):
        b, t, d = x.shape
        q = self.qn(self.wq(x)).view(b, t, self.nh, self.hd).transpose(1, 2)  # (b, nh, t, hd)
        k = self.kn(self.wk(x)).view(b, t, self.nh, self.hd).transpose(1, 2)
        v = self.wv(x).view(b, t, self.nh, self.hd).transpose(1, 2)
        q, k = rope(q), rope(k)  # position-aware q,k
        s = (q @ k.transpose(-2, -1)) / math.sqrt(self.hd)  # scores
        m = torch.tril(torch.ones(t, t, device=x.device)).view(1, 1, t, t)  # causal mask
        a = F.softmax(s.masked_fill(m == 0, float("-inf")), -1)  # masked softmax
        return self.wo((a @ v).transpose(1, 2).contiguous().view(b, t, d))  # out proj


# ---------- SwiGLU Expert ----------
# Each OLMoE expert is a small SwiGLU FFN: (silu(gate) * up) then down.
# Experts are deliberately narrow (fine-grained) so many can be combined.
class Expert(nn.Module):
    def __init__(self, dim, h):
        super().__init__()
        self.a = nn.Linear(dim, h, bias=False); self.b = nn.Linear(h, dim, bias=False); self.c = nn.Linear(dim, h, bias=False)

    def forward(self, x):
        return self.b(F.silu(self.a(x)) * self.c(x))  # silu(gate)*up -> down


# ---------- Dropless Sparse Mixture of Experts ----------
# Router scores every expert, keeps the top-k per token, and runs only those.
# Dropless: no capacity factor, so every token is processed by exactly k experts.
# Also returns the two OLMoE auxiliary losses:
#   load balancing: E * sum(f_i * P_i), where f_i is the fraction of top-k
#     assignments to expert i and P_i is its mean router probability;
#   router z-loss: mean (logsumexp(logits))^2, which penalizes large logits.
class MoE(nn.Module):
    def __init__(self, dim, h, E=64, k=8):
        super().__init__()
        self.E, self.k = E, k  # num experts, top-k
        self.experts = nn.ModuleList([Expert(dim, h) for _ in range(E)])  # expert FFNs
        self.router = nn.Linear(dim, E, bias=False)  # learned router

    def forward(self, x):
        b, t, d = x.shape; xf = x.view(-1, d)  # flatten tokens
        logits = self.router(xf)  # (tokens, E)
        p = F.softmax(logits, -1)  # routing probabilities
        w, i = torch.topk(p, self.k, -1)  # top-k experts per token, no renorm
        out = torch.zeros_like(xf)  # accumulator
        for e in range(self.E):
            m = (i == e)
            if not m.any(): continue
            ti, sl = m.nonzero(as_tuple=True)  # token & slot idx
            out = out.index_add(0, ti, w[ti, sl].unsqueeze(-1) * self.experts[e](xf[ti]))  # run expert
        f = torch.bincount(i.flatten(), minlength=self.E).float() / (xf.shape[0] * self.k)  # load
        lb = self.E * (f * p.mean(0)).sum()  # load balancing loss
        z = torch.logsumexp(logits, -1).pow(2).mean()  # router z-loss
        return out.view(b, t, d), lb, z


# ---------- Transformer Block ----------
# Block: pre-norm attention + residual, then pre-norm MoE + residual.
class Block(nn.Module):
    def __init__(self, dim, nh, h, E, k):
        super().__init__()
        self.n1 = RMSNorm(dim); self.attn = Attn(dim, nh)  # norm + attn
        self.n2 = RMSNorm(dim); self.moe = MoE(dim, h, E, k)  # norm + MoE

    def forward(self, x):
        x = x + self.attn(self.n1(x))  # attention residual
        y, lb, z = self.moe(self.n2(x))  # MoE + aux losses
        return x + y, lb, z  # MoE residual


# ---------- OLMoE Model ----------
# Full model: embedding + stacked blocks + final norm + LM head.
class OLMoE(nn.Module):
    def __init__(self, vocab, dim=64, L=2, nh=4, h=32, E=64, k=8):
        super().__init__()
        self.tok = nn.Embedding(vocab, dim)
        self.blocks = nn.ModuleList([Block(dim, nh, h, E, k) for _ in range(L)])
        self.norm = RMSNorm(dim); self.head = nn.Linear(dim, vocab, bias=False)
        # OLMoE uses truncated normal init (std 0.02, cut off at 3 std)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02, a=-0.06, b=0.06)

    def forward(self, idx):
        x = self.tok(idx)  # embed
        lb = z = 0.0
        for blk in self.blocks:
            x, a, b = blk(x); lb = lb + a; z = z + b  # transformer blocks
        return self.head(self.norm(x)), lb / len(self.blocks), z / len(self.blocks)  # logits + aux


# ---------- Tiny text corpus ----------
# Small repeated corpus for character-level next-token training.
text = ("OLMoE is an open mixture of experts language model. "
        "It has seven billion parameters but activates only one billion per token. "
        "Each layer routes every token to the top eight of sixty four small experts. "
        "Dropless token choice routing keeps all tokens and balances the load. "
        "QK norm keeps attention logits stable during training. ") * 4

# character-level tokenizer: build char <-> id maps
chars = sorted(set(text)); stoi = {c: i for i, c in enumerate(chars)}; itos = {i: c for i, c in enumerate(chars)}
vocab = len(chars); data = torch.tensor([stoi[c] for c in text], dtype=torch.long, device=device)

if __name__ == "__main__":
    seq_len, batch_size, n_steps = 64, 16, 300  # hyperparameters
    model = OLMoE(vocab=vocab).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, eps=1e-8)  # OLMoE uses eps 1e-8

    for step in tqdm(range(n_steps), desc="training"):
        starts = torch.randint(0, len(data) - seq_len - 1, (batch_size,), device=device)
        x = torch.stack([data[s:s + seq_len] for s in starts]); y = torch.stack([data[s + 1:s + seq_len + 1] for s in starts])
        logits, lb, z = model(x)  # forward + router stats
        loss = F.cross_entropy(logits.reshape(-1, vocab), y.reshape(-1))  # next-token loss
        loss = loss + 0.01 * lb + 0.001 * z  # add auxiliary losses
        optimizer.zero_grad(); loss.backward(); optimizer.step()  # backprop
        if step % 50 == 0: tqdm.write(f"step {step:4d} | loss {loss.item():.4f} | lb {lb.item():.3f} | z {z.item():.3f}")

    @torch.no_grad()
    def generate(start="O", n=200, temperature=0.8):
        idx = torch.tensor([[stoi.get(start, 0)]], device=device); out = start
        for _ in range(n):
            logits = model(idx[:, -64:])[0][:, -1, :] / temperature; probs = F.softmax(logits, -1)
            nxt = torch.multinomial(probs, 1); idx = torch.cat([idx, nxt], 1); out += itos[nxt.item()]
        return out

    print("\n--- generated text ---"); print(generate())
