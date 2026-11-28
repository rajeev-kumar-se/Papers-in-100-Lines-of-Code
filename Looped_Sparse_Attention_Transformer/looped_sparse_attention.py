# Looped Sparse-Attention Transformer (LT2-sparse style):
# Idea from "LT2: Linear-Time Looped Transformers" (Deng et al., 2026)
# Link: https://arxiv.org/html/2605.20670
# https://www.youtube.com/watch?v=gefa1ke2MgU
# https://www.youtube.com/watch?v=lhXH5QtciDs
# https://www.youtube.com/watch?v=Z_ikDlimN6A
# 1. Model:
#     a. Token embedding + RoPE.
#     b. One shared transformer block (sliding-window attention + SwiGLU FFN).
#     c. Apply the SAME block T times (looped recurrence) -> receptive field grows.
#     d. Final RMSNorm + LM head.
# 2. TRAINING:
#     a. Next-token prediction (cross-entropy) on a tiny text corpus.
# 3. INFERENCE:
#     a. Autoregressive sampling, one token at a time.
import math, torch, torch.nn as nn, torch.nn.functional as F
from tqdm import tqdm

# device = CPU or GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# RMSNorm: normalize by RMS, then learnable scale
class RMSNorm(nn.Module):
    def __init__(self, s, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(s)); self.e = eps
    def forward(self, x):
        return x / (x * x).mean(-1, keepdim=True).add(self.e).sqrt() * self.w

# RoPE: rotate q/k by position-dependent angles
def rope(x):
    b, h, t, d = x.shape; half = d // 2
    f = 1.0 / (10000.0 ** (torch.arange(0, half, device=x.device).float() / half))
    a = torch.outer(torch.arange(t, device=x.device).float(), f)
    c, s = a.cos()[None, None], a.sin()[None, None]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], -1)

# Sliding-window causal attention: token i attends to last W tokens
class WindowAttn(nn.Module):
    def __init__(self, dim, nh, W):
        super().__init__()
        self.nh, self.hd, self.W = nh, dim // nh, W
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)
    def forward(self, x):
        b, t, d = x.shape
        q = self.wq(x).view(b, t, self.nh, self.hd).transpose(1, 2)
        k = self.wk(x).view(b, t, self.nh, self.hd).transpose(1, 2)
        v = self.wv(x).view(b, t, self.nh, self.hd).transpose(1, 2)
        q, k = rope(q), rope(k)
        s = (q @ k.transpose(-2, -1)) / math.sqrt(self.hd)  # scores
        # causal + sliding window mask
        idx = torch.arange(t, device=x.device)
        diff = idx[:, None] - idx[None, :]  # (t, t)
        allowed = (diff >= 0) & (diff < self.W)  # within window & causal
        m = allowed.view(1, 1, t, t)
        a = F.softmax(s.masked_fill(~m, float("-inf")), -1)
        return self.wo((a @ v).transpose(1, 2).contiguous().view(b, t, d))

# SwiGLU FFN
class FFN(nn.Module):
    def __init__(self, dim, h):
        super().__init__()
        self.a = nn.Linear(dim, h, bias=False); self.b = nn.Linear(h, dim, bias=False); self.c = nn.Linear(dim, h, bias=False)
    def forward(self, x):
        return self.b(F.silu(self.a(x)) * self.c(x))

# One shared transformer block (attention + FFN)
class Block(nn.Module):
    def __init__(self, dim, nh, W, h):
        super().__init__()
        self.n1 = RMSNorm(dim); self.attn = WindowAttn(dim, nh, W)
        self.n2 = RMSNorm(dim); self.ffn = FFN(dim, h)
    def forward(self, x):
        x = x + self.attn(self.n1(x))
        x = x + self.ffn(self.n2(x))
        return x

# Looped model: apply the SAME block T times
class LoopedSparse(nn.Module):
    def __init__(self, vocab, dim=64, nh=4, W=8, h=128, T=4):
        super().__init__()
        self.T = T
        self.tok = nn.Embedding(vocab, dim)
        self.block = Block(dim, nh, W, h)  # shared block
        self.norm = RMSNorm(dim)
        self.head = nn.Linear(dim, vocab, bias=False)
    def forward(self, idx):
        x = self.tok(idx)
        for _ in range(self.T):  # looped recurrence
            x = self.block(x)
        return self.head(self.norm(x))

# tiny text corpus
text = ("Looped transformers reuse one block many times. "
        "Sparse sliding-window attention keeps cost linear. "
        "Looping expands the receptive field over steps. ") * 6

# char tokenizer
chars = sorted(set(text)); stoi = {c: i for i, c in enumerate(chars)}; itos = {i: c for i, c in enumerate(chars)}
vocab = len(chars); data = torch.tensor([stoi[c] for c in text], dtype=torch.long, device=device)

if __name__ == "__main__":
    seq_len, batch_size, n_steps = 64, 16, 300
    model = LoopedSparse(vocab=vocab).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for step in tqdm(range(n_steps), desc="training"):
        starts = torch.randint(0, len(data) - seq_len - 1, (batch_size,), device=device)
        x = torch.stack([data[s:s + seq_len] for s in starts]); y = torch.stack([data[s + 1:s + seq_len + 1] for s in starts])
        loss = F.cross_entropy(model(x).reshape(-1, vocab), y.reshape(-1))
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        if step % 50 == 0: tqdm.write(f"step {step:4d} | loss {loss.item():.4f}")
    @torch.no_grad()
    def generate(start="L", n=200, temperature=0.8):
        idx = torch.tensor([[stoi.get(start, 0)]], device=device); out = start
        for _ in range(n):
            logits = model(idx[:, -64:])[:, -1, :] / temperature; probs = F.softmax(logits, -1)
            nxt = torch.multinomial(probs, 1); idx = torch.cat([idx, nxt], 1); out += itos[nxt.item()]
        return out
    print("\n--- generated text ---"); print(generate())