import math, torch, torch.nn as nn, torch.nn.functional as F
from tqdm import tqdm
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# kept for reference only: every usage below now calls torch.nn.RMSNorm(eps=1e-6)
# (there is no torch.nn.RoPE, so rope() below is still the one in use)
# class RMSNorm(nn.Module):
#     def __init__(self, s, eps=1e-6):
#         super().__init__()
#         self.w = nn.Parameter(torch.ones(s)); self.e = eps
#     def forward(self, x):
#         return x / (x * x).mean(-1, keepdim=True).add(self.e).sqrt() * self.w
def rope(x):
    b, h, t, d = x.shape; half = d // 2
    f = 1.0 / (10000.0 ** (torch.arange(0, half, device=x.device).float() / half))
    a = torch.outer(torch.arange(t, device=x.device).float(), f)
    c, s = a.cos()[None, None], a.sin()[None, None]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], -1)
class Attn(nn.Module):
    def __init__(self, dim, nh):
        super().__init__()
        self.nh, self.hd = nh, dim // nh
        self.wq = nn.Linear(dim, dim, bias=False); self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False); self.wo = nn.Linear(dim, dim, bias=False)
        # self.qn = RMSNorm(dim); self.kn = RMSNorm(dim)
        self.qn = nn.RMSNorm(dim, eps=1e-6); self.kn = nn.RMSNorm(dim, eps=1e-6)
    def forward(self, x):
        b, t, d = x.shape
        q = self.qn(self.wq(x)).view(b, t, self.nh, self.hd).transpose(1, 2)
        k = self.kn(self.wk(x)).view(b, t, self.nh, self.hd).transpose(1, 2)
        v = self.wv(x).view(b, t, self.nh, self.hd).transpose(1, 2)
        # no torch.nn.RoPE exists, so this stays hand-written
        q, k = rope(q), rope(k)
        s = (q @ k.transpose(-2, -1)) / math.sqrt(self.hd)
        m = torch.tril(torch.ones(t, t, device=x.device)).view(1, 1, t, t)
        a = F.softmax(s.masked_fill(m == 0, float("-inf")), -1)
        return self.wo((a @ v).transpose(1, 2).contiguous().view(b, t, d))
class Expert(nn.Module):
    def __init__(self, dim, h):
        super().__init__()
        self.a = nn.Linear(dim, h, bias=False); self.b = nn.Linear(h, dim, bias=False); self.c = nn.Linear(dim, h, bias=False)
    def forward(self, x):
        return self.b(F.silu(self.a(x)) * self.c(x))
class MoE(nn.Module):
    def __init__(self, dim, h, E=64, k=8):
        super().__init__()
        self.E, self.k = E, k
        self.experts = nn.ModuleList([Expert(dim, h) for _ in range(E)])
        self.router = nn.Linear(dim, E, bias=False)
    def forward(self, x):
        b, t, d = x.shape; xf = x.view(-1, d)
        logits = self.router(xf); p = F.softmax(logits, -1)
        w, i = torch.topk(p, self.k, -1)
        out = torch.zeros_like(xf)
        for e in range(self.E):
            m = (i == e)
            if not m.any(): continue
            ti, sl = m.nonzero(as_tuple=True)
            out = out.index_add(0, ti, w[ti, sl].unsqueeze(-1) * self.experts[e](xf[ti]))
        f = torch.bincount(i.flatten(), minlength=self.E).float() / (xf.shape[0] * self.k)
        lb = self.E * (f * p.mean(0)).sum()
        z = torch.logsumexp(logits, -1).pow(2).mean()
        return out.view(b, t, d), lb, z
class Block(nn.Module):
    def __init__(self, dim, nh, h, E, k):
        super().__init__()
        # self.n1 = RMSNorm(dim); self.attn = Attn(dim, nh)
        self.n1 = nn.RMSNorm(dim, eps=1e-6); self.attn = Attn(dim, nh)
        # self.n2 = RMSNorm(dim); self.moe = MoE(dim, h, E, k)
        self.n2 = nn.RMSNorm(dim, eps=1e-6); self.moe = MoE(dim, h, E, k)
    def forward(self, x):
        x = x + self.attn(self.n1(x))
        y, lb, z = self.moe(self.n2(x))
        return x + y, lb, z
class OLMoE(nn.Module):
    def __init__(self, vocab, dim=64, L=2, nh=4, h=32, E=64, k=8):
        super().__init__()
        self.tok = nn.Embedding(vocab, dim)
        self.blocks = nn.ModuleList([Block(dim, nh, h, E, k) for _ in range(L)])
        # self.norm = RMSNorm(dim); self.head = nn.Linear(dim, vocab, bias=False)
        self.norm = nn.RMSNorm(dim, eps=1e-6); self.head = nn.Linear(dim, vocab, bias=False)
        for m in self.modules():
            if isinstance(m, nn.Linear): nn.init.trunc_normal_(m.weight, std=0.02, a=-0.06, b=0.06)
    def forward(self, idx):
        x = self.tok(idx); lb = z = 0.0
        for blk in self.blocks:
            x, a, b = blk(x); lb = lb + a; z = z + b
        return self.head(self.norm(x)), lb / len(self.blocks), z / len(self.blocks)
text = ("OLMoE is an open mixture of experts language model. " "It has seven billion parameters but activates only one billion per token. " "Each layer routes every token to the top eight of sixty four small experts. " "Dropless token choice routing keeps all tokens and balances the load. " "QK norm keeps attention logits stable during training. ") * 4
chars = sorted(set(text)); stoi = {c: i for i, c in enumerate(chars)}; itos = {i: c for i, c in enumerate(chars)}
vocab = len(chars); data = torch.tensor([stoi[c] for c in text], dtype=torch.long, device=device)
if __name__ == "__main__":
    seq_len, batch_size, n_steps = 64, 16, 300
    model = OLMoE(vocab=vocab).to(device); optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, eps=1e-8)
    for step in tqdm(range(n_steps), desc="training"):
        starts = torch.randint(0, len(data) - seq_len - 1, (batch_size,), device=device)
        x = torch.stack([data[s:s + seq_len] for s in starts]); y = torch.stack([data[s + 1:s + seq_len + 1] for s in starts])
        logits, lb, z = model(x)
        loss = F.cross_entropy(logits.reshape(-1, vocab), y.reshape(-1)) + 0.01 * lb + 0.001 * z
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        if step % 50 == 0: tqdm.write(f"step {step:4d} | loss {loss.item():.4f} | lb {lb.item():.3f} | z {z.item():.3f}")
    @torch.no_grad()
    def generate(start="O", n=200, temperature=0.8):
        idx = torch.tensor([[stoi.get(start, 0)]], device=device); out = start
        for _ in range(n):
            logits = model(idx[:, -64:])[0][:, -1, :] / temperature; probs = F.softmax(logits, -1)
            nxt = torch.multinomial(probs, 1); idx = torch.cat([idx, nxt], 1); out += itos[nxt.item()]
        return out
    print("\n--- generated text ---"); print(generate())
