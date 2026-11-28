# PAN 2 world model: 29B pixel-latent video DiT. Code: github.com/ifm-ai/PAN2
# GLP paper: arxiv.org/abs/2507.05169 -- weights: huggingface.co/IFM/PAN2
import math, torch, torch.nn as nn, torch.nn.functional as F
from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer

DIM, HEADS, LAYERS = 4096, 32, 44
PATCH, CIN, COUT = (1, 2, 2), 97, 48
AXES, THETA, TSCALE = (16, 56, 56), 256.0, 16 / 24
TDIM, SKIP, TMAX, CAPL, CAPR, VR, TR = 4096, 2, 1536, 4, 4.0, 8.0, 4.0

class RMS(nn.Module):
    def __init__(self, d, eps=1e-6): super().__init__(); self.e, self.w = eps, nn.Parameter(torch.ones(d))
    def forward(self, x): dt = x.dtype; x = x.float(); return (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.e)).to(dt) * self.w

class Ada(nn.Module):
    def __init__(self, d, n):
        super().__init__(); self.a, self.l = nn.SiLU(), nn.Linear(d, n * d); nn.init.zeros_(self.l.weight); nn.init.zeros_(self.l.bias)
    def forward(self, e): return self.l(self.a(e))

def mod(x, s, c): return x * (1 + c[:, None]) + s[:, None]
def gate(x, g): return x * g[:, None]

class MLP(nn.Module):
    def __init__(self, d, h): super().__init__(); self.u, self.d = nn.Linear(d, h), nn.Linear(h, d)
    def forward(self, x): return self.d(F.gelu(self.u(x), approximate="tanh"))

class Swi(nn.Module):
    def __init__(self, d, h): super().__init__(); self.a, self.b, self.c = nn.Linear(d, h, bias=False), nn.Linear(d, h, bias=False), nn.Linear(h, d, bias=False)
    def forward(self, x): return self.c(self.b(x) * F.silu(self.a(x)))

class Cap(nn.Module):
    def __init__(self, d, nh, r=CAPR, eps=1e-5):
        super().__init__(); self.h = nh; self.n1, self.n2 = RMS(d, eps), RMS(d, eps); self.qkv, self.o = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        self.qn, self.kn, self.f = RMS(d // nh, eps), RMS(d // nh, eps), Swi(d, int(d * r))
    def forward(self, x, m):
        b, l, _ = x.shape; q, k, v = self.qkv(self.n1(x)).chunk(3, -1)
        q = self.qn(q.view(b, l, self.h, -1)).transpose(1, 2); k = self.kn(k.view(b, l, self.h, -1)).transpose(1, 2); v = v.view(b, l, self.h, -1).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=None if m is None else m[:, None, None, :])
        if m is not None: y = y * m[:, None, :, None]
        x = x + self.o(y.transpose(1, 2).reshape(b, l, -1)); return x + self.f(self.n2(x))

def rope(grid, axes=AXES, theta=THETA, ts=TSCALE, device="cuda"):
    co = [a.reshape(-1) for a in torch.meshgrid(*[torch.arange(n, dtype=torch.float32, device=device) for n in grid], indexing="ij")]; cs, ss = [], []
    for i, d in enumerate(axes):
        inv = 1.0 / (theta ** (torch.arange(0, d, 2, device=device).float() / d)); a = torch.outer(co[i] * (ts if i == 0 else 1.0), inv)
        cs.append(a.cos().repeat_interleave(2, 1)); ss.append(a.sin().repeat_interleave(2, 1))
    return torch.cat(cs, 1), torch.cat(ss, 1)

def rope_apply(x, c, s):
    dt = x.dtype; x = x.float(); p = x.unflatten(-1, (-1, 2)); r = torch.stack((-p[..., 1], p[..., 0]), -1).flatten(-2)
    return (x * c[:, None] + r * s[:, None]).to(dt)

class Joint(nn.Module):
    def __init__(self, d, nh, vr=VR, tr=TR):
        super().__init__(); self.h = nh; self.pn, self.n2 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6), nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.vq, self.tq = nn.Linear(d, 3 * d), nn.Linear(d, 3 * d); self.vqn, self.vkn, self.tqn, self.tkn = (RMS(d // nh) for _ in range(4))
        self.vo, self.tout = nn.Linear(d, d), nn.Linear(d, d); self.vf, self.tf = MLP(d, int(d * vr)), MLP(d, int(d * tr))
        self.vm, self.tm = Ada(d, 6), nn.Parameter(torch.zeros(6 * d))
    def qkv(self, x, p, qn, kn):
        b, l, _ = x.shape; q, k, v = p(x).chunk(3, -1); return qn(q.view(b, l, self.h, -1)), kn(k.view(b, l, self.h, -1)), v.view(b, l, self.h, -1)
    def forward(self, x, e, lt, r, tm):
        v, t = x[:, :-lt], x[:, -lt:]; a = self.vm(e).chunk(6, -1); b = self.tm.view(1, 6, -1).expand(x.shape[0], -1, -1).unbind(1)
        vq, vk, vv = self.qkv(mod(self.pn(v), a[0], a[1]), self.vq, self.vqn, self.vkn); tq, tk, tv = self.qkv(mod(self.pn(t), b[0], b[1]), self.tq, self.tqn, self.tkn)
        vq, vk = rope_apply(vq, *r), rope_apply(vk, *r); q = torch.cat([vq, tq], 1).transpose(1, 2); k = torch.cat([vk, tk], 1).transpose(1, 2); vv = torch.cat([vv, tv], 1).transpose(1, 2)
        m = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device) if tm is None else F.pad(tm.bool(), (v.shape[1], 0), value=True)
        y = F.scaled_dot_product_attention(q, k, vv, attn_mask=m[:, None, None, :]); y = (y * m[:, None, :, None]).transpose(1, 2).flatten(2)
        n = v.shape[1]; v = v + gate(self.vo(y[:, :n]), a[2]); t = t + gate(self.tout(y[:, n:]), b[2])
        v = v + gate(self.vf(mod(self.n2(v), a[3], a[4])), a[5]); t = t + gate(self.tf(mod(self.n2(t), b[3], b[4])), b[5])
        return torch.cat([v, t], 1)

class Patch(nn.Module):
    def __init__(self, cin=CIN, d=DIM, p=PATCH):
        super().__init__(); self.p = tuple(p); self.c = nn.Conv3d(cin, d, self.p, self.p); nn.init.xavier_uniform_(self.c.weight.view(d, -1)); nn.init.zeros_(self.c.bias)
    def forward(self, x): return self.c(x).flatten(2).transpose(1, 2)

class Time(nn.Module):
    def __init__(self, d, ch=256, mp=10000):
        super().__init__(); self.ch, self.mp = ch, mp; self.register_buffer("f", self.mk(None)); self.a, self.b = nn.Linear(ch, d), nn.Linear(d, d)
        nn.init.normal_(self.a.weight, std=0.02); nn.init.normal_(self.b.weight, std=0.02)
    def mk(self, dev): h = self.ch // 2; return torch.exp(-math.log(self.mp) * torch.arange(h, dtype=torch.float32) / h).to(dev)
    def _apply(self, fn, recurse=True): super()._apply(fn, recurse); self.f = self.mk(self.f.device); return self
    def forward(self, t):
        a = t[:, None].float() * self.f; return self.b(F.silu(self.a(torch.cat([a.cos(), a.sin()], -1).to(self.a.weight.dtype))))

class Head(nn.Module):
    def __init__(self, d, p, c):
        super().__init__(); self.n = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6); self.p = nn.Linear(d, math.prod(p) * c); nn.init.kaiming_normal_(self.p.weight); nn.init.zeros_(self.p.bias); self.m = Ada(d, 2)
    def forward(self, x, e): s, c = self.m(e).chunk(2, -1); return self.p(mod(self.n(x), s, c))

def unpatch(x, g, p, c):
    t, h, w = g; pt, ph, pw = p; b = x.shape[0]
    return x.view(b, t, h, w, c, pt, ph, pw).permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(b, c, t * pt, h * ph, w * pw)

class PAN2(nn.Module):
    def __init__(self, d=DIM, nh=HEADS, nl=LAYERS, td=TDIM, p=PATCH, cin=CIN, cout=COUT, vr=VR, tr=TR, cl=CAPL, cr=CAPR, axes=AXES, theta=THETA, ts=TSCALE):
        super().__init__(); self.p, self.cout, self.axes, self.theta, self.ts = tuple(p), cout, tuple(axes), theta, ts
        self.pe = Patch(cin, d, p); self.ce = nn.Sequential(RMS(td, 1e-5), nn.Linear(td, d)); self.cap = nn.ModuleList([Cap(d, nh, cr) for _ in range(cl)]); self.te = Time(d)
        self.blocks = nn.ModuleList([Joint(d, nh, vr, tr) for _ in range(nl)]); self.head = Head(d, p, cout); self.tt = nn.Parameter(torch.zeros(3, d))
    def encode(self, x, m):
        x = self.ce(x); mm = None if m is None else m.bool() | (torch.arange(m.shape[1], device=m.device) == 0)
        for b in self.cap: x = b(x, mm)
        return x + self.tt[0]
    def forward(self, x, t, txt, tm=None):
        g = tuple(s // p for s, p in zip(x.shape[2:], self.p)); v = self.pe(x); e = self.te(t); txt = self.encode(txt, tm); h = torch.cat([v, txt], 1)
        r = rope(g, self.axes, self.theta, self.ts, x.device)
        for b in self.blocks: h = b(h, e, txt.shape[1], r, tm)
        return unpatch(self.head(h[:, :v.shape[1]], e), g, self.p, self.cout)

class Qwen(nn.Module):
    SYS = "You are a helpful assistant. Generate the video with the following instructions."
    HDR = "<|im_start|>user\n"
    def __init__(self, path="Qwen/Qwen3.5-9B", skip=SKIP, mx=TMAX, dev="cuda"):
        super().__init__(); c = AutoConfig.from_pretrained(path); c.text_config.num_hidden_layers -= skip; self.tk = AutoTokenizer.from_pretrained(path, padding_side="right")
        full = AutoModelForImageTextToText.from_pretrained(path, config=c, dtype=torch.bfloat16, device_map=dev); self.m = full.model.language_model; del full.model.visual, full.lm_head
        self.m.norm = nn.Identity(); self.m.requires_grad_(False).eval(); self.mx, self.pfx = mx, self.prefix()
    def chat(self, s): return [{"role": "system", "content": self.SYS}, {"role": "user", "content": s or " "}]
    def tok(self, s, n): return self.tk.apply_chat_template(self.chat(s), add_generation_prompt=True, tokenize=True, return_dict=True, truncation=True, max_length=n, return_tensors="pt")["input_ids"][0]
    def prefix(self):
        ids = self.tok("probe", 256).tolist(); h = self.tk(self.HDR, add_special_tokens=False)["input_ids"]
        for i in range(len(ids) - len(h) + 1):
            if ids[i:i + len(h)] == h: return i + len(h)
        raise ValueError("user-turn header not found")
    @torch.no_grad()
    def forward(self, ps):
        rs = [self.tok(p, self.pfx + self.mx) for p in ps]; n = max(len(r) for r in rs); pad = self.tk.pad_token_id if self.tk.pad_token_id is not None else self.tk.eos_token_id
        ids = torch.full((len(rs), n), pad, dtype=torch.long); m = torch.zeros((len(rs), n), dtype=torch.long)
        for i, r in enumerate(rs): ids[i, :len(r)] = r; m[i, :len(r)] = 1
        ids, m = ids.to(self.m.device), m.to(self.m.device); h = self.m(input_ids=ids, attention_mask=m, use_cache=False).last_hidden_state
        return h[:, self.pfx:].to(self.m.dtype), m[:, self.pfx:]

def sigmas(n, shift):
    s = torch.linspace(1, 0, n + 1); return s if shift == 1 else shift * s / (1 + (shift - 1) * s)

@torch.no_grad()
def generate(model, enc, prompt, h=704, w=1248, frames=241, steps=50, shift=9.0, cfg=2.5, seed=42, neg="", ref=None, device="cuda"):
    txt, tm = enc([neg, prompt]); g = ((frames - 1) // 4 + 1, h // 16, w // 16); gen = torch.Generator("cpu").manual_seed(seed)
    x = torch.randn((1, model.cout, *g), generator=gen, dtype=torch.bfloat16).to(device); cond = torch.zeros((1, model.cout, *g), device=device); cm = torch.zeros((1, 1, *g), device=device)
    if ref is not None:
        k = min(ref.shape[2], g[0]); cond[:, :, :k] = ref[:, :, :k]; cm[:, :, :k] = 1
    ss = sigmas(steps, shift)
    for i in range(steps):
        xi = torch.cat([x, x]); ci = torch.cat([cond, cond]).to(xi.dtype); mi = torch.cat([cm, cm]).to(xi.dtype)
        with torch.autocast("cuda", dtype=torch.bfloat16): v = model(torch.cat([xi, ci, mi], 1), (ss[i] * 1000).to(device).expand(2), txt, tm)
        vn, vp = v.chunk(2); v = vn + cfg * (vp - vn)
        if ref is not None and cfg > 1: v[:, :, :1] = vp[:, :, :1]
        x = x.float() + v.float() * (ss[i + 1] - ss[i]).to(device)
    return x
