# P-JiT 21K: pixel-space text-to-image DiT (no VAE). Paper:
# https://www.linum.ai/field-notes/pjit-21k -- code: github.com/Linum-AI/pjit-21k
import math, torch, torch.nn as nn, torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
DIM, HEADS, LAYERS, FFN, RFFN, RANK = 2944, 23, 22, 7936, 4096, 256
TEXT_DIM, TEXT_LEN, PATCH, BOTTLENECK = 7680, 256, 32, 1024
READOUT_AT, READOUT_SCALES = (10, 16), (4, 2)
TEXT_LAYERS = (7, 15, 27)
REPA_DIM, REPA_HEADS, REPA_FFN, REPA_OUT = 2048, 16, 8192, 1024
class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6): super().__init__(); self.eps, self.w = eps, nn.Parameter(torch.ones(d))
    def forward(self, x): dt = x.dtype; x = x.float(); return (x*torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)).to(dt)*self.w
class SwiGLU(nn.Module):
    def __init__(self, d, h): super().__init__(); h = 256*((int(2*h/3) + 255)//256); self.a, self.b = nn.Linear(d, 2*h, bias=False), nn.Linear(h, d, bias=False)
    def forward(self, x): u, v = self.a(x).chunk(2, -1); return self.b(F.silu(u)*v)
def rope(f, h, w, n_text, hd, scale=0.5, device="cuda"):
    def ang(d, p): return torch.outer(p.float(), 1.0/(10000.0**(torch.arange(0, d, 2, device=device).float()/d)))
    dt, ds = hd - 4*(hd//6), 2*(hd//6); t, hh, ww = ang(dt, torch.arange(f, device=device)), ang(ds, torch.arange(h, device=device)*scale), ang(ds, torch.arange(w, device=device)*scale)
    img = torch.cat([t.view(f,1,1,-1).expand(f,h,w,-1), hh.view(1,h,1,-1).expand(f,h,w,-1), ww.view(1,1,w,-1).expand(f,h,w,-1)], -1).reshape(f*h*w, -1) if f*h*w else torch.zeros(0, hd//2, device=device)
    a = torch.cat([img, torch.zeros(n_text, hd//2, device=device)]); return a.cos(), a.sin()
def rope_apply(x, cos, sin):
    dt, (b, l, n, d) = x.dtype, x.shape; x = x.float().view(b, l, n, d//2, 2); c, s = cos.view(1,l,1,d//2), sin.view(1,l,1,d//2)
    return torch.stack([x[...,0]*c - x[...,1]*s, x[...,0]*s + x[...,1]*c], -1).flatten(3).to(dt)
class Attn(nn.Module):
    def __init__(self, d=DIM, nh=HEADS, eps=1e-6):
        super().__init__(); self.nh, self.hd = nh, d//nh; self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4)); self.nq, self.nk, self.gate = RMSNorm(d, eps), RMSNorm(d, eps), nn.Linear(d, nh)
    def forward(self, x, mask, rope):
        b, l, _ = x.shape; nv = ~mask.unsqueeze(-1)
        q = self.nq(self.q(x).masked_fill(nv, 0.)).view(b,l,self.nh,self.hd); k = self.nk(self.k(x).masked_fill(nv, 0.)).view(b,l,self.nh,self.hd); v = self.v(x).masked_fill(nv, 0.).view(b,l,self.nh,self.hd)
        q, k = rope_apply(q, *rope), rope_apply(k, *rope)
        y = F.scaled_dot_product_attention(q.transpose(1,2), k.transpose(1,2), v.to(q.dtype).transpose(1,2), attn_mask=mask[:,None,None,:]).transpose(1,2)
        g = torch.sigmoid(self.gate(x).masked_fill(nv, -1e4)); return self.o((y*g.unsqueeze(-1)).flatten(2)).masked_fill(nv, 0.)
class Block(nn.Module):
    def __init__(self, ffn=FFN, d=DIM, nh=HEADS, rank=RANK, eps=1e-6):
        super().__init__(); self.n1, self.n2, self.p1, self.p2 = (RMSNorm(d, eps) for _ in range(4)); self.attn, self.ffn, self.ada = Attn(d, nh, eps), SwiGLU(d, ffn), nn.Linear(rank, 4*d)
    def forward(self, x, c, mask, rope):
        s1, g1, s2, g2 = self.ada(c).unsqueeze(1).chunk(4, -1)
        x = x + g1.tanh()*(self.p1(self.attn(self.n1(x)*(1 + s1), mask, rope))*mask.unsqueeze(-1))
        return x + g2.tanh()*(self.p2(self.ffn(self.n2(x)*(1 + s2)))*mask.unsqueeze(-1))
class PatchEmbed(nn.Module):
    def __init__(self, cin=3, d=DIM, p=PATCH, b=BOTTLENECK): super().__init__(); self.a, self.b = nn.Conv3d(cin, b, (1,p,p), (1,p,p), bias=False), nn.Conv3d(b, d, 1)
    def forward(self, x): return self.b(self.a(x))
class Head(nn.Module):
    def __init__(self, d=DIM, p=PATCH, cout=3): super().__init__(); self.n, self.p, self.mod = nn.LayerNorm(d), nn.Linear(d, p*p*cout), nn.Parameter(torch.zeros(1,2,d))
    def forward(self, x, e): a, b = (self.mod + e[:,None]).chunk(2, 1); return self.p(self.n(x)*(1 + b) + a)
def unpatchify(x, f, h, w, p=PATCH, cout=3):
    b = x.shape[0]; return x.view(b,f,h,w,1,p,p,cout).permute(0,7,1,4,2,5,3,6).reshape(b,cout,f,h*p,w*p)
class AdapterBlock(nn.Module):
    def __init__(self, d=REPA_DIM, ffn=REPA_FFN, nh=REPA_HEADS, eps=1e-6):
        super().__init__(); self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d); self.attn, self.ffn = Attn(d, nh, eps), SwiGLU(d, ffn); self.mod = nn.Parameter(torch.zeros(1,6,d))
    def forward(self, x, e, mask, rope):
        e = (self.mod.to(e.dtype) + e).chunk(6, 1)
        x = x + self.attn(self.n1(x)*(1 + e[1]) + e[0], mask, rope)*e[2]
        return x + (self.ffn(self.n2(x)*(1 + e[4]) + e[3])*mask.unsqueeze(-1))*e[5]
class PixelREPA(nn.Module):
    def __init__(self, in_dim=DIM, d=REPA_DIM, nh=REPA_HEADS, ffn=REPA_FFN, out=REPA_OUT, eps=1e-6):
        super().__init__(); self.inp = nn.Linear(in_dim, d); self.mask = nn.Parameter(torch.zeros(1,1,d)); self.nh = nh
        self.te = nn.Sequential(nn.Linear(256,d), nn.SiLU(), nn.Linear(d,d)); self.tp = nn.Sequential(nn.SiLU(), nn.Linear(d,6*d))
        self.blocks = nn.ModuleList([AdapterBlock(d, ffn, nh, eps) for _ in range(2)]); self.head = nn.Sequential(nn.Linear(d,d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d,out))
    def forward(self, seq, mask, t, grid):
        f, h, w = grid; l = f*h*w; x = self.inp(seq); keep = torch.rand(x.shape[0], l, device=x.device) >= 0.2
        x = torch.cat([torch.where(keep.unsqueeze(-1), x[:, :l], self.mask.to(x.dtype)), x[:, l:]], 1)
        e = self.tp(self.te(timestep(t).to(x.device, x.dtype))).unflatten(1, (6, x.shape[-1]))
        for blk in self.blocks: x = blk(x, e, mask, rope(f,h,w,x.shape[1]-l,x.shape[-1]//self.nh,device=x.device))
        return self.head(x[:, :l])
def timestep(t, dim=256):
    half = dim//2; pos = t.to(torch.float64); inv = torch.pow(10000.0, -torch.arange(half, device=t.device).to(pos)/half); a = torch.outer(pos, inv)
    return torch.cat([a.cos(), a.sin()], -1).float()
class PJiT(nn.Module):
    def __init__(self):
        super().__init__(); self.pe = PatchEmbed(3, DIM, PATCH, BOTTLENECK); self.te = nn.Sequential(nn.Linear(256,DIM), nn.SiLU(), nn.Linear(DIM,DIM))
        self.ia, self.ta = nn.Sequential(nn.SiLU(), nn.Linear(DIM,RANK)), nn.Sequential(nn.SiLU(), nn.Linear(DIM,RANK))
        self.tp = nn.Sequential(nn.Linear(TEXT_DIM,DIM,bias=False), nn.GELU(approximate="tanh"), nn.Linear(DIM,DIM,bias=False))
        self.iref = nn.ModuleList([Block(RFFN, DIM, HEADS, RANK) for _ in range(2)]); self.tref = nn.ModuleList([Block(RFFN, DIM, HEADS, RANK) for _ in range(2)])
        self.blocks = nn.ModuleList([Block(FFN, DIM, HEADS, RANK) for _ in range(LAYERS)])
        self.head = Head(DIM, PATCH); self.read = nn.ModuleList([Head(DIM, PATCH//s) for s in READOUT_SCALES]); self.repa = PixelREPA(DIM, REPA_DIM, REPA_HEADS, REPA_FFN, REPA_OUT)
    def forward(self, x, text, lens, t, training=False):
        fi, hi, wi = x.shape[2:]; pads = [(p - s%p)%p for s,p in zip((fi,hi,wi),(1,PATCH,PATCH))]
        if any(pads): x = F.pad(x, (0,pads[2],0,pads[1],0,pads[0]))
        b = x.shape[0]; x = self.pe(x); f, h, w = x.shape[2:]
        img = x.flatten(2).transpose(1,2); im = torch.ones(b, img.shape[1], dtype=torch.bool, device=x.device); img = img.masked_fill(~im.unsqueeze(-1), 0.)
        txt = self.tp(text); lt = txt.shape[1]; tm = torch.arange(lt, device=x.device)[None] < lens[:,None]
        e = self.te(timestep(t).to(img.device, img.dtype)); ci, ct = self.ia(e), self.ta(e); hd = DIM//HEADS
        ir, tr = rope(f,h,w,0,hd,device=x.device), rope(0,0,0,lt,hd,device=x.device)
        for blk in self.iref: img = blk(img, ci, im, ir)
        for blk in self.tref: txt = blk(txt, ct, tm, tr)
        seq = torch.cat([img, txt], 1); mask = torch.cat([im, tm], 1); seq = seq.masked_fill(~mask.unsqueeze(-1), 0.)
        r = rope(f,h,w,lt,hd,device=x.device); repa, reads = None, []
        for i, blk in enumerate(self.blocks):
            seq = blk(seq, ci, mask, r)
            if training and i == 4: repa = self.repa(seq, mask, t, (f,h,w))
            if training and i + 1 in READOUT_AT: reads.append(self.read[READOUT_AT.index(i+1)](seq[:,:img.shape[1]], e))
        out = unpatchify(self.head(seq[:,:img.shape[1]], e), f,h,w,PATCH)[:,:,:fi,:hi,:wi]
        low = [unpatchify(q,f,h,w,PATCH//s)[:,:,:fi,:hi//s,:wi//s] for q,s in zip(reads, READOUT_SCALES)]
        return out, repa, low
class QwenTextEncoder(nn.Module):
    def __init__(self, path="Qwen/Qwen3.5-4B", layers=TEXT_LAYERS, max_len=TEXT_LEN, device="cuda"):
        super().__init__(); self.layers, self.max_len = layers, max_len; cfg = AutoConfig.from_pretrained(path)
        for i in layers:
            if cfg.text_config.layer_types[i] != "full_attention": raise ValueError(f"layer {i} is not full attention")
        self.tok = AutoTokenizer.from_pretrained(path); self.model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16).eval().requires_grad_(False).to(device)
    @torch.no_grad()
    def forward(self, prompts):
        fmt = [self.tok.apply_chat_template([{"role":"user","content":p}], tokenize=False, add_generation_prompt=True, enable_thinking=False) for p in prompts]
        inp = self.tok(fmt, return_tensors="pt", padding=True, truncation=True, max_length=self.max_len).to(self.model.device)
        hs = self.model(**inp, output_hidden_states=True).hidden_states; n = inp["attention_mask"].sum(1).tolist()
        out = torch.zeros(len(prompts), TEXT_LEN, TEXT_DIM, device=self.model.device, dtype=torch.bfloat16)
        for j in range(len(prompts)):
            e = torch.cat([hs[i+1][j, :n[j]] for i in self.layers], -1); out[j, :len(e)] = e
        return out, torch.tensor(n, device=self.model.device)
def orthogonal(v0, v1):
    dt = v0.dtype; v0, v1 = v0.double(), v1.double(); dims = list(range(1, v1.ndim)); v1 = F.normalize(v1, dim=dims)
    return (v0 - (v0*v1).sum(dim=dims, keepdim=True)*v1).to(dt)
@torch.no_grad()
def generate(model, enc, prompt, height=1024, width=1024, steps=50, guidance=15.0, seed=0, device="cuda"):
    torch.manual_seed(seed); text, lens = enc([prompt, ""]); x = 4.0*torch.randn(1,3,1,height,width,device=device)
    ts = torch.linspace(1,0,steps+1,device=device); ti = (ts[:-1]*1000).long(); mom = torch.zeros_like(x)
    for i in range(steps):
        t, tn = ts[i], ts[i+1]; xin = x.to(torch.bfloat16).float()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(xin.repeat(2,1,1,1,1), text, lens, ti[i].expand(2))[0]
        pc, pu = pred.chunk(2); vc, vu = (xin - pc.float())/t, (xin - pu.float())/t
        mom = (vc - vu) - 0.75*mom.to(torch.bfloat16).float(); mom = mom*torch.minimum(torch.ones_like(mom), 10.0/mom.norm(p=2, dim=[1,3,4], keepdim=True))
        xp = xin - t*(vc + guidance*orthogonal(mom, vc)); x = x + (tn - t)*(x - xp)/t
    return ((x.clamp(-1,1) + 1)/2*255).round().to(torch.uint8)
