# P-JiT 21K: Training a Text-to-Image Model for $21K
# Paper: https://www.linum.ai/field-notes/pjit-21k
# Code:  https://github.com/Linum-AI/pjit-21k
#
# Pixel-space text-to-image DiT (no VAE). 32x32 RGB patches -> 1024-d bottleneck ->
# 2944-d tokens. Frozen Qwen3.5-4B features (layers 7/15/27, 3 x 2560 = 7680) and
# image tokens pass through 2 refiner blocks each, merge into one [image | text]
# stream, and 22 DiT blocks predict x0 directly.
#
# Training-only modules (off by default): PixelREPA after block 5, and pyramid
# readouts after blocks 10/16 (1/4 and 1/2 resolution).
# Sampling: 50 Euler steps + APG (scale 15, momentum -0.75, rescale 10), noise 4.
#
# This file mirrors the released code. The only substitution is dense masked SDPA
# for the official varlen attention kernel; the math is the same.
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

DIM, HEADS, LAYERS, FFN, RFFN, RANK = 2944, 23, 22, 7936, 4096, 256
TEXT_DIM, TEXT_LEN, PATCH, BOTTLENECK = 7680, 256, 32, 1024
READOUT_AT, READOUT_SCALES = (10, 16), (4, 2)
TEXT_LAYERS = (7, 15, 27)
REPA_DIM, REPA_HEADS, REPA_FFN, REPA_OUT = 2048, 16, 8192, 1024


class RMSNorm(nn.Module):
    """Normalize in fp32, round to the input dtype, then apply the fp32 gain."""
    def __init__(self, dim, eps=1e-6):
        super().__init__(); self.eps, self.weight = eps, nn.Parameter(torch.ones(dim))

    def forward(self, x):
        x32 = x.float()
        normed = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return normed.type_as(x) * self.weight


class SwiGLU(nn.Module):
    """w2(silu(w1 x) * w3 x), with w1/w3 packed into one Linear."""
    def __init__(self, dim, hidden, multiple_of=256):
        super().__init__()
        hidden = multiple_of * ((int(2 * hidden / 3) + multiple_of - 1) // multiple_of)
        self.w13 = nn.Linear(dim, 2 * hidden, bias=False)
        self.w2 = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        a, b = self.w13(x).chunk(2, dim=-1)
        return self.w2(F.silu(a) * b)


def rope_table(f, h, w, n_text, head_dim, scale=0.5, device="cuda"):
    """3-D RoPE: split the head into (T, H, W), H/W positions scaled by 0.5."""
    def freqs(dim, pos):
        inv = 1.0 / (10000.0 ** (torch.arange(0, dim, 2, device=device).float() / dim))
        return torch.outer(pos.float(), inv)

    dt, ds = head_dim - 4 * (head_dim // 6), 2 * (head_dim // 6)
    ft = freqs(dt, torch.arange(f, device=device))
    fh = freqs(ds, torch.arange(h, device=device) * scale)
    fw = freqs(ds, torch.arange(w, device=device) * scale)
    if f * h * w:
        img = torch.cat([
            ft.view(f, 1, 1, -1).expand(f, h, w, -1),
            fh.view(1, h, 1, -1).expand(f, h, w, -1),
            fw.view(1, 1, w, -1).expand(f, h, w, -1)], dim=-1).reshape(f * h * w, -1)
    else:
        img = torch.zeros(0, head_dim // 2, device=device)
    angles = torch.cat([img, torch.zeros(n_text, head_dim // 2, device=device)])
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin):
    """Rotate interleaved channel pairs; computed in fp32, returned in x's dtype."""
    dtype, (b, l, n, d) = x.dtype, x.shape
    x = x.float().view(b, l, n, d // 2, 2)
    c, s = cos.view(1, l, 1, d // 2), sin.view(1, l, 1, d // 2)
    out = torch.stack([x[..., 0] * c - x[..., 1] * s,
                       x[..., 0] * s + x[..., 1] * c], dim=-1).flatten(3)
    return out.to(dtype)


class Attn(nn.Module):
    """q/k RMSNorm, 3-D RoPE, per-head sigmoid gate."""
    def __init__(self, dim=DIM, num_heads=HEADS, eps=1e-6):
        super().__init__()
        self.num_heads, self.head_dim = num_heads, dim // num_heads
        self.q, self.k, self.v, self.o = (nn.Linear(dim, dim) for _ in range(4))
        self.norm_q, self.norm_k = RMSNorm(dim, eps), RMSNorm(dim, eps)
        self.gate_proj = nn.Linear(dim, num_heads)

    def forward(self, x, mask, rope):
        b, l, _ = x.shape
        not_valid = ~mask.unsqueeze(-1)
        q = self.norm_q(self.q(x).masked_fill(not_valid, 0.0)).view(b, l, self.num_heads, self.head_dim)
        k = self.norm_k(self.k(x).masked_fill(not_valid, 0.0)).view(b, l, self.num_heads, self.head_dim)
        v = self.v(x).masked_fill(not_valid, 0.0).view(b, l, self.num_heads, self.head_dim)
        q, k = apply_rope(q, *rope), apply_rope(k, *rope)
        y = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.to(q.dtype).transpose(1, 2),
            attn_mask=mask[:, None, None, :]).transpose(1, 2)
        gate = torch.sigmoid(self.gate_proj(x).masked_fill(not_valid, -1e4))
        return self.o((y * gate.unsqueeze(-1)).flatten(2)).masked_fill(not_valid, 0.0)


class Block(nn.Module):
    """Sandwich RMSNorm + low-rank AdaLN (scale-in / tanh gate-out, no shift)."""
    def __init__(self, ffn_dim, dim=DIM, num_heads=HEADS, rank=RANK, eps=1e-6):
        super().__init__()
        self.norm1, self.norm2 = RMSNorm(dim, eps), RMSNorm(dim, eps)
        self.attn = Attn(dim, num_heads, eps)
        self.post_norm1, self.post_norm2 = RMSNorm(dim, eps), RMSNorm(dim, eps)
        self.ffn = SwiGLU(dim, ffn_dim)
        self.adaln_up = nn.Linear(rank, 4 * dim)

    def forward(self, x, c, mask, rope):
        scale1, gate1, scale2, gate2 = self.adaln_up(c).unsqueeze(1).chunk(4, dim=-1)
        scale1, scale2 = 1.0 + scale1, 1.0 + scale2
        y = self.attn(self.norm1(x) * scale1, mask, rope)
        x = x + gate1.tanh() * (self.post_norm1(y) * mask.unsqueeze(-1))
        y = self.ffn(self.norm2(x) * scale2)
        return x + gate2.tanh() * (self.post_norm2(y) * mask.unsqueeze(-1))


class PatchEmbed(nn.Module):
    """Patchify into 1024 channels, then 1x1 conv up to 2944."""
    def __init__(self, in_ch=3, dim=DIM, patch=PATCH, bottleneck=BOTTLENECK):
        super().__init__()
        self.proj1 = nn.Conv3d(in_ch, bottleneck, (1, patch, patch), (1, patch, patch), bias=False)
        self.proj2 = nn.Conv3d(bottleneck, dim, 1)

    def forward(self, x):
        return self.proj2(self.proj1(x))


class Head(nn.Module):
    """AdaLN-modulated LayerNorm + Linear to patch pixels."""
    def __init__(self, dim=DIM, patch=PATCH, out_ch=3):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, patch * patch * out_ch)
        self.modulation = nn.Parameter(torch.zeros(1, 2, dim))

    def forward(self, x, e):
        shift, scale = (self.modulation + e[:, None]).chunk(2, dim=1)
        return self.proj(self.norm(x) * (1 + scale) + shift)


def unpatchify(x, f, h, w, patch=PATCH, out_ch=3):
    b = x.shape[0]
    x = x.view(b, f, h, w, 1, patch, patch, out_ch).permute(0, 7, 1, 4, 2, 5, 3, 6)
    return x.reshape(b, out_ch, f, h * patch, w * patch)


class AdapterBlock(nn.Module):
    """PixelREPA block: LayerNorm + standard 6-chunk AdaLN, no sandwich norm."""
    def __init__(self, dim=REPA_DIM, ffn_dim=REPA_FFN, num_heads=REPA_HEADS, eps=1e-6):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = Attn(dim, num_heads, eps)
        self.ffn = SwiGLU(dim, ffn_dim)
        self.modulation = nn.Parameter(torch.zeros(1, 6, dim))

    def forward(self, x, e, mask, rope):
        e = (self.modulation.to(e.dtype) + e).chunk(6, dim=1)
        y = self.attn(self.norm1(x) * (1 + e[1]) + e[0], mask, rope)
        x = x + y * e[2]
        y = self.ffn(self.norm2(x) * (1 + e[4]) + e[3])
        return x + (y * mask.unsqueeze(-1)) * e[5]


class PixelREPA(nn.Module):
    """Training-only adapter: mask 20% of image tokens, align the trunk to DINOv3-L."""
    def __init__(self, in_dim=DIM, dim=REPA_DIM, num_heads=REPA_HEADS,
                 ffn_dim=REPA_FFN, out_dim=REPA_OUT, mask_ratio=0.2, eps=1e-6):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.time_embed = nn.Sequential(nn.Linear(256, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_proj = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        self.blocks = nn.ModuleList([AdapterBlock(dim, ffn_dim, num_heads, eps) for _ in range(2)])
        self.head = nn.Sequential(
            nn.Linear(dim, dim), nn.LayerNorm(dim), nn.SiLU(), nn.Linear(dim, out_dim))
        self.mask_ratio = mask_ratio

    def forward(self, seq, mask, t, grid):
        f, h, w = grid; l_img = f * h * w
        x = self.in_proj(seq)
        keep = torch.rand(x.shape[0], l_img, device=x.device) >= self.mask_ratio
        x_img = torch.where(keep.unsqueeze(-1), x[:, :l_img], self.mask_token.to(x.dtype))
        x = torch.cat([x_img, x[:, l_img:]], dim=1)
        e = self.time_embed(timestep(t, 256).to(x.device, x.dtype))
        e = self.time_proj(e).unflatten(1, (6, x.shape[-1]))
        rope = rope_table(f, h, w, x.shape[1] - l_img, x.shape[-1] // REPA_HEADS, device=x.device)
        for blk in self.blocks:
            x = blk(x, e, mask, rope)
        return self.head(x[:, :l_img])


def timestep(t, dim=256):
    """Sinusoidal timestep embedding, computed in fp64 like the official code."""
    half = dim // 2
    pos = t.to(torch.float64)
    inv = torch.pow(10000.0, -torch.arange(half, device=t.device).to(pos) / half)
    a = torch.outer(pos, inv)
    return torch.cat([a.cos(), a.sin()], dim=-1).float()


class PJiT(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = PatchEmbed(3, DIM, PATCH, BOTTLENECK)
        self.time_embed = nn.Sequential(nn.Linear(256, DIM), nn.SiLU(), nn.Linear(DIM, DIM))
        self.image_adaln = nn.Sequential(nn.SiLU(), nn.Linear(DIM, RANK))
        self.text_adaln = nn.Sequential(nn.SiLU(), nn.Linear(DIM, RANK))
        self.text_proj = nn.Sequential(
            nn.Linear(TEXT_DIM, DIM, bias=False), nn.GELU(approximate="tanh"),
            nn.Linear(DIM, DIM, bias=False))
        self.image_refiner = nn.ModuleList([Block(RFFN, DIM, HEADS, RANK) for _ in range(2)])
        self.text_refiner = nn.ModuleList([Block(RFFN, DIM, HEADS, RANK) for _ in range(2)])
        self.blocks = nn.ModuleList([Block(FFN, DIM, HEADS, RANK) for _ in range(LAYERS)])
        self.head = Head(DIM, PATCH)
        self.readouts = nn.ModuleList([Head(DIM, PATCH // s) for s in READOUT_SCALES])
        self.pixel_repa = PixelREPA(DIM, REPA_DIM, REPA_HEADS, REPA_FFN, REPA_OUT)

    def forward(self, x, text, text_lens, t, training=False):
        f_in, h_in, w_in = x.shape[2:]
        pads = [(p - s % p) % p for s, p in zip((f_in, h_in, w_in), (1, PATCH, PATCH))]
        if any(pads):
            x = F.pad(x, (0, pads[2], 0, pads[1], 0, pads[0]))
        b = x.shape[0]
        x = self.patch_embed(x)
        f_p, h_p, w_p = x.shape[2:]
        img = x.flatten(2).transpose(1, 2)
        img_mask = torch.ones(b, img.shape[1], dtype=torch.bool, device=x.device)
        img = img.masked_fill(~img_mask.unsqueeze(-1), 0.0)
        txt = self.text_proj(text)
        l_txt = txt.shape[1]
        txt_mask = torch.arange(l_txt, device=x.device)[None] < text_lens[:, None]
        e = self.time_embed(timestep(t, 256).to(img.device, img.dtype))
        c_img, c_txt = self.image_adaln(e), self.text_adaln(e)
        head_dim = DIM // HEADS
        img_rope = rope_table(f_p, h_p, w_p, 0, head_dim, device=x.device)
        txt_rope = rope_table(0, 0, 0, l_txt, head_dim, device=x.device)
        for blk in self.image_refiner:
            img = blk(img, c_img, img_mask, img_rope)
        for blk in self.text_refiner:
            txt = blk(txt, c_txt, txt_mask, txt_rope)
        seq = torch.cat([img, txt], dim=1)
        mask = torch.cat([img_mask, txt_mask], dim=1)
        seq = seq.masked_fill(~mask.unsqueeze(-1), 0.0)
        rope = rope_table(f_p, h_p, w_p, l_txt, head_dim, device=x.device)
        repa, reads = None, []
        for i, blk in enumerate(self.blocks):
            seq = blk(seq, c_img, mask, rope)
            if training and i == 4:
                repa = self.pixel_repa(seq, mask, t, (f_p, h_p, w_p))
            if training and i + 1 in READOUT_AT:
                k = READOUT_AT.index(i + 1)
                reads.append(self.readouts[k](seq[:, :img.shape[1]], e))
        out = unpatchify(self.head(seq[:, :img.shape[1]], e), f_p, h_p, w_p, PATCH)
        out = out[:, :, :f_in, :h_in, :w_in]
        low = [unpatchify(r, f_p, h_p, w_p, PATCH // s)[:, :, :f_in, :h_in // s, :w_in // s]
               for r, s in zip(reads, READOUT_SCALES)]
        return out, repa, low


class QwenTextEncoder(nn.Module):
    """Frozen Qwen3.5-4B; concatenate full-attention layers 7, 15, 27 -> 7680-d."""
    def __init__(self, path="Qwen/Qwen3.5-4B", layers=TEXT_LAYERS,
                 max_len=TEXT_LEN, device="cuda"):
        super().__init__()
        self.layers, self.max_len = layers, max_len
        cfg = AutoConfig.from_pretrained(path)
        for i in layers:
            if cfg.text_config.layer_types[i] != "full_attention":
                raise ValueError(f"layer {i} is not a full-attention layer")
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForCausalLM.from_pretrained(
            path, torch_dtype=torch.bfloat16).eval().requires_grad_(False).to(device)

    @torch.no_grad()
    def forward(self, prompts):
        formatted = [self.tokenizer.apply_chat_template(
            [{"role": "user", "content": p}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False) for p in prompts]
        inp = self.tokenizer(
            formatted, return_tensors="pt", padding=True,
            truncation=True, max_length=self.max_len).to(self.model.device)
        h = self.model(**inp, output_hidden_states=True).hidden_states
        n = inp["attention_mask"].sum(1).tolist()
        out = torch.zeros(len(prompts), TEXT_LEN, TEXT_DIM,
                          device=self.model.device, dtype=torch.bfloat16)
        for j in range(len(prompts)):
            e = torch.cat([h[i + 1][j, :n[j]] for i in self.layers], dim=-1)
            out[j, :len(e)] = e
        return out, torch.tensor(n, device=self.model.device)


def project_orthogonal(v0, v1):
    """Remove from v0 its component parallel to v1 (per sample, in fp64)."""
    dtype = v0.dtype
    v0, v1 = v0.double(), v1.double()
    dims = list(range(1, v1.ndim))
    v1 = F.normalize(v1, dim=dims)
    parallel = (v0 * v1).sum(dim=dims, keepdim=True) * v1
    return (v0 - parallel).to(dtype)


@torch.no_grad()
def generate(model, encoder, prompt, height=1024, width=1024, steps=50,
             guidance=15.0, seed=0, device="cuda"):
    torch.manual_seed(seed)
    text, text_lens = encoder([prompt, ""])
    x = 4.0 * torch.randn(1, 3, 1, height, width, device=device)
    ts = torch.linspace(1.0, 0.0, steps + 1, device=device)
    t_int = (ts[:-1] * 1000).long()
    momentum = torch.zeros_like(x)
    for i in range(steps):
        t, t_next = ts[i], ts[i + 1]
        x_in = x.to(torch.bfloat16).float()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(x_in.repeat(2, 1, 1, 1, 1), text, text_lens,
                         t_int[i].expand(2))[0]
        pred_cond, pred_uncond = pred.chunk(2)
        v_cond = (x_in - pred_cond.float()) / t
        v_uncond = (x_in - pred_uncond.float()) / t
        momentum = (v_cond - v_uncond) - 0.75 * momentum.to(torch.bfloat16).float()
        norm = momentum.norm(p=2, dim=[1, 3, 4], keepdim=True)
        momentum = momentum * torch.minimum(torch.ones_like(momentum), 10.0 / norm)
        v = v_cond + guidance * project_orthogonal(momentum, v_cond)
        x_pred = x_in - t * v
        x = x + (t_next - t) * (x - x_pred) / t
    return ((x.clamp(-1, 1) + 1) / 2 * 255).round().to(torch.uint8)
