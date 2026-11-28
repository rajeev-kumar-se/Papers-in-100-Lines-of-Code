# PAN 2: a general-purpose world model (Generative Latent Prediction).
# Paper: https://arxiv.org/abs/2507.05169 (Critique of World Models)
# Code:  https://github.com/ifm-ai/PAN2
# Model: https://huggingface.co/IFM/PAN2
#
# A 29B pixel-latent video DiT. Wan 2.2 VAE latents (48 channels, 16x spatial /
# 4x temporal) are cut into [1, 2, 2] patches. Frozen Qwen3.5-9B states are
# projected to 4096-d, refined by a 4-block caption encoder, and concatenated
# with the video tokens. 44 dual-stream joint-attention blocks then predict the
# flow-matching velocity. Each block keeps separate video/text QKV, output and
# FFN weights but runs one attention over the joint sequence.
#
# Conditioning is channel concatenation: 48 noisy + 48 clean + 1 mask = 97 input
# channels, so text-to-video and image-to-video share one model. Sampling is a
# deterministic Euler solver on a shifted sigma grid (50 steps, shift 9, CFG 2.5).
#
# This file mirrors the released dense inference path. The packed training path
# (varlen attention, context parallelism, Muon) is intentionally omitted; dense
# masked SDPA replaces FlashAttention-4, with the same math.
#
# Training and sampling, in the same shape as a DDPM outline:
#
# 1. NOISE SCHEDULE (rectified flow / flow matching)
#     sigma        = noise level, 1 -> 0
#     shift(s)     = 9 * s / (1 + 8 * s)      # concentrate steps near high noise
#     x_sigma      = (1 - sigma) * x0 + sigma * eps
#     v            = eps - x0                 # velocity target
#
# 2. TRAINING:
#     a. Load a video chunk and its precomputed caption.
#     b. Encode the video:
#        x0 = (VAE.encode(video) - mean) / std   # [48, T, H/16, W/16]
#     c. Encode the caption span (frozen Qwen3.5-9B):
#        text_states, text_mask = Qwen(caption)  # <= 1536 tokens
#     d. Build the conditioning channels:
#        cond = 0, cond_mask = 0                 # text-to-video
#        with probability 0.3:
#            cond[:, :, :1] = x0[:, :, :1]       # image-to-video
#            cond_mask[:, :, :1] = 1
#     e. With probability 0.05, drop the caption (CFG training).
#     f. Sample sigma and shift it:
#        sigma ~ flow_schedule()
#        sigma = shift(sigma)
#     g. Sample Gaussian noise:
#        eps ~ N(0, I)
#     h. Build the noisy latent:
#        x_sigma = (1 - sigma) * x0 + sigma * eps
#     i. Predict the velocity:
#        v_pred = PAN2(concat(x_sigma, cond, cond_mask),
#                      sigma * 1000, text_states, text_mask)
#     j. Flow-matching loss:
#        L = MSE(v_pred, eps - x0)
#     k. Update (Muon, lr 2e-5, grad clip 1.0):
#        optimizer.step()
#
# 3. SAMPLING:
#     a. Encode the negative and positive prompts:
#        text, text_mask = Qwen([negative, prompt])
#     b. Start from Gaussian noise:
#        x ~ N(0, I)                             # [1, 48, T, H/16, W/16]
#     c. Build the conditioning channels (zero for text-to-video):
#        cond = 0, cond_mask = 0
#        if reference image:
#            cond[:, :, :1] = reference
#            cond_mask[:, :, :1] = 1
#     d. Build the shifted sigma grid (1 -> 0, 50 steps):
#        sigmas = shift(linspace(1, 0, 51))
#     e. For i = 0 to 49:
#        i.   Duplicate the batch for CFG:
#             x_in = concat(x, x)
#        ii.  Predict velocity:
#             v = PAN2(concat(x_in, cond, cond_mask),
#                      sigmas[i] * 1000, text, text_mask)
#        iii. Combine:
#             v = v_neg + 2.5 * (v_pos - v_neg)
#        iv.  Euler step:
#             x = x + v * (sigmas[i+1] - sigmas[i])
#     f. Denormalize and decode:
#        video = VAE.decode(x * std + mean)
#     g. Return video in [0, 1].
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# Released 29B architecture (config/sft_29B_720p.yaml).
HIDDEN, HEADS, LAYERS = 4096, 32, 44
PATCH, IN_CHANNELS, OUT_CHANNELS = (1, 2, 2), 97, 48
ROPE_AXES, ROPE_THETA, TEMPORAL_SCALE = (16, 56, 56), 256.0, 16 / 24
TEXT_DIM, TEXT_SKIP_LAYERS, TEXT_MAX_TOKENS = 4096, 2, 1536
CAPTION_LAYERS, CAPTION_RATIO = 4, 4.0
VIDEO_MLP_RATIO, TEXT_MLP_RATIO = 8.0, 4.0


class RMSNorm(nn.Module):
    """Normalize in fp32, round back to the input dtype, then apply the scale."""

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x.to(dtype) * self.weight


class AdaLN(nn.Module):
    """SiLU -> Linear to `chunks * dim`, zero-initialized (identity at init)."""

    def __init__(self, dim, chunks):
        super().__init__()
        self.act = nn.SiLU()
        self.linear = nn.Linear(dim, chunks * dim)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, emb):
        return self.linear(self.act(emb))


def modulate(x, shift, scale):
    """x * (1 + scale) + shift, with per-sample shift/scale of shape [B, C]."""
    return x * (1 + scale[:, None]) + shift[:, None]


def gate(x, g):
    """Scale [B, L, C] by a per-sample gate [B, C]."""
    return x * g[:, None]


class GELUMLP(nn.Module):
    """GELU(tanh) feed-forward with biases, used by the joint blocks."""

    def __init__(self, dim, hidden):
        super().__init__()
        self.up = nn.Linear(dim, hidden)
        self.down = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.down(F.gelu(self.up(x), approximate="tanh"))


class SwiGLU(nn.Module):
    """Bias-free w2(w3(x) * silu(w1(x))), used by the caption encoder."""

    def __init__(self, dim, hidden):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.w3 = nn.Linear(dim, hidden, bias=False)
        self.w2 = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        return self.w2(self.w3(x) * F.silu(self.w1(x)))


class CaptionBlock(nn.Module):
    """Pre-norm self-attention + SwiGLU, with per-head RMS q/k norm."""

    def __init__(self, dim, heads, ratio=CAPTION_RATIO, eps=1e-5):
        super().__init__()
        self.heads = heads
        self.norm1 = RMSNorm(dim, eps)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.q_norm = RMSNorm(dim // heads, eps)
        self.k_norm = RMSNorm(dim // heads, eps)
        self.out = nn.Linear(dim, dim, bias=False)
        self.norm2 = RMSNorm(dim, eps)
        self.ffn = SwiGLU(dim, int(dim * ratio))

    def forward(self, x, mask):
        b, length, _ = x.shape
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        q = self.q_norm(q.view(b, length, self.heads, -1)).transpose(1, 2)
        k = self.k_norm(k.view(b, length, self.heads, -1)).transpose(1, 2)
        v = v.view(b, length, self.heads, -1).transpose(1, 2)
        attn_mask = None if mask is None else mask[:, None, None, :]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        if mask is not None:
            y = y * mask[:, None, :, None]
        y = y.transpose(1, 2).reshape(b, length, -1)
        x = x + self.out(y)
        return x + self.ffn(self.norm2(x))


def rope_tables(grid, axes=ROPE_AXES, theta=ROPE_THETA,
                temporal_scale=TEMPORAL_SCALE, device="cuda"):
    """3-D RoPE tables for a (t, h, w) grid, tokens in row-major order."""
    coords = [axis.reshape(-1) for axis in torch.meshgrid(
        *[torch.arange(n, dtype=torch.float32, device=device) for n in grid],
        indexing="ij")]
    cosines, sines = [], []
    for i, dim in enumerate(axes):
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device).float() / dim))
        positions = coords[i] * (temporal_scale if i == 0 else 1.0)
        angles = torch.outer(positions, inv_freq)
        cosines.append(angles.cos().repeat_interleave(2, dim=1))
        sines.append(angles.sin().repeat_interleave(2, dim=1))
    return torch.cat(cosines, dim=1), torch.cat(sines, dim=1)


def apply_rope(x, cos, sin):
    """Rotate adjacent channel pairs in fp32, then cast back to x's dtype."""
    x32 = x.float()
    pairs = x32.unflatten(-1, (-1, 2))
    rotated = torch.stack((-pairs[..., 1], pairs[..., 0]), dim=-1).flatten(-2)
    return (x32 * cos[:, None] + rotated * sin[:, None]).type_as(x)


class JointBlock(nn.Module):
    """Dual-stream joint attention: separate video/text weights, one attention."""

    def __init__(self, dim, heads, video_ratio=VIDEO_MLP_RATIO,
                 text_ratio=TEXT_MLP_RATIO):
        super().__init__()
        self.heads = heads
        self.pre_norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.video_qkv = nn.Linear(dim, 3 * dim)
        self.text_qkv = nn.Linear(dim, 3 * dim)
        self.video_q_norm = RMSNorm(dim // heads)
        self.video_k_norm = RMSNorm(dim // heads)
        self.text_q_norm = RMSNorm(dim // heads)
        self.text_k_norm = RMSNorm(dim // heads)
        self.video_out = nn.Linear(dim, dim)
        self.text_out = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.video_ffn = GELUMLP(dim, int(dim * video_ratio))
        self.text_ffn = GELUMLP(dim, int(dim * text_ratio))
        self.video_mod = AdaLN(dim, 6)
        # Text modulation is timestep-independent: one learned 6-way vector.
        self.text_mod = nn.Parameter(torch.zeros(6 * dim))

    def _qkv(self, x, proj, q_norm, k_norm):
        b, length, _ = x.shape
        q, k, v = proj(x).chunk(3, dim=-1)
        q = q_norm(q.view(b, length, self.heads, -1))
        k = k_norm(k.view(b, length, self.heads, -1))
        return q, k, v.view(b, length, self.heads, -1)

    def forward(self, x, vec, text_len, rope, text_mask):
        video, text = x[:, :-text_len], x[:, -text_len:]
        v_shift, v_scale, v_gate, v_shift2, v_scale2, v_gate2 = \
            self.video_mod(vec).chunk(6, dim=-1)
        t_shift, t_scale, t_gate, t_shift2, t_scale2, t_gate2 = \
            self.text_mod.view(1, 6, -1).expand(x.shape[0], -1, -1).unbind(1)

        vq, vk, vv = self._qkv(modulate(self.pre_norm(video), v_shift, v_scale),
                               self.video_qkv, self.video_q_norm, self.video_k_norm)
        tq, tk, tv = self._qkv(modulate(self.pre_norm(text), t_shift, t_scale),
                               self.text_qkv, self.text_q_norm, self.text_k_norm)
        vq, vk = apply_rope(vq, *rope), apply_rope(vk, *rope)

        q = torch.cat([vq, tq], dim=1).transpose(1, 2)
        k = torch.cat([vk, tk], dim=1).transpose(1, 2)
        v = torch.cat([vv, tv], dim=1).transpose(1, 2)
        mask = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        if text_mask is not None:
            mask = F.pad(text_mask.bool(), (video.shape[1], 0), value=True)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None, :])
        y = (y * mask[:, None, :, None]).transpose(1, 2).flatten(2)

        n_video = video.shape[1]
        video = video + gate(self.video_out(y[:, :n_video]), v_gate)
        text = text + gate(self.text_out(y[:, n_video:]), t_gate)
        video = video + gate(self.video_ffn(modulate(self.norm2(video), v_shift2, v_scale2)), v_gate2)
        text = text + gate(self.text_ffn(modulate(self.norm2(text), t_shift2, t_scale2)), t_gate2)
        return torch.cat([video, text], dim=1)


class PatchEmbed(nn.Module):
    """Stride-equals-kernel Conv3d from latent channels to token width."""

    def __init__(self, in_channels=IN_CHANNELS, dim=HIDDEN, patch=PATCH):
        super().__init__()
        self.patch = tuple(patch)
        self.proj = nn.Conv3d(in_channels, dim, kernel_size=self.patch,
                              stride=self.patch)
        nn.init.xavier_uniform_(self.proj.weight.view(dim, -1))
        nn.init.zeros_(self.proj.bias)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class TimestepEncoder(nn.Module):
    """Sinusoidal (cos, sin) embedding -> SiLU MLP, in the model width."""

    def __init__(self, dim, channels=256, max_period=10000):
        super().__init__()
        self.channels, self.max_period = channels, max_period
        self.register_buffer("freqs", self._make_freqs(None))
        self.in_proj = nn.Linear(channels, dim)
        self.act = nn.SiLU()
        self.out_proj = nn.Linear(dim, dim)
        nn.init.normal_(self.in_proj.weight, std=0.02)
        nn.init.normal_(self.out_proj.weight, std=0.02)

    def _make_freqs(self, device):
        # Kept in fp32: a bf16 copy would put a phase error on high frequencies.
        half = self.channels // 2
        exponent = -math.log(self.max_period) * torch.arange(half, dtype=torch.float32)
        return torch.exp(exponent / half).to(device)

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse)
        self.freqs = self._make_freqs(self.freqs.device)
        return self

    def forward(self, timestep):
        angles = timestep[:, None].float() * self.freqs
        sample = torch.cat([angles.cos(), angles.sin()], dim=-1)
        return self.out_proj(self.act(self.in_proj(sample.to(self.in_proj.weight.dtype))))


class OutputHead(nn.Module):
    """AdaLN-modulated LayerNorm and the projection back to latent patches."""

    def __init__(self, dim, patch, out_channels):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.proj = nn.Linear(dim, math.prod(patch) * out_channels)
        nn.init.kaiming_normal_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self.modulation = AdaLN(dim, 2)

    def forward(self, x, emb):
        shift, scale = self.modulation(emb).chunk(2, dim=-1)
        return self.proj(modulate(self.norm(x), shift, scale))


def unpatchify(x, grid, patch, out_channels):
    """[N, t*h*w, C*pt*ph*pw] -> [N, C, t*pt, h*ph, w*pw]."""
    t, h, w = grid
    pt, ph, pw = patch
    b = x.shape[0]
    x = x.view(b, t, h, w, out_channels, pt, ph, pw)
    return x.permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(
        b, out_channels, t * pt, h * ph, w * pw)


class PAN2(nn.Module):
    """The perceptual-reasoning backbone: video + text -> latent velocity."""

    def __init__(self, hidden=HIDDEN, heads=HEADS, layers=LAYERS,
                 text_dim=TEXT_DIM, patch=PATCH, in_channels=IN_CHANNELS,
                 out_channels=OUT_CHANNELS, video_ratio=VIDEO_MLP_RATIO,
                 text_ratio=TEXT_MLP_RATIO, caption_layers=CAPTION_LAYERS,
                 caption_ratio=CAPTION_RATIO, rope_axes=ROPE_AXES,
                 rope_theta=ROPE_THETA, temporal_scale=TEMPORAL_SCALE):
        super().__init__()
        self.patch = tuple(patch)
        self.out_channels = out_channels
        self.rope_axes, self.rope_theta = tuple(rope_axes), rope_theta
        self.temporal_scale = temporal_scale
        self.patch_embed = PatchEmbed(in_channels, hidden, patch)
        self.cap_embedder = nn.Sequential(
            RMSNorm(text_dim, eps=1e-5), nn.Linear(text_dim, hidden))
        self.caption_encoder = nn.ModuleList(
            [CaptionBlock(hidden, heads, caption_ratio) for _ in range(caption_layers)])
        self.timestep_encoder = TimestepEncoder(hidden)
        self.blocks = nn.ModuleList(
            [JointBlock(hidden, heads, video_ratio, text_ratio) for _ in range(layers)])
        self.output_head = OutputHead(hidden, patch, out_channels)
        # Checkpoints store (3, hidden); only row 0 is added to caption tokens.
        self.text_type_embedding = nn.Parameter(torch.zeros(3, hidden))

    def encode_text(self, text_states, text_mask):
        x = self.cap_embedder(text_states)
        if text_mask is not None:
            # Keep the first caption position visible even for an empty caption.
            mask = text_mask.bool() | (torch.arange(
                text_mask.shape[1], device=text_mask.device) == 0)
        else:
            mask = None
        for block in self.caption_encoder:
            x = block(x, mask)
        return x + self.text_type_embedding[0]

    def forward(self, latents, timestep, text_states, text_mask=None):
        grid = tuple(size // patch for size, patch in zip(latents.shape[2:], self.patch))
        video = self.patch_embed(latents)
        emb = self.timestep_encoder(timestep)
        text = self.encode_text(text_states, text_mask)
        hidden = torch.cat([video, text], dim=1)
        rope = rope_tables(grid, self.rope_axes, self.rope_theta,
                           self.temporal_scale, latents.device)
        for block in self.blocks:
            hidden = block(hidden, emb, text.shape[1], rope, text_mask)
        velocity = self.output_head(hidden[:, :video.shape[1]], emb)
        return unpatchify(velocity, grid, self.patch, self.out_channels)


class QwenTextEncoder(nn.Module):
    """Frozen Qwen3.5-9B with its last two layers and final norm removed.

    The full templated prompt goes through Qwen; only the caption span after the
    user-turn header is kept, matching the packed training loader.
    """

    SYSTEM = ("You are a helpful assistant. Generate the video with the "
              "following instructions.")
    HEADER = "<|im_start|>user\n"

    def __init__(self, path="Qwen/Qwen3.5-9B", skip_layers=TEXT_SKIP_LAYERS,
                 max_tokens=TEXT_MAX_TOKENS, device="cuda"):
        super().__init__()
        from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer
        config = AutoConfig.from_pretrained(path)
        config.text_config.num_hidden_layers -= skip_layers
        self.tokenizer = AutoTokenizer.from_pretrained(path, padding_side="right")
        full = AutoModelForImageTextToText.from_pretrained(
            path, config=config, dtype=torch.bfloat16, device_map=device)
        self.model = full.model.language_model
        del full.model.visual, full.lm_head
        self.model.norm = nn.Identity()
        self.model.requires_grad_(False).eval()
        self.max_tokens = max_tokens
        self.prefix = self._prefix_len()

    def _chat(self, text):
        return [{"role": "system", "content": self.SYSTEM},
                {"role": "user", "content": text or " "}]

    def _tokenize(self, text, max_length):
        return self.tokenizer.apply_chat_template(
            self._chat(text), add_generation_prompt=True, tokenize=True,
            return_dict=True, truncation=True, max_length=max_length,
            return_tensors="pt")["input_ids"][0]

    def _prefix_len(self):
        ids = self._tokenize("probe", 256).tolist()
        header = self.tokenizer(self.HEADER, add_special_tokens=False)["input_ids"]
        for i in range(len(ids) - len(header) + 1):
            if ids[i:i + len(header)] == header:
                return i + len(header)
        raise ValueError("user-turn header not found in the templated prompt")

    @torch.no_grad()
    def forward(self, prompts):
        rows = [self._tokenize(p, self.prefix + self.max_tokens) for p in prompts]
        length = max(len(row) for row in rows)
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id
        ids = torch.full((len(rows), length), pad_id, dtype=torch.long)
        mask = torch.zeros((len(rows), length), dtype=torch.long)
        for i, row in enumerate(rows):
            ids[i, :len(row)] = row
            mask[i, :len(row)] = 1
        ids, mask = ids.to(self.model.device), mask.to(self.model.device)
        hidden = self.model(input_ids=ids, attention_mask=mask,
                            use_cache=False).last_hidden_state
        return hidden[:, self.prefix:].to(self.model.dtype), mask[:, self.prefix:]


def shifted_sigmas(steps, shift):
    """Euler noise levels from 1 to 0, warped by shift * s / (1 + (shift - 1) * s)."""
    grid = torch.linspace(1, 0, steps + 1)
    return grid if shift == 1.0 else shift * grid / (1 + (shift - 1) * grid)


@torch.no_grad()
def generate(model, encoder, prompt, height=704, width=1248, frames=241,
             steps=50, shift=9.0, guidance=2.5, seed=42, negative="",
             reference=None, device="cuda"):
    """Text-to-video (or image-to-video with a normalized reference latent).

    Returns normalized Wan 2.2 latents [1, 48, T, H/16, W/16]; see `decode`.
    """
    text, text_mask = encoder([negative, prompt])
    grid = ((frames - 1) // 4 + 1, height // 16, width // 16)
    generator = torch.Generator("cpu").manual_seed(seed)
    x = torch.randn((1, model.out_channels, *grid), generator=generator,
                    dtype=torch.bfloat16).to(device)
    cond = torch.zeros((1, model.out_channels, *grid), device=device)
    cond_mask = torch.zeros((1, 1, *grid), device=device)
    if reference is not None:
        known = min(reference.shape[2], grid[0])
        cond[:, :, :known] = reference[:, :, :known]
        cond_mask[:, :, :known] = 1.0

    sigmas = shifted_sigmas(steps, shift)
    for i in range(steps):
        x_in = torch.cat([x, x])
        cond_in = torch.cat([cond, cond]).to(x_in.dtype)
        mask_in = torch.cat([cond_mask, cond_mask]).to(x_in.dtype)
        timestep = (sigmas[i] * 1000).to(device).expand(2)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            velocity = model(torch.cat([x_in, cond_in, mask_in], dim=1),
                             timestep, text, text_mask)
        v_neg, v_pos = velocity.chunk(2)
        velocity = v_neg + guidance * (v_pos - v_neg)
        if reference is not None and guidance > 1:
            # The image-aligned latent frame keeps the positive prediction only.
            velocity[:, :, :1] = v_pos[:, :, :1]
        x = x.float() + velocity.float() * (sigmas[i + 1] - sigmas[i]).to(device)
    return x


def decode(latents, model_id="Wan-AI/Wan2.2-TI2V-5B-Diffusers", device="cuda"):
    """Denormalize and decode latents with the Wan 2.2 VAE -> [0, 1] video."""
    from diffusers import AutoencoderKLWan
    vae = AutoencoderKLWan.from_pretrained(
        model_id, subfolder="vae", torch_dtype=torch.bfloat16).to(device)
    mean = torch.tensor(vae.config.latents_mean, device=device,
                        dtype=torch.bfloat16).view(1, -1, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std, device=device,
                       dtype=torch.bfloat16).view(1, -1, 1, 1, 1)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        pixels = vae.decode(latents * std + mean).sample
    return (pixels.mul(0.5).add(0.5).clamp(0, 1).cpu().float())
