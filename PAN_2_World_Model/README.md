# PAN 2: A General-Purpose World Model

Implementation in ~125 lines of code of the PAN 2 latent video diffusion transformer from
the Institute of Foundation Models at MBZUAI. The extra lines over 100 are the frozen
Qwen3.5-9B text encoder and the sampler/VAE helpers, which are part of the official
inference path.

- Model card: [IFM/PAN2](https://huggingface.co/IFM/PAN2)
- Official code: [ifm-ai/PAN2](https://github.com/ifm-ai/PAN2)
- GLP paper: [Critique of World Models](https://arxiv.org/abs/2507.05169)
- Diffusers pipeline: [PAN2](https://huggingface.co/docs/diffusers/main/en/api/pipelines/pan2)

*PAN Team, Institute of Foundation Models, MBZUAI* — `2026-11-05`

## Files

- `pan2.py` — commented implementation
- `pan2_100.py` — compact, no-comment version
- `requirements.txt`

## Architecture

PAN 2 is a 29B pixel-latent video diffusion transformer. A Wan 2.2 VAE compresses video to
48 channels with 16× spatial and 4× temporal compression; the transformer cuts those
latents into `(1, 2, 2)` patches and predicts the flow-matching velocity. Conditioning is
channel concatenation, so text-to-video and image-to-video share one model.

| Component | PAN 2 |
| --- | --- |
| Patch embedding | Conv3d `(1, 2, 2)` stride `(1, 2, 2)`, 97 → 4,096 |
| Trunk | 44 dual-stream joint-attention blocks, width 4,096, 32 heads × 128 |
| Block | shared affine-free LayerNorm, per-modality QKV / output / FFN, RMS q/k norm, 6-chunk adaLN for video, learned 6-chunk text modulation, GELU(tanh) FFN 32,768 video / 16,384 text |
| Caption refiner | RMSNorm + Linear 4,096 → 4,096, 4 pre-norm self-attention blocks, SwiGLU 4×, RMS q/k norm, learned text-type vector |
| Position | 3-D RoPE on `(16, 56, 56)` = 128 dims, theta 256, temporal positions × 16/24 |
| Conditioning | 48 noisy + 48 clean + 1 mask = 97 input channels, 48 output channels |
| Text encoder | frozen Qwen3.5-9B, last 2 layers and final norm removed, 1,536 tokens |
| Parameters | 29.2B diffusion backbone |

Each joint block keeps separate video and text projections but runs one attention over the
concatenated `[video | text]` sequence. Text tokens sit at the end and are masked by the
caption padding mask; the first caption position is always kept visible.

### Text conditioning

The prompt is wrapped in Qwen's chat template with a fixed system message, tokenized, and
run through the frozen encoder. The template prefix up to and including the
`<|im_start|>user\n` header is cropped, so the DiT sees only caption states. The released
model is trained on structured world-state captions; free-text prompts are normally
rewritten by the conceptual reasoner first.

### Sampling

50 Euler steps from `t=1` to `t=0` on the shifted sigma grid
`shift * s / (1 + (shift - 1) * s)` with shift 9, classifier-free guidance 2.5 against an
empty negative prompt, and unit Gaussian noise drawn on the CPU. The state stays fp32; the
model runs under bf16 autocast. For image-to-video, the image-aligned latent frame keeps
the positive prediction without guidance. Defaults are 704×1248 at 24 fps, 241 frames
(about 10 s); the model supports up to 481 frames (20 s).

## Usage

```python
from pan2 import PAN2, QwenTextEncoder, generate, decode

model = PAN2().to("cuda").eval()
encoder = QwenTextEncoder(device="cuda")
latents = generate(model, encoder, "a robot pouring tea", seed=42)
video = decode(latents)
```

`latents` is a normalized `(1, 48, T, H/16, W/16)` tensor; `video` is a float tensor of
shape `(1, 3, 241, 704, 1248)` in `[0, 1]`. Pass `reference=` a normalized reference
latent for image-to-video. The compact file stops at the normalized latents.

This is a reading implementation: `PAN2()` is randomly initialized, and the released
checkpoint is not bundled. The official repo's `scripts/convert_checkpoint.py` converts
the Hugging Face Diffusers release to its native layout; the parameter names here are
simplified, so loading it needs the official converter or a name map.

The Qwen3.5 encoder needs `transformers>=5.13`; the released model is bf16 (about 58 GB)
and the encoder is bf16 (about 18 GB), so a multi-GPU or offloaded setup is required.

## Notes

- The official inference path uses FlashAttention-4. This implementation uses dense masked
  SDPA; the math is the same, but padded rows are handled by the mask instead of packing.
- The packed training path (varlen attention, context parallelism, Muon), STG, timestep
  schedules, guardrails, and the data pipeline are intentionally omitted.
- The VAE decode helper is only in `pan2.py`; `pan2_100.py` returns normalized latents.
- No training loop or loss is included. The official
  [pan_transformer.py](https://github.com/ifm-ai/PAN2/blob/main/pan/models/transformers/pan_transformer.py)
  documents the packed objective and the training-only kernels.
