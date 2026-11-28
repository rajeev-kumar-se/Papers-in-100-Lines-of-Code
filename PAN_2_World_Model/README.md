# PAN 2: A General-Purpose World Model

Implementation in ~125 lines of code of the PAN 2 latent video diffusion transformer from
the Institute of Foundation Models at MBZUAI. The extra lines over 100 are the frozen
Qwen3.5-9B text encoder and the sampler/VAE helpers, which are part of the official
inference path.

- Model card: [IFM/PAN2](https://huggingface.co/IFM/PAN2)
- Official code: [ifm-ai/PAN2](https://github.com/ifm-ai/PAN2)
- GLP paper: [Critique of World Models](https://arxiv.org/abs/2507.05169)
- Diffusers pipeline: [PAN2](https://huggingface.co/docs/diffusers/main/en/api/pipelines/pan2)
- PAN 2 blog: [PAN 2 — Technical Blog](https://ifm.ai/blog/pan2/)
- PAN 1 paper: [PAN: A World Model for General, Actionable, and Long-Horizon World Simulation](https://arxiv.org/abs/2511.09057)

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

## PAN 1 → PAN 2

"PAN 1" is the 2025 paper
[PAN: A World Model for General, Actionable, and Long-Horizon World Simulation](https://arxiv.org/abs/2511.09057).
Both models implement the same Generative Latent Prediction (GLP) skeleton: an encoder `h`,
a predictive backbone `f`, and a decoder `g`, trained by reconstruction in observation
space. PAN 2 does not change that contract. It changes *what the state is* and *what
renders it*.

In one sentence: PAN 1 compressed the entire next world state into 256 continuous tokens
from a 7B VLM; PAN 2 splits the state into structured text (what happens) plus video latents
(what it looks like), and renders it with a 29B MMDiT trained from scratch instead of a
fine-tuned Wan 2.1.

| Component | PAN 1 (2025) | PAN 2 (2026) |
| --- | --- | --- |
| State | 256 continuous query tokens from the VLM | Structured text (events, timed actions, camera) + video latents |
| Backbone | Qwen2.5-VL-7B LM, autoregressive over chat turns | Conceptual LLM (external, swappable) + 29.2B perceptual MMDiT |
| Renderer | Wan2.1-T2V-14B, fine-tuned | 29.2B MMDiT, trained from scratch |
| VAE | Wan 2.1 VAE | Wan 2.2 VAE (48 ch, 16× spatial, 4× temporal) |
| Conditioning | New cross-attention stream per block + Causal Swin-DPM window | Channel concat: 48 noisy + 48 clean + 1 mask = 97 in, 48 out |
| Text path | umT5 for actions; the VLM's own text | Frozen Qwen3.5-9B, last 2 layers and norm stripped, + 4-block caption refiner |
| Position | 2D RoPE (ViT encoder) | 3D RoPE `(16, 56, 56)`, θ = 256, temporal ×16/24 |
| Horizon | Chunk-by-chunk autoregressive rollout | Up to 20 s (481 frames) in one rollout |
| Data | 8M video–text pairs (~4,500 h) | Hundreds of millions of videos |
| Release | Paper + WR-Arena benchmark | Apache 2.0 weights, training and inference code |

### The changes that matter

1. **Mixed discrete/continuous state.** PAN 1 forced objects, timing, camera, and appearance
   through one 256-token bottleneck. PAN 2 makes subjects, event timing, and camera motion
   explicit text, and leaves geometry and appearance to the latent. This is the "mixed
   continuous/discrete" representation the GLP essay calls for. IFM's ablation shows the
   conceptual LLM is doing real work: single-action accuracy falls 84.6 → 45.1 and full-plan
   completion 34.0% → 0% without it; format-only rewriting gets 78.2 / 27.8.

2. **Split backbone.** PAN 1 used one model for encoder and dynamics. PAN 2 separates
   conceptual reasoning (an LLM writes the next state) from perceptual reasoning (the MMDiT
   renders it). The LLM is swappable — Claude, GPT, Kimi, and Qwen were all tested — and the
   renderer scales independently.

3. **Renderer trained from scratch.** PAN 1 adapted Wan2.1-14B and inherited its visual
   priors; its own limitations section notes the result can be "visually plausible but
   causally incorrect." PAN 2 trains 29.2B from scratch on annotated video and drops
   gameplay, animation, and simulation footage after early training.

4. **Channel-concat conditioning.** PAN 1 injected the state through a new zero-initialized
   cross-attention stream and used Causal Swin-DPM's sliding window for the previous
   observation. PAN 2 concatenates clean latents and a mask onto the noisy latents
   (97 → 48 channels), so text-to-video and image-to-video share one model and the
   conditioning length is set by the mask.

### What did not change

- The GLP contract: `encoder → backbone → decoder`, supervised by reconstruction in
  observation space. The PAN 2 blog repeats the same decomposition.
- The language-level action interface — still text plus duration, no motor commands.
- No action output. PAN 2 is still a renderer, not a world-action model: it simulates, and
  a separate planner decides.

### Caveats

- There is no PAN 2 paper yet, only a blog, a model card, and code. The diff above is
  reconstructed from the PAN 1 paper and the PAN 2 release; IFM has not published a
  PAN 1 → PAN 2 ablation.
- Causal Swin-DPM is not visible in the released inference path, and the PAN 2 blog does not
  mention it. It may live in the omitted packed training path, or have been replaced by the
  channel-concat conditioning. This is unresolved.
- The benchmark numbers are not comparable: PAN 1's 56.1% step-wise score is on WR-Arena,
  while PAN 2's 75.1% / 34.0% is on IFM's newer multi-step test.

PAN 1's limitations section lists its own future work: train from scratch instead of
inheriting Wan's priors, move toward mixed discrete/continuous state, and build a richer
hierarchical state. PAN 2 is that list, mostly shipped; only multi-resolution action
representations remain open.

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
