# P-JiT 21K: Training a Text-to-Image Model for $21K

Implementation in ~125 lines of code of the P-JiT 21K pixel-space text-to-image
diffusion transformer from Linum. The extra lines over 100 are the frozen Qwen3.5-4B
text encoder and the training-only PixelREPA/readout modules, which are part of the
official code.

- Blog post: [Training a Text-to-Image Model for $21K](https://www.linum.ai/field-notes/pjit-21k)
- Official code: [Linum-AI/pjit-21k](https://github.com/Linum-AI/pjit-21k)
- Weights: [Linum-AI/pjit-21k](https://huggingface.co/Linum-AI/pjit-21k)

*Sahil Chopra, Manu Chopra* — Linum — `2026-11-04`

## Files

- `pjit_21k.py` — commented implementation
- `pjit_21k_100.py` — compact, no-comment version
- `requirements.txt`

## Architecture

P-JiT is a single-stream diffusion transformer that works directly on pixels: there is no
VAE. A 32×32 RGB patch becomes one token through a 1,024-channel bottleneck (3,072 → 1,024 →
2,944), and the model predicts the clean image `x0` at every step.

| Component | P-JiT 21K |
| --- | --- |
| Patch embedding | Conv3d 32×32 → 1,024 → 1×1 Conv3d → 2,944 |
| Trunk | 22 DiT blocks, width 2,944, 23 heads × 128 |
| Block | sandwich RMSNorm, low-rank AdaLN (rank 256, scale-in / tanh gate-out, no shift), q/k RMSNorm, per-head sigmoid gate, SwiGLU 7,936 |
| Refiners | 2 image + 2 text blocks before the trunk, FFN 4,096, timestep-modulated |
| Position | 3-D RoPE on image tokens; H/W positions × 0.5 (Position Interpolation from 512px); text at identity |
| Text encoder | frozen Qwen3.5-4B, hidden layers 7, 15, 27 concatenated → 7,680 features, 256 tokens, then a 2-layer MLP to 2,944 |
| Parameters | 2.18B released trunk |

### Training-only modules

These are part of the pretraining architecture but are **not** in the released weights and
are skipped when `training=False` (the default):

- **PixelREPA** after block 5: a 2,048-wide, 16-head, 2-block adapter with its own timestep
  pipeline and 6-chunk AdaLN. It replaces 20% of image tokens with a learned mask token,
  reads the full `[image | text]` sequence, and projects image tokens to DINOv3-L's 1,024
  dimensions.
- **Pyramid readouts** after blocks 10 and 16: `OutputHead`s that decode the trunk at 1/4
  and 1/2 resolution (8×8 and 16×16 output patches), sharing the final head's timestep
  embedding.

### Sampling

50 uniform Euler steps from `t=1` (noise scale 4) to `t=0`, with adaptive projected guidance
(APG) at scale 15, momentum −0.75, rescale 10, and `eta=0` against an empty negative prompt.
The state is fp32; the model sees it rounded to bf16, matching the official sampler.

## Usage

```python
from pjit_21k import PJiT, QwenTextEncoder, generate

model = PJiT().to("cuda").eval()
encoder = QwenTextEncoder(device="cuda")
image = generate(model, encoder, "a lighthouse in a storm", seed=0)
```

`image` is a `uint8` tensor of shape `(1, 3, 1, 1024, 1024)`.

This is a reading implementation: `PJiT()` is randomly initialized, and the released
checkpoint is not bundled. Load the official weights into it if you want real samples.
The Qwen3.5-4B encoder needs `transformers>=5.5`; the released model is fp32 (8.7 GB) and the
encoder is bf16 (8 GB), so a CUDA GPU is required.

## Notes

- The official attention uses a varlen kernel. This implementation uses dense masked SDPA;
  the math is the same, but padded rows are handled by the mask instead of packing.
- The official sampler draws initial noise with an H100-SXM-specific kernel so a seed
  reproduces across GPUs. Here `torch.randn` is used, so seeds do not bit-match the release.
- No training loop, data pipeline, or loss is included. The official
  [pyramid-jit/loss.py](https://github.com/Linum-AI/pyramid-jit/blob/main/loss.py) documents
  the full objective, including the readout and PixelREPA losses.
