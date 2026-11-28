# Figures reproduced from the original papers

These PNGs were extracted from the arXiv source bundles of the papers and
rasterised (PDF → PNG) at high DPI. They are reproduced here for educational
purposes, with attribution.

| File | Paper | Figure |
| --- | --- | --- |
| `transformer_architecture.png` | Vaswani et al., *Attention Is All You Need*, NeurIPS 2017 — [arXiv:1706.03762](https://arxiv.org/abs/1706.03762) | Figure 1 |
| `rope.png` | Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding* — [arXiv:2104.09864](https://arxiv.org/abs/2104.09864) | Figure 1 |
| `lt2_efficiency_frontier.png` | *LT2: Linear-Time Looped Transformers* — [arXiv:2605.20670](https://arxiv.org/abs/2605.20670) | Figure 1 |
| `lt2_flops_vs_seqlen.png` | same LT2 paper | Figure 2 |
| `lt2_hybrid_loops.png` | same LT2 paper | Figure 3 |
| `lt2_loop_diagnostics.png` | same LT2 paper | Figure 5 |

## Licensing

- **LT2** is published under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); reuse with
  attribution is permitted.
- The **Transformer** and **RoFormer** figures are reproduced from their arXiv
  versions for educational use. Cite the original papers if you reuse them.

## How these were produced

1. `https://arxiv.org/e-print/<id>` was downloaded and unpacked.
2. PDFs were rendered to PNG with
   [pypdfium2](https://pypi.org/project/pypdfium2/) on a white background.
3. The Transformer figure already ships as a PNG in the paper source.
