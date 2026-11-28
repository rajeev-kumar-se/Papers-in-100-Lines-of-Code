# OLMoE: Open Mixture-of-Experts Language Models

Implementation in ~100 lines of code of [OLMoE: Open Mixture-of-Experts Language Models](https://arxiv.org/abs/2409.02060), based on the [official code](https://github.com/allenai/OLMoE).

## Files

- `olmoe.py` — commented implementation
- `olmoe_100.py` — no-comment, ~100-line version

## Papers

| Paper | Link | Used for |
| --- | --- | --- |
| *OLMoE: Open Mixture-of-Experts Language Models* | [arXiv:2409.02060](https://arxiv.org/abs/2409.02060) | core model, fine-grained routing, auxiliary losses |
| *Switch Transformers* | [arXiv:2101.03961](https://arxiv.org/abs/2101.03961) | load balancing loss |
| *ST-MoE: Designing Stable and Transferable Sparse Expert Models* | [arXiv:2202.08906](https://arxiv.org/abs/2202.08906) | router z-loss |
| *RoFormer: Enhanced Transformer with Rotary Position Embedding* | [arXiv:2104.09864](https://arxiv.org/abs/2104.09864) | RoPE |
| *Root Mean Square Layer Normalization* | [arXiv:1910.07467](https://arxiv.org/abs/1910.07467) | RMSNorm |
| *GLU Variants Improve Transformer* | [arXiv:2002.05202](https://arxiv.org/abs/2002.05202) | SwiGLU experts |

## Usage

```commandline
$ pip3 install -r requirements.txt
$ python3 olmoe.py
```

The toy model keeps OLMoE's key design choices — 64 fine-grained experts with
top-8 dropless token-choice routing, QK-Norm, and both auxiliary losses — but
uses a much smaller hidden size and only 2 layers. It trains on a tiny
character-level corpus in about half a minute on a CPU.
