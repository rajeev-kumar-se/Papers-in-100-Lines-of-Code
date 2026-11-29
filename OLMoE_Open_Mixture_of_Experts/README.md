# OLMoE: Open Mixture-of-Experts Language Models

Implementation in ~100 lines of code of [OLMoE: Open Mixture-of-Experts Language Models](https://arxiv.org/abs/2409.02060), based on the [official code](https://github.com/allenai/OLMoE).

The model keeps the paper's core design: 64 fine-grained SwiGLU experts per layer, top-8 dropless token-choice routing, no shared experts, QK-Norm, RoPE, and the 0.01 load-balancing plus 0.001 router z-loss. It is small enough to train from scratch on a free Kaggle GPU and is evaluated end to end on WikiText-2.

## Files

- `olmoe.py` - commented implementation, plus a small self-test/demo
- `olmoe_100.py` - no-comment, ~100-line version
- `make_results.py` - WikiText-2 training, baselines, routing analysis, figures, `eval/metrics.json`
- `make_report.py` - renders the self-contained `RESULTS.html` and `RESULTS.md`
- `results_template.html` - report layout and styles
- `RESULTS.html` - final report with embedded figures and tables
- `eval/` - metrics JSON (including sampled text) and graphs
- `checkpoints/` - main model, no-LB ablation, active-matched dense, and total-matched dense state dicts

## Quick start

```commandline
pip install -r requirements.txt
python olmoe.py          # toy demo
```

To reproduce the full WikiText-2 run, download the official `train.txt` and `test.txt` (for example the public Kaggle dataset `vivekmettu/wikitext2-data`) and point the script at the folder:

```commandline
OLMOE_DATA_DIR=/path/to/wikitext2 python make_results.py
python make_report.py
```

On Kaggle the dataset is found automatically at `/kaggle/input/wikitext2-data`. The run is time-bounded by `OLMOE_MAX_SECONDS` (default 5,400 s) and `OLMOE_MAX_STEPS` (default 10,000), so it fits in one session. Useful environment variables:

| Variable | Default | Meaning |
| --- | ---: | --- |
| `OLMOE_DEVICE` | `cpu` | `cuda` for GPU training |
| `OLMOE_MAX_STEPS` | 10,000 | main-run step cap |
| `OLMOE_MAX_SECONDS` | 5,400 | main-run wall-clock cap |
| `OLMOE_ABLATION_STEPS` | 2,000 | no-LB ablation step cap |
| `OLMOE_ABLATION_SECONDS` | 2,400 | no-LB ablation wall-clock cap |
| `OLMOE_EVAL_EVERY` | 1,000 | validation interval |
| `OLMOE_EVAL_BATCHES` | 16 | validation batches per eval |
| `OLMOE_TEST_BATCHES` | 32 | test batches (32 x 16 x 64 = 32,768 bytes) |
| `OLMOE_SAMPLE_TOKENS` | 200 | tokens per sample |

The official training split is divided 95/5 into train/validation; the official test split is touched once, after checkpoint selection.

The included `RESULTS.html` was produced with `OLMOE_MAX_STEPS=2000`, `OLMOE_MAX_SECONDS=2400`, `OLMOE_ABLATION_STEPS=500`, `OLMOE_ABLATION_SECONDS=600`, and `OLMOE_EVAL_EVERY=500`.

## What the run measures

1. **Training** - validation cross-entropy, load-balancing loss, router z-loss, expert utilization over time; best-validation checkpoint kept.
2. **Classical baselines** - uniform, unigram, bigram, and trigram byte models with add-1 smoothing, scored on the same test bytes.
3. **Dense baselines** - an active-matched SwiGLU model with `h = k * h_expert = 256` (164,416 parameters, all active), and a total-matched model with `h = 2070` (860,992 parameters, within 0.03% of the MoE's 860,736). Both use the same attention/embedding stack, seed, data order, and step budget as the MoE; if a baseline hits the wall-clock cap, the report shows the steps it actually completed.
4. **Routing** - expert load, dead experts, normalized entropy, top-8 mass, per-byte-category specialization, layer-1/layer-2 top-8 agreement, an inference-time top-k sweep (a diagnostic, not a trained-k ablation), and a routing control that shuffles decisions across tokens and compares random expert selection with router or uniform weights.
5. **Ablation** - the same model without the load-balancing loss for a short budget.
6. **Quality** - test CE/PPL/bits-per-byte, top-1/top-5, ECE/MCE/Brier, and per-category error.
7. **Cost** - naive PyTorch expert-loop throughput versus the dense baseline, clearly labelled as unoptimized.
8. **Failure modes** - rare-byte error, miscalibration, load imbalance, layer redundancy, naive-MoE latency, sample quality, and single-dataset/single-seed limits.

## Papers

| Paper | Link | Used for |
| --- | --- | --- |
| *OLMoE: Open Mixture-of-Experts Language Models* | [arXiv:2409.02060](https://arxiv.org/abs/2409.02060) | core model, fine-grained routing, auxiliary losses |
| *Switch Transformers* | [arXiv:2101.03961](https://arxiv.org/abs/2101.03961) | load balancing loss |
| *ST-MoE: Designing Stable and Transferable Sparse Expert Models* | [arXiv:2202.08906](https://arxiv.org/abs/2202.08906) | router z-loss |
| *RoFormer: Enhanced Transformer with Rotary Position Embedding* | [arXiv:2104.09864](https://arxiv.org/abs/2104.09864) | RoPE |
| *Root Mean Square Layer Normalization* | [arXiv:1910.07467](https://arxiv.org/abs/1910.07467) | RMSNorm |
| *GLU Variants Improve Transformer* | [arXiv:2002.05202](https://arxiv.org/abs/2002.05202) | SwiGLU experts |

## Scope

This is not a reproduction of OLMoE-1B-7B. It is a byte-level model with about 0.86M total parameters, trained on roughly 10 MB of WikiText-2 for a single time-bounded run. There are no downstream benchmarks, no instruction tuning, no shared experts, no token dropping or capacity factor, no FP8/distributed stack, no router z-loss sweep or trained-k ablation, and no multi-seed error bars. Byte-level perplexities are not comparable to the word-level numbers in the paper. QK-Norm is applied to the full q/k projection rather than per head. The report states these limits explicitly; section 13 also includes a gap analysis table covering downstream tasks, multi-seed error bars, full-test coverage, hyperparameter sweeps, trained-k/expert-count/shared-expert/QK-Norm ablations, a z-loss sweep, FLOPs and optimized kernels, BPE/larger corpora, longer context and scaling, causal routing interventions, temperature calibration, and deduplication/contamination checks. The value is a transparent, from-scratch check of the routing mechanics and an honest comparison against classical and dense baselines.
