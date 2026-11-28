# Looped Sparse-Attention Transformer (LT2-sparse style)


Implementation in ~100 lines of code inspired by [LT2: Linear-Time Looped Transformers](https://arxiv.org/abs/2605.20670).

## Files

- `looped_sparse_attention.py` — commented implementation
- `looped_sparse_attention_100.py` — no-comment, ~100-line version
- `looped_sparse_attention.ipynb` — Jupyter notebook with LaTeX derivations,
  figures from the original papers, and a runnable implementation with
  training, generation, and correctness checks
- `diagrams/` — schematic PNGs of this implementation
  (`make_diagrams.py` regenerates them; needs `matplotlib` and `numpy`)
- `diagrams/papers/` — figures reproduced from the original papers
  (see `diagrams/papers/README.md` for sources and licensing)

## Papers

| Paper | Link | Used for |
| --- | --- | --- |
| *LT2: Linear-Time Looped Transformers* | [arXiv:2605.20670](https://arxiv.org/abs/2605.20670) | core idea, efficiency and loop figures |
| *RoFormer: Enhanced Transformer with Rotary Position Embedding* | [arXiv:2104.09864](https://arxiv.org/abs/2104.09864) | RoPE |
| *Attention Is All You Need* | [arXiv:1706.03762](https://arxiv.org/abs/1706.03762) | transformer block |

## Usage

```commandline
$ pip3 install -r requirements.txt
$ python3 looped_sparse_attention.py
```

To open the notebook:

```commandline
$ jupyter notebook looped_sparse_attention.ipynb
```

Or with JupyterLab:

```commandline
$ jupyter lab looped_sparse_attention.ipynb
```

The notebook is not pre-executed. Run the cells from top to bottom; training
takes only a few seconds on a CPU.
