#!/usr/bin/env python3
"""Train a tiny OLMoE on WikiText-2, evaluate routing, and write eval/metrics.json.

The dataset is byte-level WikiText-2: the official train.txt is split into
95% train / 5% validation, and the official test.txt is held out.  The run is
time-bounded so a single Kaggle session cannot overrun: training stops at
MAX_STEPS or MAX_SECONDS, whichever comes first, and the best-validation
checkpoint is kept.

Run from anywhere:  python make_results.py
Local test:         OLMOE_DATA_DIR=<dir> OLMOE_MAX_STEPS=5 OLMOE_DEVICE=cpu python make_results.py
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
import time
import types
from datetime import datetime
from pathlib import Path

# Keep the run reproducible on machines where CUDA/OpenBLAS are flaky.
if os.environ.get("OLMOE_DEVICE", "cpu").lower() != "cuda":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import olmoe as M  # noqa: E402

torch.set_num_threads(1)
DEVICE = M.device


def find_data_dir():
    """Find WikiText-2 train.txt/test.txt locally or on Kaggle."""
    candidates = []
    env = os.environ.get("OLMOE_DATA_DIR")
    if env:
        candidates.append(Path(env))
    candidates += [
        Path("/kaggle/input/wikitext2-data"),
        Path("/kaggle/input/wikitext-2"),
        Path("/kaggle/input/datasets/vivekmettu/wikitext2-data"),
        BASE / "data" / "wikitext2",
        Path(os.environ.get("TEMP", ".")) / "wikitext2",
    ]
    for c in candidates:
        if (c / "train.txt").exists() and (c / "test.txt").exists():
            return c
    # Kaggle has used both /kaggle/input/<slug> and
    # /kaggle/input/datasets/<owner>/<slug> over time; find the files either way.
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        for train in kaggle_input.rglob("train.txt"):
            if (train.parent / "test.txt").exists():
                return train.parent
    raise FileNotFoundError(
        "WikiText-2 train.txt/test.txt not found. Set OLMOE_DATA_DIR or attach "
        "the Kaggle dataset vivekmettu/wikitext2-data."
    )


DATA_DIR = find_data_dir()
EVAL_DIR = BASE / "eval"
GRAPHS = EVAL_DIR / "graphs"
CKPT = BASE / "checkpoints"
for d in (EVAL_DIR, GRAPHS, CKPT):
    d.mkdir(parents=True, exist_ok=True)

CFG = dict(vocab=256, dim=64, L=2, nh=4, h=32, E=64, k=8)
SEQ_LEN, BATCH, LR = 64, 16, 3e-3
LB_W, Z_W = 0.01, 0.001

MAX_STEPS = int(os.environ.get("OLMOE_MAX_STEPS", 10000))
MAX_SECONDS = float(os.environ.get("OLMOE_MAX_SECONDS", 5400))
ABLATION_STEPS = int(os.environ.get("OLMOE_ABLATION_STEPS", 2000))
ABLATION_SECONDS = float(os.environ.get("OLMOE_ABLATION_SECONDS", 2400))
EVAL_EVERY = int(os.environ.get("OLMOE_EVAL_EVERY", 1000))
EVAL_BATCHES = int(os.environ.get("OLMOE_EVAL_BATCHES", 16))
TEST_BATCHES = int(os.environ.get("OLMOE_TEST_BATCHES", 32))
SAMPLE_TOKENS = int(os.environ.get("OLMOE_SAMPLE_TOKENS", 200))
VAL_FRACTION = 0.05
SAMPLE_STEPS = tuple(s for s in (2000, 5000, 8000, 10000)
                     if s <= MAX_STEPS)

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": "#c9cedb", "axes.labelcolor": "#5b6472",
    "axes.titlecolor": "#14161b", "axes.titlesize": 11,
    "axes.titleweight": "600", "axes.labelsize": 9.5,
    "xtick.color": "#5b6472", "ytick.color": "#5b6472",
    "xtick.labelsize": 9, "ytick.labelsize": 9,
    "grid.color": "#e6e9f0", "grid.linewidth": 0.8,
    "legend.frameon": False, "legend.fontsize": 9,
    "font.family": "DejaVu Sans", "font.size": 9.5,
    "savefig.dpi": 170, "savefig.bbox": "tight", "savefig.pad_inches": 0.06,
})
C = {"blue": "#1f5eff", "orange": "#ff7f0e", "green": "#2ca02c",
     "red": "#d62728", "purple": "#6b3fa0", "gray": "#8b95a3",
     "ink": "#14161b", "muted": "#5b6472", "grid": "#e6e9f0"}


def to_u8(raw):
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8).clone()


def load_data():
    train_raw = (DATA_DIR / "train.txt").read_bytes()
    test_raw = (DATA_DIR / "test.txt").read_bytes()
    n_val = max(SEQ_LEN * BATCH * EVAL_BATCHES, int(len(train_raw) * VAL_FRACTION))
    train_bytes = train_raw[:-n_val]
    val_bytes = train_raw[-n_val:]
    return (to_u8(train_bytes), to_u8(val_bytes), to_u8(test_raw),
            len(train_raw), len(test_raw))


TRAIN_DATA, VAL_DATA, TEST_DATA, TRAIN_RAW, TEST_RAW = load_data()


def make_batch(gen, data, batch=BATCH, seq=SEQ_LEN):
    starts = torch.randint(0, len(data) - seq - 1, (batch,), generator=gen)
    x = torch.stack([data[int(s):int(s) + seq] for s in starts]).long().to(DEVICE)
    y = torch.stack([data[int(s) + 1:int(s) + seq + 1] for s in starts]).long().to(DEVICE)
    return x, y


def fixed_batches(data, n, seed):
    gen = torch.Generator().manual_seed(seed)
    return [make_batch(gen, data) for _ in range(n)]


TRAIN_BATCHES = fixed_batches(TRAIN_DATA, EVAL_BATCHES, 777)
VAL_BATCHES = fixed_batches(VAL_DATA, EVAL_BATCHES, 999)
TEST_BATCHES_FIXED = fixed_batches(TEST_DATA, TEST_BATCHES, 1234)


def eval_ce(model, batches):
    was = model.training
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for x, y in batches:
            logits, _, _ = model(x)
            total += F.cross_entropy(logits.reshape(-1, CFG["vocab"]),
                                     y.reshape(-1), reduction="sum").item()
            n += y.numel()
    if was:
        model.train()
    return total / n


CAT_NAMES = ["newline", "space", "digit", "uppercase", "lowercase",
             "punctuation", "other / UTF-8"]
CAT_TABLE = np.full(256, 6, dtype=np.int64)
CAT_TABLE[[10, 13]] = 0
CAT_TABLE[32] = 1
CAT_TABLE[48:58] = 2
CAT_TABLE[65:91] = 3
CAT_TABLE[97:123] = 4
CAT_TABLE[33:48] = 5
CAT_TABLE[58:65] = 5
CAT_TABLE[91:97] = 5
CAT_TABLE[123:127] = 5


@torch.no_grad()
def eval_neural(model, batches, n_bins=15):
    """Cross-entropy, top-k accuracy, calibration, and per-category error."""
    was = model.training
    model.eval()
    ce_sum, n = 0.0, 0
    c1_sum = c5_sum = 0
    cat_ce = np.zeros(len(CAT_NAMES))
    cat_n = np.zeros(len(CAT_NAMES), dtype=np.int64)
    cat_c1 = np.zeros(len(CAT_NAMES), dtype=np.int64)
    confs, corrects = [], []
    with torch.no_grad():
        for x, y in batches:
            logits, _, _ = model(x)
            logits = logits.reshape(-1, CFG["vocab"])
            yf = y.reshape(-1)
            loss = F.cross_entropy(logits, yf, reduction="none")
            ce_sum += loss.sum().item()
            n += yf.numel()
            probs = F.softmax(logits.float(), -1)
            conf, pred = probs.max(-1)
            top5 = probs.topk(5, -1).indices
            c1 = pred.eq(yf)
            c5 = top5.eq(yf[:, None]).any(-1)
            c1_sum += c1.sum().item()
            c5_sum += c5.sum().item()
            confs.append(conf.cpu().numpy())
            corrects.append(c1.cpu().numpy())
            cats = CAT_TABLE[yf.cpu().numpy()]
            for ci in range(len(CAT_NAMES)):
                m = cats == ci
                if m.any():
                    cat_ce[ci] += loss[m].sum().item()
                    cat_n[ci] += int(m.sum())
                    cat_c1[ci] += int(c1[m].sum())
    if was:
        model.train()
    conf = np.concatenate(confs)
    corr = np.concatenate(corrects).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(conf, bins) - 1, 0, n_bins - 1)
    ece, mce = 0.0, 0.0
    cal = []
    for b in range(n_bins):
        m = idx == b
        if m.any():
            gap = abs(corr[m].mean() - conf[m].mean())
            ece += m.mean() * gap
            mce = max(mce, gap)
            cal.append({"lo": float(bins[b]), "hi": float(bins[b + 1]),
                        "count": int(m.sum()), "conf": float(conf[m].mean()),
                        "acc": float(corr[m].mean())})
        else:
            cal.append({"lo": float(bins[b]), "hi": float(bins[b + 1]),
                        "count": 0, "conf": None, "acc": None})
    ce = ce_sum / n
    n_populated = sum(1 for b in cal if b["count"] > 0)
    cats = []
    for ci, name in enumerate(CAT_NAMES):
        if cat_n[ci] == 0:
            cats.append({"name": name, "tokens": 0, "share": 0.0, "ce": None,
                         "ppl": None, "bpb": None, "top1": None})
            continue
        c = cat_ce[ci] / cat_n[ci]
        cats.append({"name": name, "tokens": int(cat_n[ci]),
                     "share": float(cat_n[ci] / n), "ce": float(c),
                     "ppl": float(math.exp(c)), "bpb": float(c / math.log(2)),
                     "top1": float(cat_c1[ci] / cat_n[ci])})
    return {"ce": float(ce), "ppl": float(math.exp(ce)),
            "bpb": float(ce / math.log(2)),
            "top1": float(c1_sum / n), "top5": float(c5_sum / n),
            "ece": float(ece), "mce": float(mce),
            "brier": float(np.mean((conf - corr) ** 2)),
            "n_tokens": int(n), "n_populated_bins": int(n_populated),
            "categories": cats, "calibration": cal}


def routing_k_sweep(model, batches, ks=(1, 2, 4, 8, 16, 32)):
    """Inference-time k sweep on the model trained with k=8.

    This is a diagnostic, not a trained-k ablation: experts and router were
    optimized for top-8, so points other than k=8 are off-distribution.
    """
    pb, total, _ = param_breakdown(model)
    old_k = [blk.moe.k for blk in model.blocks]
    rows = []
    try:
        for kk in ks:
            for blk in model.blocks:
                blk.moe.k = kk
            r = eval_neural(model, batches)
            active = int(round(total - pb["experts"]
                               + pb["experts"] * kk / CFG["E"]))
            rows.append({"k": kk, "active": active, "ce": r["ce"],
                         "ppl": r["ppl"], "bpb": r["bpb"],
                         "top1": r["top1"], "top5": r["top5"]})
    finally:
        for blk, kk in zip(model.blocks, old_k):
            blk.moe.k = kk
    return rows


def _random_moe_forward(mode, seed):
    """Forward for a MoE layer with an inference-time routing intervention."""
    def fwd(self, x):
        b, t, d = x.shape
        xf = x.view(-1, d)
        logits = self.router(xf)
        p = F.softmax(logits, -1)
        n = xf.shape[0]
        g = torch.Generator(device=x.device).manual_seed(seed)
        if mode == "perm":
            idx = logits.topk(self.k, -1).indices
            w = p.gather(1, idx)
            perm = torch.randperm(n, generator=g, device=x.device)
            idx, w = idx[perm], w[perm]
        else:
            idx = torch.rand(n, self.E, generator=g, device=x.device).topk(
                self.k, -1).indices
            if mode == "router":
                w = p.gather(1, idx)
            else:
                w = torch.full((n, self.k), 1.0 / self.k, device=x.device)
        out = torch.zeros_like(xf)
        for e in range(self.E):
            m = (idx == e)
            if not m.any():
                continue
            ti, sl = m.nonzero(as_tuple=True)
            out = out.index_add(
                0, ti, w[ti, sl].unsqueeze(-1) * self.experts[e](xf[ti]))
        return out.view(b, t, d), 0.0, 0.0
    return fwd


def routing_random_control(model, batches, seed=1234):
    """Compare learned top-k with shuffled and random routing at inference."""
    rows = []
    learned = eval_neural(model, batches)
    rows.append({"mode": "learned top-8", "ce": learned["ce"],
                 "ppl": learned["ppl"], "top1": learned["top1"],
                 "top5": learned["top5"]})
    original = [blk.moe.forward for blk in model.blocks]
    try:
        for mode, label in (
                ("perm", "shuffled top-8 across tokens"),
                ("router", "random top-8, router weights"),
                ("uniform", "random top-8, uniform weights")):
            for blk in model.blocks:
                blk.moe.forward = types.MethodType(
                    _random_moe_forward(mode, seed), blk.moe)
            r = eval_neural(model, batches)
            rows.append({"mode": label, "ce": r["ce"], "ppl": r["ppl"],
                         "top1": r["top1"], "top5": r["top5"]})
    finally:
        for blk, fwd in zip(model.blocks, original):
            blk.moe.forward = fwd
    return rows


def collect_router_logits(model, batches):
    """Run batches and return the raw router logits for every layer."""
    store = [[] for _ in model.blocks]
    handles = []
    for li, blk in enumerate(model.blocks):
        def hook(module, inputs, output, li=li):
            store[li].append(output.detach().cpu())
        handles.append(blk.moe.router.register_forward_hook(hook))
    was = model.training
    model.eval()
    with torch.no_grad():
        for x, _ in batches:
            model(x)
    for h in handles:
        h.remove()
    if was:
        model.train()
    return [torch.cat(s, 0) for s in store]


def routing_stats(logits_list):
    """Per-layer routing statistics from raw router logits."""
    out = []
    k, E = CFG["k"], CFG["E"]
    for logits in logits_list:
        p = torch.softmax(logits.float(), -1)
        N = p.shape[0]
        w, i = torch.topk(p, k, -1)
        share = torch.bincount(i.reshape(-1), minlength=E).float() / (N * k)
        meanp = p.mean(0)
        lb = E * (share * meanp).sum()
        ent = (-(p.clamp_min(1e-12).log() * p).sum(-1)) / math.log(E)
        out.append({
            "share": share.tolist(),
            "mean_prob": meanp.tolist(),
            "lb": lb.item(),
            "max_share": share.max().item(),
            "min_share": share.min().item(),
            "dead": int((share < 0.25 / E).sum()),
            "cv": (share.std(unbiased=False) / share.mean()).item(),
            "entropy": ent.mean().item(),
            "entropy_p10": ent.quantile(0.10).item(),
            "entropy_p90": ent.quantile(0.90).item(),
            "top8_mass": w.sum(-1).mean().item(),
            "assignments": int(N * k),
            "tokens": int(N),
        })
    return out


@torch.no_grad()
def collect_routing_with_targets(model, batches):
    """Router logits and the byte each position predicts, aligned token by token."""
    store = [[] for _ in model.blocks]
    handles = []
    for li, blk in enumerate(model.blocks):
        def hook(module, inputs, output, li=li):
            store[li].append(output.detach().cpu())
        handles.append(blk.moe.router.register_forward_hook(hook))
    targets = []
    was = model.training
    model.eval()
    for x, y in batches:
        model(x)
        targets.append(y.detach().cpu())
    for h in handles:
        h.remove()
    if was:
        model.train()
    logits = [torch.cat(s, 0) for s in store]
    return logits, torch.cat(targets, 0).reshape(-1)


def specialization_stats(logits_list, targets):
    """How concentrated each byte category's top-8 assignments are, per layer."""
    cats = CAT_TABLE[targets.numpy()]
    out = []
    for logits in logits_list:
        p = torch.softmax(logits.float(), -1)
        top = torch.topk(p, CFG["k"], -1).indices.numpy()
        global_counts = np.bincount(top.reshape(-1), minlength=CFG["E"])
        global_share = global_counts / max(global_counts.sum(), 1)
        rows = []
        for ci, name in enumerate(CAT_NAMES):
            m = cats == ci
            n = int(m.sum())
            if n == 0:
                rows.append({"name": name, "tokens": 0, "share": 0.0,
                             "top_expert": None, "top_share": None,
                             "lift": None, "spec_index": None,
                             "entropy": None,
                             "distribution": [0.0] * CFG["E"]})
                continue
            counts = np.bincount(top[m].reshape(-1),
                                 minlength=CFG["E"]).astype(np.float64)
            share = counts / counts.sum()
            e = int(share.argmax())
            ent = float(-(np.clip(share, 1e-12, None)
                          * np.log(np.clip(share, 1e-12, None))).sum()
                        / math.log(CFG["E"]))
            rows.append({"name": name, "tokens": n,
                         "share": float(n / len(targets)),
                         "top_expert": e,
                         "top_share": float(share[e]),
                         "lift": float(share[e] / max(global_share[e], 1e-12)),
                         "spec_index": float(share[e] * CFG["E"]),
                         "entropy": ent, "distribution": share.tolist()})
        out.append({"categories": rows,
                    "global_share": global_share.tolist()})
    return out


def layer_agreement(logits_list):
    """Jaccard overlap of the top-8 sets chosen by layer 1 and layer 2."""
    if len(logits_list) < 2:
        return None
    tops = [torch.topk(torch.softmax(lg.float(), -1), CFG["k"], -1).indices
            for lg in logits_list]
    a, b = tops[0].numpy(), tops[1].numpy()
    overlaps, jaccards = [], []
    for ra, rb in zip(a, b):
        sa, sb = set(ra.tolist()), set(rb.tolist())
        inter = len(sa & sb)
        overlaps.append(inter)
        jaccards.append(inter / len(sa | sb))
    hist = np.bincount(overlaps, minlength=CFG["k"] + 1).tolist()
    exp_inter = CFG["k"] ** 2 / CFG["E"]
    return {"jaccard_mean": float(np.mean(jaccards)),
            "jaccard_median": float(np.median(jaccards)),
            "overlap_mean": float(np.mean(overlaps)),
            "overlap_hist": hist,
            "expected_overlap": exp_inter,
            "expected_jaccard": exp_inter / (2 * CFG["k"] - exp_inter),
            "tokens": int(len(overlaps))}


def sanitize(raw):
    s = bytes(raw).decode("utf-8", errors="replace").replace("\ufffd", "?")
    return "".join(ch if ch in "\n\t" or ord(ch) >= 32 else " " for ch in s)


@torch.no_grad()
def generate(model, prompt="The", n=SAMPLE_TOKENS, temperature=0.8, seed=1234):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    was = model.training
    model.eval()
    prompt_bytes = prompt.encode("utf-8")
    idx = torch.tensor([list(prompt_bytes)], device=DEVICE, dtype=torch.long)
    out = bytearray(prompt_bytes)
    for _ in range(n):
        logits = model(idx[:, -SEQ_LEN:])[0][:, -1, :]
        if temperature <= 0:
            nxt = logits.argmax(-1, keepdim=True)
        else:
            probs = F.softmax(logits / temperature, -1)
            nxt = torch.multinomial(probs, 1)
        idx = torch.cat([idx, nxt], 1)
        out.append(int(nxt.item()))
    if was:
        model.train()
    return sanitize(out)


def train_run(steps, lb_w, z_w, seed=0, data_seed=123, sample_steps=(),
              max_seconds=None, eval_batches=VAL_BATCHES, collect_samples=True):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = M.OLMoE(**CFG).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, eps=1e-8)
    gen = torch.Generator().manual_seed(data_seed)
    hist = {k: [] for k in ("step", "total", "ce", "lb", "z")}
    milestones, samples, step_times = [], [], []
    best_state = copy.deepcopy(model.state_dict())
    best_val, best_step = float("inf"), 0
    t0 = last_t = time.perf_counter()
    stopped_early = False
    step = 0
    ce = lb = z = loss = None
    for step in range(steps):
        x, y = make_batch(gen, TRAIN_DATA)
        logits, lb, z = model(x)
        ce = F.cross_entropy(logits.reshape(-1, CFG["vocab"]), y.reshape(-1))
        loss = ce + lb_w * lb + z_w * z
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 10 == 0 or step == steps - 1:
            hist["step"].append(step + 1)
            hist["total"].append(loss.item())
            hist["ce"].append(ce.item())
            hist["lb"].append(lb.item())
            hist["z"].append(z.item())
        now = time.perf_counter()
        step_times.append(now - last_t)
        last_t = now
        if step == 0 or (step + 1) % EVAL_EVERY == 0:
            val = eval_ce(model, eval_batches)
            stats = routing_stats(collect_router_logits(model, eval_batches))
            milestones.append({"step": step + 1, "train_ce": ce.item(),
                               "eval_ce": val, "routing": stats})
            if val < best_val:
                best_val, best_step = val, step + 1
                best_state = copy.deepcopy(model.state_dict())
            print(f"  step {step + 1:5d} | train CE {ce.item():.4f} "
                  f"| val CE {val:.4f} | LB {stats[0]['lb']:.3f} "
                  f"| max share {max(s['max_share'] for s in stats) * 100:.2f}%")
        if collect_samples and (step + 1) in sample_steps:
            txt = generate(model, "The", SAMPLE_TOKENS, 0.8, seed=1234)
            samples.append({"step": step + 1, "text": txt})
            print(f"  sample @ {step + 1}: {txt[:90]!r}")
        if max_seconds is not None and now - t0 > max_seconds:
            stopped_early = True
            print(f"  time budget reached at step {step + 1} "
                  f"({now - t0:.0f}s); stopping")
            break
    actual_steps = step + 1 if steps else 0
    if hist["step"] and hist["step"][-1] != actual_steps and ce is not None:
        hist["step"].append(actual_steps)
        hist["total"].append(loss.item())
        hist["ce"].append(ce.item())
        hist["lb"].append(lb.item())
        hist["z"].append(z.item())
    if not milestones or milestones[-1]["step"] != actual_steps:
        val = eval_ce(model, eval_batches)
        stats = routing_stats(collect_router_logits(model, eval_batches))
        milestones.append({"step": actual_steps, "train_ce": ce.item(),
                           "eval_ce": val, "routing": stats})
        if val < best_val:
            best_val, best_step = val, actual_steps
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    elapsed = time.perf_counter() - t0
    ms = 1000 * float(np.median(step_times[-100:])) if step_times else 0.0
    return {"model": model, "history": hist, "milestones": milestones,
            "samples": samples, "seconds": elapsed, "ms_per_step": ms,
            "steps": actual_steps, "stopped_early": stopped_early,
            "best_step": best_step, "best_val": best_val}


DENSE_H = CFG["k"] * CFG["h"]  # 8 x 32 = 256, the active expert width
# h=2070 brings the dense model within 256 parameters (0.03%) of the MoE's
# 860,736: 66,112 non-FFN + 384 * 2070 = 860,992.  The dense stack has no
# router, so an exact match is not possible with this architecture.
DENSE_TOTAL_H = 2070


class DenseBlock(torch.nn.Module):
    """The same attention block, but one dense SwiGLU FFN instead of 64 experts."""

    def __init__(self, dim, nh, h):
        super().__init__()
        self.n1 = M.RMSNorm(dim)
        self.attn = M.Attn(dim, nh)
        self.n2 = M.RMSNorm(dim)
        self.ff = M.Expert(dim, h)

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.ff(self.n2(x))


class DenseLM(torch.nn.Module):
    def __init__(self, vocab, dim=64, L=2, nh=4, h=256):
        super().__init__()
        self.tok = torch.nn.Embedding(vocab, dim)
        self.blocks = torch.nn.ModuleList(
            [DenseBlock(dim, nh, h) for _ in range(L)])
        self.norm = M.RMSNorm(dim)
        self.head = torch.nn.Linear(dim, vocab, bias=False)
        for m in self.modules():
            if isinstance(m, torch.nn.Linear):
                torch.nn.init.trunc_normal_(m.weight, std=0.02,
                                            a=-0.06, b=0.06)

    def forward(self, idx):
        x = self.tok(idx)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.norm(x)), 0.0, 0.0


def train_dense_run(steps, seed=0, data_seed=123, max_seconds=None,
                    h=DENSE_H, label="dense"):
    """Dense baseline: same steps, seed, and data order as the MoE."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = DenseLM(vocab=CFG["vocab"], dim=CFG["dim"], L=CFG["L"],
                    nh=CFG["nh"], h=h).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, eps=1e-8)
    gen = torch.Generator().manual_seed(data_seed)
    hist = {k: [] for k in ("step", "ce")}
    milestones, step_times = [], []
    best_state = copy.deepcopy(model.state_dict())
    best_val, best_step = float("inf"), 0
    t0 = last_t = time.perf_counter()
    stopped_early = False
    step = 0
    ce = None
    for step in range(steps):
        x, y = make_batch(gen, TRAIN_DATA)
        logits, _, _ = model(x)
        ce = F.cross_entropy(logits.reshape(-1, CFG["vocab"]), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        ce.backward()
        opt.step()
        if step % 10 == 0 or step == steps - 1:
            hist["step"].append(step + 1)
            hist["ce"].append(ce.item())
        now = time.perf_counter()
        step_times.append(now - last_t)
        last_t = now
        if step == 0 or (step + 1) % EVAL_EVERY == 0:
            val = eval_ce(model, VAL_BATCHES)
            milestones.append({"step": step + 1, "train_ce": ce.item(),
                               "eval_ce": val})
            if val < best_val:
                best_val, best_step = val, step + 1
                best_state = copy.deepcopy(model.state_dict())
            print(f"  {label} step {step + 1:5d} | train CE {ce.item():.4f} "
                  f"| val CE {val:.4f}")
        if max_seconds is not None and now - t0 > max_seconds:
            stopped_early = True
            print(f"  {label} time budget reached at step {step + 1} "
                  f"({now - t0:.0f}s); stopping")
            break
    actual_steps = step + 1 if steps else 0
    if hist["step"] and hist["step"][-1] != actual_steps and ce is not None:
        hist["step"].append(actual_steps)
        hist["ce"].append(ce.item())
    if not milestones or milestones[-1]["step"] != actual_steps:
        val = eval_ce(model, VAL_BATCHES)
        milestones.append({"step": actual_steps, "train_ce": ce.item(),
                           "eval_ce": val})
        if val < best_val:
            best_val, best_step = val, actual_steps
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    elapsed = time.perf_counter() - t0
    ms = 1000 * float(np.median(step_times[-100:])) if step_times else 0.0
    return {"model": model, "history": hist, "milestones": milestones,
            "seconds": elapsed, "ms_per_step": ms, "steps": actual_steps,
            "stopped_early": stopped_early, "best_step": best_step,
            "best_val": best_val}


def score_count_model(name, order, joint, ctx_counts, ctx, target, note):
    """Add-1 smoothed count model; joint is (contexts, 256)."""
    p = (joint[ctx, target] + 1.0) / (ctx_counts[ctx] + CFG["vocab"])
    ce = float(-np.log(p).mean())
    uniq, inv = np.unique(ctx, return_inverse=True)
    rows = joint[uniq] + 1.0
    top1 = rows.argmax(1)
    top5 = np.argpartition(-rows, 5, axis=1)[:, :5]
    return {"name": name, "order": order, "cells": int(joint.size),
            "nonzero": int((joint > 0).sum()), "ce": ce,
            "ppl": float(math.exp(ce)), "bpb": float(ce / math.log(2)),
            "top1": float((top1[inv] == target).mean()),
            "top5": float((top5[inv] == target[:, None]).any(1).mean()),
            "note": note}


def ngram_baselines():
    """Uniform, unigram, bigram, and trigram byte models on the same test bytes."""
    train = TRAIN_DATA.numpy().astype(np.int64)
    pairs = [(x.cpu().numpy().astype(np.int64),
              y.cpu().numpy().astype(np.int64))
             for x, y in TEST_BATCHES_FIXED]
    target = np.concatenate([y.reshape(-1) for _, y in pairs])
    n = len(target)
    results = [{"name": "uniform", "order": 0, "cells": 0, "nonzero": 0,
                "ce": math.log(CFG["vocab"]), "ppl": float(CFG["vocab"]),
                "bpb": 8.0, "top1": 1.0 / CFG["vocab"],
                "top5": 5.0 / CFG["vocab"], "note": "chance"}]

    counts = np.bincount(train, minlength=CFG["vocab"]).astype(np.float64)
    probs = (counts + 1.0) / (len(train) + CFG["vocab"])
    p = probs[target]
    ce = float(-np.log(p).mean())
    order = np.argsort(-probs)
    results.append({"name": "unigram", "order": 1, "cells": CFG["vocab"],
                    "nonzero": int((counts > 0).sum()), "ce": ce,
                    "ppl": float(math.exp(ce)),
                    "bpb": float(ce / math.log(2)),
                    "top1": float((target == order[0]).mean()),
                    "top5": float(np.isin(target, order[:5]).mean()),
                    "note": "add-1"})

    bi_joint = np.bincount(train[:-1] * CFG["vocab"] + train[1:],
                           minlength=CFG["vocab"] ** 2).reshape(CFG["vocab"],
                                                                CFG["vocab"])
    bi_counts = np.bincount(train[:-1], minlength=CFG["vocab"])
    bi_ctx = np.concatenate([x.reshape(-1) for x, _ in pairs])
    results.append(score_count_model("bigram", 2, bi_joint, bi_counts,
                                     bi_ctx, target, "add-1"))

    bos = CFG["vocab"]
    tri_joint = np.bincount(
        (np.concatenate([np.array([bos]), train[:-2]]) * (CFG["vocab"] + 1)
         + train[:-1]) * CFG["vocab"] + train[1:],
        minlength=(CFG["vocab"] + 1) ** 2 * CFG["vocab"],
    ).reshape((CFG["vocab"] + 1) ** 2, CFG["vocab"])
    tri_counts = np.bincount(
        np.concatenate([np.array([bos]), train[:-2]]) * (CFG["vocab"] + 1)
        + train[:-1], minlength=(CFG["vocab"] + 1) ** 2)
    tri_ctx = np.concatenate([
        (np.concatenate([np.full((x.shape[0], 1), bos), x[:, :-1]], 1)
         .reshape(-1) * (CFG["vocab"] + 1) + x.reshape(-1))
        for x, _ in pairs])
    results.append(score_count_model("trigram", 3, tri_joint, tri_counts,
                                     tri_ctx, target, "add-1"))
    return results, n


@torch.no_grad()
def throughput(model, batch, warmup=5, iters=20):
    """Median forward latency on a fixed batch; naive implementation, not a kernel."""
    model.eval()
    x, _ = batch
    for _ in range(warmup):
        model(x)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        model(x)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    times = np.array(times)
    med = float(np.median(times))
    return {"median_ms": med * 1000, "mean_ms": float(times.mean() * 1000),
            "p90_ms": float(np.percentile(times, 90) * 1000),
            "tokens_per_s": float(x.numel() / med),
            "tokens": int(x.numel()), "iters": iters, "warmup": warmup}


def param_breakdown(model):
    b = {"embedding": 0, "attention": 0, "router": 0,
         "experts": 0, "norms": 0, "head": 0}
    for name, p in model.named_parameters():
        n = p.numel()
        if name.startswith("tok."):
            b["embedding"] += n
        elif name.startswith("head."):
            b["head"] += n
        elif ".moe.experts." in name:
            b["experts"] += n
        elif ".moe.router." in name:
            b["router"] += n
        elif ".attn." in name:
            b["attention"] += n
        elif ".n1." in name or ".n2." in name or name.startswith("norm."):
            b["norms"] += n
        else:
            b["other"] = b.get("other", 0) + n
    total = sum(p.numel() for p in model.parameters())
    active = total - b["experts"] + b["experts"] * CFG["k"] / CFG["E"]
    return b, total, int(round(active))


def run_checks(model):
    checks = []

    def add(name, expected, observed, ok):
        checks.append({"name": name, "expected": expected,
                       "observed": observed, "pass": bool(ok)})

    torch.manual_seed(42)
    fresh = M.OLMoE(**CFG)
    mats = [p.detach().flatten() for n, p in fresh.named_parameters()
            if p.dim() == 2 and not n.startswith("tok.")]
    allw = torch.cat(mats)
    add("truncated-normal init", "std 0.02, |w| <= 0.06",
        f"std {allw.std():.4f}, max {allw.abs().max():.4f}",
        abs(allw.std().item() - 0.02) < 0.002 and allw.abs().max().item() <= 0.0601)

    norm = M.RMSNorm(CFG["dim"])
    x = torch.randn(4, 7, CFG["dim"]) * 2 + 0.5
    rms = norm(x).pow(2).mean(-1).sqrt()
    err = (rms - 1).abs().max().item()
    add("RMSNorm", "RMS(y) = 1", f"max |RMS-1| = {err:.2e}", err < 1e-4)

    x = torch.randn(2, 4, 9, 16)
    y = M.rope(x)
    err = (x.norm(dim=-1) - y.norm(dim=-1)).abs().max().item()
    add("RoPE", "rotation preserves ||x||", f"max norm diff = {err:.2e}", err < 1e-5)

    x = TRAIN_BATCHES[0][0][:1]
    x2 = x.clone()
    x2[0, -1] = (x2[0, -1] + 1) % CFG["vocab"]
    with torch.no_grad():
        l1, l2 = model(x)[0], model(x2)[0]
    err = (l1[:, :-1] - l2[:, :-1]).abs().max().item()
    add("causal attention", "future tokens cannot change past logits",
        f"max diff = {err:.2e}", err < 1e-5)

    batch = TRAIN_BATCHES[0]
    logits_list = collect_router_logits(model, [batch])
    with torch.no_grad():
        _, lb, z = model(batch[0])
    k, E = CFG["k"], CFG["E"]
    manual_lb, manual_z = [], []
    topk_ok, renorm_ok, assign_ok = True, True, True
    max_topk_sum = 0.0
    N = 0
    for lg in logits_list:
        p = torch.softmax(lg.float(), -1)
        N = p.shape[0]
        w, i = torch.topk(p, k, -1)
        share = torch.bincount(i.reshape(-1), minlength=E).float() / (N * k)
        manual_lb.append((E * (share * p.mean(0)).sum()).item())
        manual_z.append(torch.logsumexp(lg.float(), -1).pow(2).mean().item())
        max_topk_sum = max(max_topk_sum, w.sum(-1).max().item())
        topk_ok &= bool((w.sum(-1) <= 1 + 1e-6).all())
        renorm_ok &= bool(torch.allclose(w.sum(-1), p.topk(k, -1).values.sum(-1), atol=1e-6))
        assign_ok &= bool(torch.bincount(i.reshape(-1), minlength=E).sum().item() == N * k)
    mlb, mz = sum(manual_lb) / len(manual_lb), sum(manual_z) / len(manual_z)
    add("load-balancing loss", "E * sum(f_i * P_i)",
        f"manual {mlb:.6f} vs module {lb.item():.6f}", abs(mlb - lb.item()) < 1e-6)
    add("router z-loss", "mean(logsumexp(logits)^2)",
        f"manual {mz:.6f} vs module {z.item():.6f}", abs(mz - z.item()) < 1e-6)
    add("top-k weights", "k = 8, no renorm, sum <= 1",
        f"max top-8 mass {max_topk_sum:.4f}", topk_ok and renorm_ok)
    add("dropless routing", "every token gets exactly k experts",
        f"{N * k:,} assignments for {N:,} tokens", assign_ok)

    total = sum(p.numel() for p in model.parameters())
    _, total2, _ = param_breakdown(model)
    add("parameter count", "named params == total",
        f"{total:,} == {total2:,}", total == total2)
    return checks


def ema(x, alpha=0.08):
    out, v = [], None
    for xi in x:
        v = xi if v is None else alpha * xi + (1 - alpha) * v
        out.append(v)
    return np.array(out)


def save(fig, name):
    p = GRAPHS / name
    fig.savefig(p, facecolor="white")
    plt.close(fig)
    return p


def plot_training(hist, milestones):
    s = np.array(hist["step"])
    ce = np.array(hist["ce"])
    ms = np.array([m["step"] for m in milestones])
    val = np.array([m["eval_ce"] for m in milestones])
    fig, axs = plt.subplots(2, 2, figsize=(11, 6.6), constrained_layout=True)
    ax = axs[0, 0]
    ax.plot(s, ce, color=C["blue"], lw=0.8, alpha=0.18)
    ax.plot(s, ema(ce), color=C["blue"], lw=2.0, label="train (EMA)")
    ax.plot(ms, val, color=C["orange"], lw=2.0, marker="o", ms=3.5, label="validation")
    ax.set_title("cross-entropy: train vs held-out validation", loc="left")
    ax.set_xlabel("step")
    ax.set_yscale("log")
    ax.grid(True, axis="y")
    ax.legend(loc="upper right")
    ax.annotate(f"{val[-1]:.3f}", xy=(ms[-1], val[-1]), xytext=(-4, 8),
                textcoords="offset points", ha="right", fontsize=9,
                color=C["orange"], fontweight="600")
    panels = [
        (hist["total"], "total loss = CE + 0.01*LB + 0.001*z", C["ink"], True),
        (hist["lb"], "load-balancing loss (uniform = 1.0)", C["green"], False),
        (hist["z"], "router z-loss", C["purple"], False),
    ]
    for ax, (y, title, color, logy) in zip(axs.ravel()[1:], panels):
        y = np.array(y)
        ax.plot(s, y, color=color, lw=0.8, alpha=0.20)
        ax.plot(s, ema(y), color=color, lw=2.0)
        ax.set_title(title, loc="left")
        ax.set_xlabel("step")
        ax.grid(True, axis="y")
        if logy:
            ax.set_yscale("log")
        if title.startswith("load"):
            ax.axhline(1.0, color=C["gray"], ls="--", lw=1.1)
        ax.annotate(f"{ema(y)[-1]:.3g}", xy=(s[-1], ema(y)[-1]),
                    xytext=(-4, 8), textcoords="offset points",
                    ha="right", fontsize=9, color=color, fontweight="600")
    for ax in axs.ravel():
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    return save(fig, "g01_training_curves.png")


def plot_utilization(routing):
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True,
                            constrained_layout=True)
    for li, (ax, st) in enumerate(zip(axs, routing)):
        share = np.array(st["share"]) * 100
        colors = [C["orange"] if v == share.max() else C["blue"] for v in share]
        ax.bar(np.arange(CFG["E"]), share, color=colors, width=0.82)
        ax.axhline(100 / CFG["E"], color=C["gray"], ls="--", lw=1.2,
                   label=f"uniform {100 / CFG['E']:.2f}%")
        ax.set_title(f"layer {li + 1}", loc="left")
        ax.set_xlabel("expert index")
        ax.set_xlim(-1, CFG["E"])
        ax.grid(True, axis="y")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.text(0.985, 0.96,
                f"max {share.max():.2f}%\nmin {share.min():.2f}%\ndead {st['dead']}",
                transform=ax.transAxes, ha="right", va="top", fontsize=8.5,
                color=C["muted"], bbox=dict(boxstyle="round,pad=0.35",
                                            fc="white", ec="#e4e7ee", lw=0.8))
    axs[0].set_ylabel("share of top-8 assignments (%)")
    axs[0].legend(loc="upper left", fontsize=8.5)
    return save(fig, "g02_expert_utilization.png")


def plot_entropy(logits_list):
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.9), constrained_layout=True)
    cols = [C["blue"], C["orange"]]
    for li, lg in enumerate(logits_list):
        p = torch.softmax(lg.float(), -1)
        ent = (-(p.clamp_min(1e-12).log() * p).sum(-1)) / math.log(CFG["E"])
        top8 = torch.topk(p, CFG["k"], -1).values.sum(-1)
        axs[0].hist(ent.numpy(), bins=40, alpha=0.55, color=cols[li],
                    label=f"layer {li + 1}")
        axs[1].hist(top8.numpy(), bins=40, alpha=0.55, color=cols[li],
                    label=f"layer {li + 1}")
    axs[0].axvline(1.0, color=C["gray"], ls="--", lw=1.1,
                   label="uniform over 64")
    axs[0].axvline(math.log(8) / math.log(64), color=C["red"], ls=":", lw=1.2,
                   label="uniform over top-8")
    axs[0].set_title("how spread out is each token's routing?", loc="left")
    axs[0].set_xlabel("normalized entropy  H(p) / ln(64)")
    axs[0].set_ylabel("tokens")
    axs[1].axvline(8 / 64, color=C["gray"], ls="--", lw=1.1,
                   label="uniform 8/64")
    axs[1].set_title("how much mass sits on the chosen 8?", loc="left")
    axs[1].set_xlabel("top-8 probability mass")
    for ax in axs:
        ax.grid(True, axis="y")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(fontsize=8)
    return save(fig, "g03_routing_entropy.png")


def plot_heatmap(logits_list, seq_bytes):
    p_seq = [torch.softmax(lg.float(), -1).reshape(1, len(seq_bytes), CFG["E"])[0].numpy()
             for lg in logits_list]
    vmax = max(float(np.percentile(p, 99.5)) for p in p_seq)
    fig, axs = plt.subplots(1, 2, figsize=(12, 7.2), sharey=True,
                            constrained_layout=True)
    labels = [chr(b) if 32 <= b < 127 else "\u00b7" for b in seq_bytes]
    im = None
    for li, (ax, p) in enumerate(zip(axs, p_seq)):
        im = ax.imshow(p, aspect="auto", cmap="Blues", vmin=0, vmax=vmax,
                       interpolation="nearest")
        top = np.argsort(-p, axis=1)[:, :8]
        for t in range(len(seq_bytes)):
            ax.scatter(top[t], np.full(8, t), s=9, facecolors="none",
                       edgecolors=C["orange"], linewidths=0.7)
        ax.set_yticks(range(len(seq_bytes)))
        ax.set_yticklabels(labels, fontsize=6.5, family="monospace")
        ax.set_xlabel("expert index")
        ax.set_title(f"layer {li + 1}", loc="left")
    fig.colorbar(im, ax=axs, shrink=0.72, label="router probability")
    return save(fig, "g04_routing_heatmap.png")


def plot_ablation(main_stats, noaux_stats):
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True,
                            constrained_layout=True)
    x = np.arange(CFG["E"])
    w = 0.4
    for li, ax in enumerate(axs):
        m = np.array(main_stats[li]["share"]) * 100
        n = np.array(noaux_stats[li]["share"]) * 100
        ax.bar(x - w / 2, m, width=w, color=C["blue"], label="with LB loss (0.01)")
        ax.bar(x + w / 2, n, width=w, color=C["orange"], label="without LB loss")
        ax.axhline(100 / CFG["E"], color=C["gray"], ls="--", lw=1.2,
                   label="uniform")
        ax.set_title(f"layer {li + 1}", loc="left")
        ax.set_xlabel("expert index")
        ax.set_xlim(-1, CFG["E"])
        ax.grid(True, axis="y")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.text(0.985, 0.96,
                f"max {m.max():.2f}% vs {n.max():.2f}%\n"
                f"CV {main_stats[li]['cv']:.2f} vs {noaux_stats[li]['cv']:.2f}\n"
                f"dead {main_stats[li]['dead']} vs {noaux_stats[li]['dead']}",
                transform=ax.transAxes, ha="right", va="top", fontsize=8.5,
                color=C["muted"], bbox=dict(boxstyle="round,pad=0.35",
                                            fc="white", ec="#e4e7ee", lw=0.8))
    axs[0].set_ylabel("share of top-8 assignments (%)")
    axs[0].legend(loc="upper left", fontsize=8)
    return save(fig, "g05_aux_ablation.png")


def plot_params(pb, total, active):
    k, E = CFG["k"], CFG["E"]
    labels = ["experts (active)", "experts (inactive)", "attention",
              "router", "embed + head", "norms"]
    colors = [C["blue"], "#d7dce6", C["green"], C["purple"], C["orange"], "#0b7285"]
    total_vals = [pb["experts"] * k / E, pb["experts"] * (1 - k / E),
                  pb["attention"], pb["router"], pb["embedding"] + pb["head"],
                  pb["norms"]]
    active_vals = [pb["experts"] * k / E, 0, pb["attention"], pb["router"],
                   pb["embedding"] + pb["head"], pb["norms"]]
    fig, ax = plt.subplots(figsize=(10, 4.2), constrained_layout=True)
    for row, vals in ((1, total_vals), (0, active_vals)):
        left = 0
        for v, c, lab in zip(vals, colors, labels):
            if v <= 0:
                continue
            ax.barh(row, v, left=left, color=c, height=0.5,
                    label=lab if row == 1 else None,
                    edgecolor="white", linewidth=0.6)
            left += v
    ax.set_yticks([1, 0])
    ax.set_yticklabels(["total parameters", "active per token"])
    ax.set_xlabel("parameters")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
    ax.set_title("parameter budget: memory for 64 experts, compute for 8", loc="left")
    ax.grid(True, axis="x")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.text(total, 1.34, f"{total:,}", ha="right", va="bottom", fontsize=9,
            color=C["ink"], fontweight="600")
    ax.text(active, 0.34, f"{active:,}  ({100 * active / total:.1f}%)",
            ha="right", va="bottom", fontsize=9, color=C["ink"], fontweight="600")
    ax.set_xlim(0, total * 1.02)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.24), fontsize=8)
    return save(fig, "g06_parameter_budget.png")


def plot_benchmarks(classical, dense_test, dense_total_test, moe_test):
    names = ([r["name"] for r in classical]
             + ["dense active", "dense total", "OLMoE top-8"])
    ces = ([r["ce"] for r in classical]
           + [dense_test["ce"], dense_total_test["ce"], moe_test["ce"]])
    top1 = ([100 * r["top1"] for r in classical]
            + [100 * dense_test["top1"], 100 * dense_total_test["top1"],
               100 * moe_test["top1"]])
    colors = ([C["gray"]] * len(classical)
              + [C["orange"], C["purple"], C["blue"]])
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    panels = [
        (axs[0], ces, "test cross-entropy (lower is better)", "{:.3f}"),
        (axs[1], top1, "test top-1 accuracy (higher is better)", "{:.1f}%"),
    ]
    for ax, vals, title, fmt in panels:
        y = np.arange(len(names))
        ax.barh(y, vals, color=colors, height=0.66)
        ax.set_yticks(y)
        ax.set_yticklabels(names)
        ax.invert_yaxis()
        ax.set_title(title, loc="left")
        ax.grid(True, axis="x")
        span = max(vals) if max(vals) > 0 else 1.0
        for yi, v in zip(y, vals):
            ax.text(v + 0.015 * span, yi, fmt.format(v), va="center",
                    fontsize=8.5, color=C["ink"])
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axs[0].set_xlabel("nats per byte")
    axs[1].set_xlabel("percent")
    axs[1].set_xlim(0, max(top1) * 1.16)
    return save(fig, "g07_benchmarks.png")


def plot_category_ce(moe_test, dense_test, dense_total_test):
    cats = moe_test["categories"]
    names = [c["name"] for c in cats]
    moe = [c["ce"] if c["ce"] is not None else 0.0 for c in cats]
    dense = [c["ce"] if c["ce"] is not None else 0.0 for c in cats]
    dense_total = [c["ce"] if c["ce"] is not None else 0.0
                   for c in dense_total_test["categories"]]
    x = np.arange(len(names))
    w = 0.27
    fig, ax = plt.subplots(figsize=(10, 4.5), constrained_layout=True)
    ax.bar(x - w, moe, w, color=C["blue"], label="OLMoE top-8")
    ax.bar(x, dense, w, color=C["orange"], label="dense active-matched")
    ax.bar(x + w, dense_total, w, color=C["purple"],
           label="dense total-matched")
    ax.axhline(math.log(CFG["vocab"]), color=C["gray"], ls="--", lw=1.1,
               label="uniform")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylabel("test cross-entropy (nats/byte)")
    ax.set_title("where the error lives, by target byte category", loc="left")
    ax.grid(True, axis="y")
    for i, c in enumerate(cats):
        ax.text(i, max(moe[i], dense[i], dense_total[i]) + 0.08,
                f"n={c['tokens']:,}", ha="center", fontsize=7.5,
                color=C["muted"])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="upper left", fontsize=8.5)
    return save(fig, "g08_category_ce.png")


def plot_specialization(spec):
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.3), constrained_layout=True)
    im = None
    for li, (ax, layer) in enumerate(zip(axs, spec)):
        cats = layer["categories"]
        mat = np.array([c["distribution"] for c in cats])
        im = ax.imshow(mat, aspect="auto", cmap="Blues", vmin=0,
                       vmax=max(0.02, float(mat.max())))
        ax.set_yticks(range(len(cats)))
        ax.set_yticklabels([c["name"] for c in cats])
        ax.set_xlabel("expert index")
        ax.set_title(f"layer {li + 1}", loc="left")
        for yi, c in enumerate(cats):
            if c["top_expert"] is not None:
                ax.scatter(c["top_expert"], yi, s=26, facecolors="none",
                           edgecolors=C["orange"], linewidths=1.1)
    fig.colorbar(im, ax=axs, shrink=0.82,
                 label="share of category's top-8 assignments")
    return save(fig, "g09_specialization.png")


def plot_calibration(moe_test, dense_test, dense_total_test):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.3), constrained_layout=True)
    ax = axs[0]
    ax.plot([0, 1], [0, 1], color=C["gray"], ls="--", lw=1.1, label="perfect")
    for name, test, color in [("OLMoE top-8", moe_test, C["blue"]),
                              ("dense active", dense_test, C["orange"]),
                              ("dense total", dense_total_test, C["purple"])]:
        cal = [b for b in test["calibration"] if b["count"] > 0]
        ax.plot([b["conf"] for b in cal], [b["acc"] for b in cal],
                marker="o", ms=3.5, lw=1.6, color=color,
                label=f"{name} (ECE {test['ece']:.3f})")
    ax.set_xlabel("mean predicted confidence")
    ax.set_ylabel("empirical top-1 accuracy")
    ax.set_title("reliability diagram", loc="left")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True)
    ax.legend(fontsize=8, loc="upper left")
    ax = axs[1]
    for name, test, color in [("OLMoE top-8", moe_test, C["blue"]),
                              ("dense active", dense_test, C["orange"]),
                              ("dense total", dense_total_test, C["purple"])]:
        cal = [b for b in test["calibration"] if b["count"] > 0]
        ax.bar([(b["lo"] + b["hi"]) / 2 for b in cal],
               [b["count"] for b in cal], width=0.055, alpha=0.45,
               color=color, label=name)
    ax.set_xlabel("max softmax probability")
    ax.set_ylabel("tokens")
    ax.set_title("confidence histogram", loc="left")
    ax.grid(True, axis="y")
    ax.legend(fontsize=8)
    for ax in axs:
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    return save(fig, "g10_calibration.png")


def plot_layer_agreement(agreement):
    hist = agreement["overlap_hist"]
    fig, ax = plt.subplots(figsize=(8.4, 3.9), constrained_layout=True)
    x = np.arange(len(hist))
    ax.bar(x, hist, color=C["blue"], width=0.7)
    ax.axvline(agreement["expected_overlap"], color=C["orange"], ls="--",
               lw=1.2,
               label=f"random expectation {agreement['expected_overlap']:.1f}")
    ax.set_xlabel("experts shared by the layer-1 and layer-2 top-8 sets")
    ax.set_ylabel("tokens")
    ax.set_title(f"layer agreement: mean Jaccard "
                 f"{agreement['jaccard_mean']:.3f}", loc="left")
    ax.grid(True, axis="y")
    ax.legend(fontsize=8.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    return save(fig, "g11_layer_agreement.png")


def plot_k_sweep(rows, dense_ce, dense_active):
    fig, ax = plt.subplots(figsize=(8.8, 4.2), constrained_layout=True)
    x = [r["active"] / 1000 for r in rows]
    y = [r["ce"] for r in rows]
    ax.plot(x, y, color=C["blue"], lw=2.0, marker="o", ms=5,
            label="OLMoE, inference k sweep")
    for r in rows:
        ax.annotate(f"k={r['k']}", (r["active"] / 1000, r["ce"]),
                    textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=8.5, color=C["ink"])
    ax.axhline(dense_ce, color=C["orange"], ls="--", lw=1.3,
               label=f"dense baseline (CE {dense_ce:.3f})")
    ax.axvline(dense_active / 1000, color=C["orange"], ls=":", lw=1.1,
               alpha=0.8)
    ax.set_xlabel("active parameters per token (thousands)")
    ax.set_ylabel("test cross-entropy")
    ax.set_title("quality versus active width at inference", loc="left")
    ax.grid(True)
    ax.legend(fontsize=8.5, loc="best")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    return save(fig, "g12_k_sweep.png")


def failure_rows(moe_test, dense_test, spec, routing, agreement, tp_moe, tp_dense):
    cats = [c for c in moe_test["categories"] if c["ce"] is not None]
    worst = max(cats, key=lambda c: c["ce"])
    best = min(cats, key=lambda c: c["ce"])
    dmap = {c["name"]: c for c in dense_test["categories"]}
    worst_dense = dmap.get(worst["name"])
    n_dead = sum(s["dead"] for s in routing)
    dead_phrase = (f"{n_dead} expert{'s' if n_dead != 1 else ''} "
                   f"{'fall' if n_dead != 1 else 'falls'}")
    rows = [
        ["Rare byte classes",
         f"{worst['name']}: CE {worst['ce']:.3f} on {worst['tokens']:,} bytes "
         f"({100 * worst['share']:.1f}% of test); best category is "
         f"{best['name']} at {best['ce']:.3f}"
         + (f"; dense {worst_dense['ce']:.3f}" if worst_dense
            and worst_dense["ce"] is not None else ""),
         "The model is weakest where the training signal is thin. Byte-level "
         "tokenization spreads 256 symbols over the corpus, so rare UTF-8 and "
         "control bytes receive few updates."],
        ["Miscalibration",
         f"ECE {moe_test['ece']:.3f}, MCE {moe_test['mce']:.3f}, Brier "
         f"{moe_test['brier']:.3f}",
         "Softmax confidence is not a calibrated probability of correctness. "
         "Use cross-entropy or top-k accuracy for model comparison, not raw "
         "confidence."],
        ["Router load imbalance",
         f"busiest expert {100 * max(s['max_share'] for s in routing):.2f}% of "
         f"assignments ({max(s['max_share'] for s in routing) * CFG['E']:.2f}x "
         f"uniform); {dead_phrase} below a quarter "
         f"of uniform",
         "The LB loss keeps the router usable but does not make it uniform. A "
         "few experts do more work; at larger scale this is a capacity and "
         "throughput issue."],
    ]
    if agreement:
        ratio = (agreement["jaccard_mean"]
                 / max(agreement["expected_jaccard"], 1e-9))
        if ratio < 0.85:
            layer_txt = ("The two routers agree less than chance at this "
                         "checkpoint: the layers are learning different routing "
                         "patterns, not a shared partition.")
        elif ratio < 1.35:
            layer_txt = ("The two routers are close to independent at this "
                         "checkpoint: the second layer is not copying the first, "
                         "but it is also not learning a strongly complementary "
                         "partition.")
        else:
            layer_txt = ("The two routers agree more than chance: some experts are "
                         "reused across layers, so the parameter count overstates "
                         "the amount of independent computation.")
        rows.append([
            "Layer redundancy",
            f"mean top-8 Jaccard {agreement['jaccard_mean']:.3f} (random "
            f"{agreement['expected_jaccard']:.3f}); mean overlap "
            f"{agreement['overlap_mean']:.2f} of {CFG['k']}",
            layer_txt])
    rows += [
        ["Naive MoE is slow",
         f"forward {tp_moe['median_ms']:.1f} ms vs {tp_dense['median_ms']:.1f} "
         f"ms dense ({tp_moe['median_ms'] / max(tp_dense['median_ms'], 1e-9):.2f}x); "
         f"{tp_moe['tokens_per_s']:.0f} vs {tp_dense['tokens_per_s']:.0f} "
         f"tokens/s",
         "The implementation loops over 64 experts in Python. It is "
         "correctness-first, not an optimized grouped-GEMM kernel; the "
         "wall-clock is not a claim about MoE efficiency."],
        ["Sample quality",
         "qualitative only; see section 10",
         "At this scale and context length, samples are not a language-quality "
         "claim. They verify that the tokenizer, router, experts, and LM head are "
         "wired correctly."],
        ["Single dataset, single seed",
         "WikiText-2 only; one main seed; one short LB ablation",
         "No variance bars, no downstream tasks, no scaling claim. The "
         "benchmarks are small-scale sanity checks."],
    ]
    return rows


def main():
    t_start = time.perf_counter()
    print("OLMoE on WikiText-2")
    print(f"  data: {DATA_DIR}")
    print(f"  train {len(TRAIN_DATA):,} bytes | val {len(VAL_DATA):,} bytes "
          f"| test {len(TEST_DATA):,} bytes")
    print(f"  config: {CFG}")
    print(f"  budget: {MAX_STEPS:,} steps / {MAX_SECONDS:.0f}s; "
          f"ablation {ABLATION_STEPS:,} steps / {ABLATION_SECONDS:.0f}s")

    print("\n[1/5] main run (LB 0.01 + z 0.001)")
    main_run = train_run(MAX_STEPS, LB_W, Z_W, seed=0, data_seed=123,
                         sample_steps=SAMPLE_STEPS, max_seconds=MAX_SECONDS,
                         collect_samples=True)
    print(f"  done: {main_run['steps']:,} steps in {main_run['seconds']:.1f}s "
          f"({main_run['ms_per_step']:.0f} ms/step), best val "
          f"{main_run['best_val']:.4f} @ {main_run['best_step']:,}")

    print("\n[2/5] ablation: no load-balancing loss")
    noaux_run = train_run(ABLATION_STEPS, 0.0, Z_W, seed=0, data_seed=123,
                          sample_steps=(), max_seconds=ABLATION_SECONDS,
                          collect_samples=False)
    print(f"  done: {noaux_run['steps']:,} steps in {noaux_run['seconds']:.1f}s")

    print(f"\n[3/5] dense baseline: h={DENSE_H}, same "
          f"{main_run['steps']:,} steps, same seed and data order")
    dense_run = train_dense_run(main_run["steps"], seed=0, data_seed=123,
                                max_seconds=MAX_SECONDS)
    print(f"  done: {dense_run['steps']:,} steps in "
          f"{dense_run['seconds']:.1f}s ({dense_run['ms_per_step']:.0f} "
          f"ms/step), best val {dense_run['best_val']:.4f}")

    print(f"\n[3b/5] total-matched dense baseline: h={DENSE_TOTAL_H}, same "
          f"{main_run['steps']:,} steps, same seed and data order")
    dense_total_run = train_dense_run(main_run["steps"], seed=0, data_seed=123,
                                      max_seconds=MAX_SECONDS,
                                      h=DENSE_TOTAL_H, label="dense-total")
    print(f"  done: {dense_total_run['steps']:,} steps in "
          f"{dense_total_run['seconds']:.1f}s "
          f"({dense_total_run['ms_per_step']:.0f} ms/step), best val "
          f"{dense_total_run['best_val']:.4f}")

    print("\n[4/5] baselines, neural metrics, routing analysis, throughput")
    classical, n_bench = ngram_baselines()
    model = main_run["model"]
    main_at_ablation = min(main_run["milestones"],
                           key=lambda m: abs(m["step"] - noaux_run["steps"]))
    noaux_stats = routing_stats(collect_router_logits(noaux_run["model"], VAL_BATCHES))
    noaux_ce = eval_ce(noaux_run["model"], VAL_BATCHES)
    routing_logits, routing_targets = collect_routing_with_targets(model, VAL_BATCHES)
    final_routing = routing_stats(routing_logits)
    spec = specialization_stats(routing_logits, routing_targets)
    agreement = layer_agreement(routing_logits)
    train_eval = eval_ce(model, TRAIN_BATCHES)
    val_eval = eval_ce(model, VAL_BATCHES)
    moe_test = eval_neural(model, TEST_BATCHES_FIXED)
    dense_test = eval_neural(dense_run["model"], TEST_BATCHES_FIXED)
    dense_total_test = eval_neural(dense_total_run["model"], TEST_BATCHES_FIXED)
    k_sweep = routing_k_sweep(model, TEST_BATCHES_FIXED)
    random_control = routing_random_control(model, TEST_BATCHES_FIXED)
    tp_moe = throughput(model, TEST_BATCHES_FIXED[0])
    tp_dense = throughput(dense_run["model"], TEST_BATCHES_FIXED[0])
    tp_dense_total = throughput(dense_total_run["model"], TEST_BATCHES_FIXED[0])
    failures = failure_rows(moe_test, dense_test, spec, final_routing,
                            agreement, tp_moe, tp_dense)
    test_eval = moe_test["ce"]

    print("\n[5/5] checks, samples, figures")
    checks = run_checks(model)

    seq_bytes = list(VAL_DATA[1000:1032].tolist())
    seq_text = sanitize(bytes(seq_bytes))
    ids = torch.tensor([seq_bytes], device=DEVICE, dtype=torch.long)
    seq_logits = collect_router_logits(model, [(ids, ids)])
    pos = next((i for i, b in enumerate(seq_bytes) if i >= 8 and 32 <= b < 127), 8)
    grid_probs = [torch.softmax(lg.float(), -1)[pos].tolist() for lg in seq_logits]
    token = chr(seq_bytes[pos]) if 32 <= seq_bytes[pos] < 127 else "?"

    final_samples = [
        {"label": "greedy (T = 0)", "text": generate(model, "The", SAMPLE_TOKENS, 0.0, seed=7)},
        {"label": "T = 0.5", "text": generate(model, "The", SAMPLE_TOKENS, 0.5, seed=8)},
        {"label": "T = 0.8", "text": generate(model, "The", SAMPLE_TOKENS, 0.8, seed=9)},
        {"label": "T = 1.0", "text": generate(model, "The", SAMPLE_TOKENS, 1.0, seed=10)},
    ]

    pb, total, active = param_breakdown(model)
    device_name = (torch.cuda.get_device_name(0)
                   if DEVICE.type == "cuda" else "CPU")
    tokens_seen = main_run["steps"] * BATCH * SEQ_LEN
    epochs = tokens_seen / len(TRAIN_DATA)
    best = min(main_run["milestones"], key=lambda m: m["eval_ce"])
    dense_active_params = sum(p.numel()
                              for p in dense_run["model"].parameters())
    dense_total_params = sum(p.numel()
                             for p in dense_total_run["model"].parameters())
    metrics = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "device": str(DEVICE),
        "device_name": device_name,
        "kaggle": bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE")),
        "config": CFG,
        "training": {
            "steps": main_run["steps"], "max_steps": MAX_STEPS,
            "max_seconds": MAX_SECONDS,
            "batch": BATCH, "seq_len": SEQ_LEN, "lr": LR,
            "optimizer": "AdamW", "eps": 1e-8,
            "lb_weight": LB_W, "z_weight": Z_W,
            "tokens_seen": tokens_seen, "epochs": epochs,
            "seconds": main_run["seconds"], "ms_per_step": main_run["ms_per_step"],
            "stopped_early": main_run["stopped_early"],
            "best_step": main_run["best_step"], "best_val_ce": main_run["best_val"],
            "train_eval_ce": train_eval, "val_eval_ce": val_eval,
            "test_ce": test_eval, "test_ppl": math.exp(test_eval),
            "test_bpb": test_eval / math.log(2),
            "history": main_run["history"],
            "milestones": main_run["milestones"],
        },
        "params": {"total": total, "active": active,
                   "breakdown": pb,
                   "active_experts": int(round(pb["experts"] * CFG["k"] / CFG["E"]))},
        "routing_final": final_routing,
        "routing_analysis": {"specialization": spec,
                             "layer_agreement": agreement,
                             "k_sweep": k_sweep,
                             "random_control": random_control},
        "benchmarks": {
            "n_test_tokens": n_bench,
            "classical": classical,
            "dense": {
                "config": {"vocab": CFG["vocab"], "dim": CFG["dim"],
                           "L": CFG["L"], "nh": CFG["nh"], "h": DENSE_H},
                "params": {"total": dense_active_params,
                           "active": dense_active_params},
                "training": {
                    "steps": dense_run["steps"],
                    "seconds": dense_run["seconds"],
                    "ms_per_step": dense_run["ms_per_step"],
                    "best_step": dense_run["best_step"],
                    "best_val_ce": dense_run["best_val"],
                    "stopped_early": dense_run["stopped_early"],
                    "history": dense_run["history"],
                    "milestones": dense_run["milestones"],
                },
                "test": dense_test,
            },
            "dense_total": {
                "config": {"vocab": CFG["vocab"], "dim": CFG["dim"],
                           "L": CFG["L"], "nh": CFG["nh"],
                           "h": DENSE_TOTAL_H},
                "params": {"total": dense_total_params,
                           "active": dense_total_params},
                "training": {
                    "steps": dense_total_run["steps"],
                    "seconds": dense_total_run["seconds"],
                    "ms_per_step": dense_total_run["ms_per_step"],
                    "best_step": dense_total_run["best_step"],
                    "best_val_ce": dense_total_run["best_val"],
                    "stopped_early": dense_total_run["stopped_early"],
                    "history": dense_total_run["history"],
                    "milestones": dense_total_run["milestones"],
                },
                "test": dense_total_test,
            },
            "moe_test": moe_test,
        },
        "throughput": {"batch_tokens": int(TEST_BATCHES_FIXED[0][0].numel()),
                       "moe": tp_moe, "dense": tp_dense,
                       "dense_total": tp_dense_total},
        "failure_modes": failures,
        "ablation": {
            "steps": ABLATION_STEPS, "actual_steps": noaux_run["steps"],
            "lb_weight": 0.0, "z_weight": Z_W,
            "seconds": noaux_run["seconds"],
            "eval_ce": noaux_ce,
            "routing": noaux_stats,
            "main_eval_ce_at_step": main_at_ablation["eval_ce"],
            "main_routing_at_step": main_at_ablation["routing"],
            "step": main_at_ablation["step"],
        },
        "samples": {"progression": main_run["samples"], "final": final_samples},
        "expert_grid": {"token": token, "position": pos,
                        "sequence": seq_text, "probs": grid_probs},
        "checks": checks,
        "corpus": {
            "name": "WikiText-2",
            "train_bytes": len(TRAIN_DATA),
            "val_bytes": len(VAL_DATA),
            "test_bytes": len(TEST_DATA),
            "raw_train_bytes": TRAIN_RAW,
            "raw_test_bytes": TEST_RAW,
            "vocab": CFG["vocab"],
            "tokenizer": "byte-level UTF-8",
        },
    }

    with open(EVAL_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()},
               CKPT / "olmoe_final.pt")
    torch.save({k: v.detach().cpu() for k, v in noaux_run["model"].state_dict().items()},
               CKPT / "olmoe_noaux.pt")
    torch.save({k: v.detach().cpu() for k, v in dense_run["model"].state_dict().items()},
               CKPT / "dense_baseline.pt")
    torch.save({k: v.detach().cpu()
                for k, v in dense_total_run["model"].state_dict().items()},
               CKPT / "dense_total.pt")
    manifest = {
        "olmoe_final.pt": {
            "config": CFG, "steps": main_run["steps"],
            "best_step": main_run["best_step"], "best_val_ce": main_run["best_val"],
            "seed": 0, "lb_weight": LB_W, "z_weight": Z_W,
            "note": "best-validation state_dict; not resumable (optimizer state not saved)",
        },
        "olmoe_noaux.pt": {
            "config": CFG, "steps": noaux_run["steps"],
            "seed": 0, "lb_weight": 0.0, "z_weight": Z_W,
            "note": "no-load-balancing ablation; state_dict only",
        },
        "dense_baseline.pt": {
            "config": {"vocab": CFG["vocab"], "dim": CFG["dim"],
                       "L": CFG["L"], "nh": CFG["nh"], "h": DENSE_H},
            "steps": dense_run["steps"],
            "best_step": dense_run["best_step"],
            "best_val_ce": dense_run["best_val"],
            "seed": 0,
            "note": "matched-active dense SwiGLU baseline; state_dict only",
        },
        "dense_total.pt": {
            "config": {"vocab": CFG["vocab"], "dim": CFG["dim"],
                       "L": CFG["L"], "nh": CFG["nh"], "h": DENSE_TOTAL_H},
            "steps": dense_total_run["steps"],
            "best_step": dense_total_run["best_step"],
            "best_val_ce": dense_total_run["best_val"],
            "seed": 0,
            "note": "total-parameter-matched dense SwiGLU baseline; state_dict only",
        },
    }
    with open(CKPT / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    plot_training(main_run["history"], main_run["milestones"])
    plot_utilization(final_routing)
    plot_entropy(routing_logits)
    plot_heatmap(seq_logits, seq_bytes)
    plot_ablation(main_at_ablation["routing"], noaux_stats)
    plot_params(pb, total, active)
    plot_benchmarks(classical, dense_test, dense_total_test, moe_test)
    plot_category_ce(moe_test, dense_test, dense_total_test)
    plot_specialization(spec)
    plot_calibration(moe_test, dense_test, dense_total_test)
    if agreement:
        plot_layer_agreement(agreement)
    plot_k_sweep(k_sweep, dense_test["ce"], dense_active_params)

    passed = sum(c["pass"] for c in checks)
    print(f"\nchecks: {passed}/{len(checks)} passed")
    print(f"params: {total:,} total, {active:,} active/token "
          f"({100 * active / total:.1f}%)")
    print(f"dense active: {dense_active_params:,} params, test CE "
          f"{dense_test['ce']:.4f}")
    print(f"dense total: {dense_total_params:,} params, test CE "
          f"{dense_total_test['ce']:.4f}")
    print(f"train/val/test CE: {train_eval:.4f} / {val_eval:.4f} / {test_eval:.4f}")
    print(f"test perplexity {math.exp(test_eval):.2f}, "
          f"{test_eval / math.log(2):.3f} bits/byte, "
          f"top-1 {100 * moe_test['top1']:.2f}%, top-5 {100 * moe_test['top5']:.2f}%, "
          f"ECE {moe_test['ece']:.3f}")
    print(f"best val {best['eval_ce']:.4f} @ step {best['step']:,}")
    print(f"wrote {EVAL_DIR / 'metrics.json'}")
    print(f"total wall time {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()
