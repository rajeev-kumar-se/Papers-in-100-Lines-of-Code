#!/usr/bin/env python3
"""Train the toy OLMoE, evaluate routing, and write eval/metrics.json.

Run from anywhere:  python make_results.py
The default is one CPU thread, because CUDA/OpenBLAS are unreliable on some
machines.  Set OLMOE_DEVICE=cuda to opt in to a GPU.
"""
from __future__ import annotations

import base64
import json
import math
import os
import sys
import time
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

EVAL_DIR = BASE / "eval"
GRAPHS = EVAL_DIR / "graphs"
CKPT = BASE / "checkpoints"
for d in (EVAL_DIR, GRAPHS, CKPT):
    d.mkdir(parents=True, exist_ok=True)

CFG = dict(vocab=M.vocab, dim=64, L=2, nh=4, h=32, E=64, k=8)
SEQ_LEN, BATCH, N_STEPS, LR = 64, 16, 1500, 3e-3
LB_W, Z_W = 0.01, 0.001
ABLATION_STEPS = 750
EVAL_EVERY = 250
SAMPLE_STEPS = (250, 500, 1000, 1500)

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


def make_batch(gen, batch=BATCH, seq=SEQ_LEN):
    starts = torch.randint(0, len(M.data) - seq - 1, (batch,), generator=gen)
    # int() keeps this working when M.data lives on a CUDA device.
    x = torch.stack([M.data[int(s):int(s) + seq] for s in starts]).to(DEVICE)
    y = torch.stack([M.data[int(s) + 1:int(s) + seq + 1] for s in starts]).to(DEVICE)
    return x, y


EVAL_GEN = torch.Generator().manual_seed(999)
EVAL_BATCHES = [make_batch(EVAL_GEN) for _ in range(8)]


def eval_ce(model, batches=EVAL_BATCHES):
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
def generate(model, prompt="O", n=180, temperature=0.8, seed=1234):
    torch.manual_seed(seed)
    was = model.training
    model.eval()
    idx = torch.tensor([[M.stoi[c] for c in prompt]], device=DEVICE)
    out = prompt
    for _ in range(n):
        logits = model(idx[:, -SEQ_LEN:])[0][:, -1, :]
        if temperature <= 0:
            nxt = logits.argmax(-1, keepdim=True)
        else:
            probs = F.softmax(logits / temperature, -1)
            nxt = torch.multinomial(probs, 1)
        idx = torch.cat([idx, nxt], 1)
        out += M.itos[nxt.item()]
    if was:
        model.train()
    return out


def train_run(steps, lb_w, z_w, seed=0, data_seed=123, sample_steps=()):
    torch.manual_seed(seed)
    model = M.OLMoE(**CFG).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, eps=1e-8)
    gen = torch.Generator().manual_seed(data_seed)
    hist = {k: [] for k in ("step", "total", "ce", "lb", "z")}
    milestones, samples, step_times = [], [], []
    t0 = last_t = time.perf_counter()
    for step in range(steps):
        x, y = make_batch(gen)
        logits, lb, z = model(x)
        ce = F.cross_entropy(logits.reshape(-1, CFG["vocab"]), y.reshape(-1))
        loss = ce + lb_w * lb + z_w * z
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 5 == 0 or step == steps - 1:
            hist["step"].append(step + 1)
            hist["total"].append(loss.item())
            hist["ce"].append(ce.item())
            hist["lb"].append(lb.item())
            hist["z"].append(z.item())
        now = time.perf_counter()
        step_times.append(now - last_t)
        last_t = now
        if step == 0 or (step + 1) % EVAL_EVERY == 0:
            stats = routing_stats(collect_router_logits(model, EVAL_BATCHES))
            milestones.append({"step": step + 1,
                               "eval_ce": eval_ce(model),
                               "routing": stats})
            print(f"  step {step + 1:4d} | eval CE {milestones[-1]['eval_ce']:.4f} "
                  f"| LB {stats[0]['lb']:.3f} "
                  f"| max share {max(s['max_share'] for s in stats) * 100:.2f}%")
        if (step + 1) in sample_steps:
            txt = generate(model, "O", 180, 0.8, seed=1234)
            samples.append({"step": step + 1, "text": txt})
            print(f"  sample @ {step + 1}: {txt[:90]!r}")
    elapsed = time.perf_counter() - t0
    ms = 1000 * float(np.median(step_times[-100:]))
    return {"model": model, "history": hist, "milestones": milestones,
            "samples": samples, "seconds": elapsed, "ms_per_step": ms}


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

    x = EVAL_BATCHES[0][0][:1]
    x2 = x.clone()
    x2[0, -1] = (x2[0, -1] + 1) % CFG["vocab"]
    with torch.no_grad():
        l1, l2 = model(x)[0], model(x2)[0]
    err = (l1[:, :-1] - l2[:, :-1]).abs().max().item()
    add("causal attention", "future tokens cannot change past logits",
        f"max diff = {err:.2e}", err < 1e-5)

    batch = EVAL_BATCHES[0]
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


def plot_training(hist):
    s = np.array(hist["step"])
    panels = [
        (hist["ce"], "cross-entropy (next token)", C["blue"], True),
        (hist["total"], "total loss = CE + 0.01*LB + 0.001*z", C["ink"], True),
        (hist["lb"], "load-balancing loss (uniform = 1.0)", C["green"], False),
        (hist["z"], "router z-loss", C["purple"], False),
    ]
    fig, axs = plt.subplots(2, 2, figsize=(11, 6.6), constrained_layout=True)
    for ax, (y, title, color, logy) in zip(axs.ravel(), panels):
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
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.annotate(f"{ema(y)[-1]:.3g}", xy=(s[-1], ema(y)[-1]),
                    xytext=(-4, 8), textcoords="offset points",
                    ha="right", fontsize=9, color=color, fontweight="600")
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


def plot_heatmap(logits_list, seq_text):
    p_seq = [torch.softmax(lg.float(), -1).reshape(1, len(seq_text), CFG["E"])[0].numpy()
             for lg in logits_list]
    vmax = max(float(np.percentile(p, 99.5)) for p in p_seq)
    fig, axs = plt.subplots(1, 2, figsize=(12, 7.2), sharey=True,
                            constrained_layout=True)
    im = None
    for li, (ax, p) in enumerate(zip(axs, p_seq)):
        im = ax.imshow(p, aspect="auto", cmap="Blues", vmin=0, vmax=vmax,
                       interpolation="nearest")
        top = np.argsort(-p, axis=1)[:, :8]
        for t in range(len(seq_text)):
            ax.scatter(top[t], np.full(8, t), s=9, facecolors="none",
                       edgecolors=C["orange"], linewidths=0.7)
        ax.set_yticks(range(len(seq_text)))
        ax.set_yticklabels([c if c != " " else "\u2423" for c in seq_text],
                           fontsize=6.5, family="monospace")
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


def main():
    t_start = time.perf_counter()
    print("OLMoE toy run")
    print(f"  config: {CFG}")
    print(f"  corpus: {len(M.data):,} chars, vocab {M.vocab}, "
          f"{N_STEPS} steps x {BATCH} x {SEQ_LEN} tokens")

    print("\n[1/3] main run (LB 0.01 + z 0.001)")
    main_run = train_run(N_STEPS, LB_W, Z_W, seed=0, data_seed=123,
                         sample_steps=SAMPLE_STEPS)
    print(f"  done in {main_run['seconds']:.1f}s "
          f"({main_run['ms_per_step']:.0f} ms/step)")

    print("\n[2/3] ablation: no load-balancing loss")
    noaux_run = train_run(ABLATION_STEPS, 0.0, Z_W, seed=0, data_seed=123)
    print(f"  done in {noaux_run['seconds']:.1f}s")

    model = main_run["model"]
    final = main_run["milestones"][-1]
    main_750 = next(m for m in main_run["milestones"] if m["step"] == 750)
    noaux_stats = routing_stats(collect_router_logits(noaux_run["model"], EVAL_BATCHES))
    noaux_ce = eval_ce(noaux_run["model"])

    print("\n[3/3] checks, samples, figures")
    checks = run_checks(model)

    # routing heatmap on a fixed 32-character slice of the corpus
    seq_text = M.text[120:152]
    ids = torch.tensor([[M.stoi[c] for c in seq_text]], device=DEVICE)
    seq_logits = collect_router_logits(model, [(ids, ids)])
    pos = next(i for i, c in enumerate(seq_text) if i >= 8 and c != " ")
    grid_probs = [torch.softmax(lg.float(), -1)[pos].tolist() for lg in seq_logits]

    final_samples = [
        {"label": "greedy (T = 0)", "text": generate(model, "OLMoE", 220, 0.0, seed=7)},
        {"label": "T = 0.5", "text": generate(model, "OLMoE", 220, 0.5, seed=8)},
        {"label": "T = 0.8", "text": generate(model, "OLMoE", 220, 0.8, seed=9)},
        {"label": "T = 1.0", "text": generate(model, "OLMoE", 220, 1.0, seed=10)},
    ]

    pb, total, active = param_breakdown(model)
    device_name = (torch.cuda.get_device_name(0)
                   if DEVICE.type == "cuda" else "CPU")
    metrics = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "device": str(DEVICE),
        "device_name": device_name,
        "kaggle": bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE")),
        "config": CFG,
        "training": {
            "steps": N_STEPS, "batch": BATCH, "seq_len": SEQ_LEN,
            "lr": LR, "optimizer": "AdamW", "eps": 1e-8,
            "lb_weight": LB_W, "z_weight": Z_W,
            "tokens_seen": N_STEPS * BATCH * SEQ_LEN,
            "seconds": main_run["seconds"],
            "ms_per_step": main_run["ms_per_step"],
            "history": main_run["history"],
            "milestones": main_run["milestones"],
        },
        "params": {"total": total, "active": active,
                   "breakdown": pb,
                   "active_experts": int(round(pb["experts"] * CFG["k"] / CFG["E"]))},
        "routing_final": final["routing"],
        "ablation": {
            "steps": ABLATION_STEPS, "lb_weight": 0.0, "z_weight": Z_W,
            "seconds": noaux_run["seconds"],
            "eval_ce": noaux_ce,
            "routing": noaux_stats,
            "main_eval_ce_at_step": main_750["eval_ce"],
            "main_routing_at_step": main_750["routing"],
            "step": 750,
        },
        "samples": {"progression": main_run["samples"], "final": final_samples},
        "expert_grid": {"token": seq_text[pos], "position": pos,
                        "sequence": seq_text, "probs": grid_probs},
        "checks": checks,
        "corpus": {"chars": len(M.text), "unique": M.vocab,
                   "base_chars": len(M.text) // 4,
                   "length": len(M.data), "repeats": 4},
    }

    with open(EVAL_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()},
               CKPT / "olmoe_final.pt")
    torch.save({k: v.detach().cpu() for k, v in noaux_run["model"].state_dict().items()},
               CKPT / "olmoe_noaux.pt")
    manifest = {
        "olmoe_final.pt": {
            "config": CFG, "steps": N_STEPS, "seed": 0,
            "lb_weight": LB_W, "z_weight": Z_W,
            "note": "state_dict only; optimizer state was not saved, so this is not resumable",
        },
        "olmoe_noaux.pt": {
            "config": CFG, "steps": ABLATION_STEPS, "seed": 0,
            "lb_weight": 0.0, "z_weight": Z_W,
            "note": "no-load-balancing ablation; state_dict only",
        },
    }
    with open(CKPT / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    plot_training(main_run["history"])
    plot_utilization(final["routing"])
    plot_entropy(collect_router_logits(model, EVAL_BATCHES))
    plot_heatmap(seq_logits, seq_text)
    plot_ablation(main_750["routing"], noaux_stats)
    plot_params(pb, total, active)

    passed = sum(c["pass"] for c in checks)
    print(f"\nchecks: {passed}/{len(checks)} passed")
    print(f"params: {total:,} total, {active:,} active/token "
          f"({100 * active / total:.1f}%)")
    print(f"final eval CE {final['eval_ce']:.4f}; "
          f"max expert share {max(s['max_share'] for s in final['routing']) * 100:.2f}%")
    print(f"wrote {EVAL_DIR / 'metrics.json'}")
    print(f"total wall time {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()

