#!/usr/bin/env python3
"""Render RESULTS.html and RESULTS.md from eval/metrics.json + eval/graphs/*.png."""
from __future__ import annotations

import base64
import html
import json
import math
import re
from pathlib import Path

BASE = Path(__file__).resolve().parent
EVAL = BASE / "eval"
GRAPHS = EVAL / "graphs"
M = json.loads((EVAL / "metrics.json").read_text(encoding="utf-8"))

CFG = M["config"]
TR = M["training"]
PR = M["params"]
PB = PR["breakdown"]
RF = M["routing_final"]
AB = M["ablation"]
CORPUS = M["corpus"]
CHECKS = M["checks"]
GRID = M["expert_grid"]
SAMPLES = M["samples"]
BENCH = M["benchmarks"]
CLASSICAL = BENCH["classical"]
DENSE = BENCH["dense"]
DENSE_TEST = DENSE["test"]
DENSE_TOTAL = BENCH.get("dense_total")
DENSE_TOTAL_TEST = DENSE_TOTAL["test"] if DENSE_TOTAL else None
MOE_TEST = BENCH["moe_test"]
RA = M["routing_analysis"]
SPEC = RA["specialization"]
AGREE = RA["layer_agreement"]
K_SWEEP = RA.get("k_sweep", [])
RANDOM_CONTROL = RA.get("random_control", [])
TP = M["throughput"]
FAILURES = M["failure_modes"]
BEST_CLASSICAL = min(CLASSICAL, key=lambda r: r["ce"])
DENSE_DELTA = MOE_TEST["ce"] - DENSE_TEST["ce"]
DENSE_TOTAL_DELTA = (MOE_TEST["ce"] - DENSE_TOTAL_TEST["ce"]
                     if DENSE_TOTAL_TEST else None)

MS = TR["milestones"]
FIRST = MS[0]
LAST = MS[-1]
BEST_STEP = TR["best_step"]
BEST = next((m for m in MS if m["step"] == BEST_STEP),
            min(MS, key=lambda m: m["eval_ce"]))

TOTAL = PR["total"]
ACTIVE = PR["active"]
ACTIVE_PCT = 100.0 * ACTIVE / TOTAL
DENSE_ACTIVE_GAP = 100.0 * (1.0 - DENSE["params"]["active"] / ACTIVE)
EXPERT_PARAMS = PB["experts"]
EXPERT_SHARE = 100.0 * EXPERT_PARAMS / TOTAL
ACTIVE_EXPERTS = PR["active_experts"]

MAX_SHARE = max(s["max_share"] for s in RF)
MAX_RATIO = MAX_SHARE * CFG["E"]
DEAD = sum(s["dead"] for s in RF)
ENTROPY = sum(s["entropy"] for s in RF) / len(RF)
TOP8 = sum(s["top8_mass"] for s in RF) / len(RF)
LB = sum(s["lb"] for s in RF) / len(RF)
LB_LAST = TR["history"]["lb"][-1] if TR["history"]["lb"] else float("nan")
Z = TR["history"]["z"][-1] if TR["history"]["z"] else float("nan")

CE_START = FIRST["eval_ce"]
TRAIN_CE = TR["train_eval_ce"]
VAL_CE = TR["val_eval_ce"]
TEST_CE = TR["test_ce"]
TEST_PPL = TR["test_ppl"]
TEST_BPB = TR["test_bpb"]
BEST_VAL = TR["best_val_ce"]
CE_RATIO = CE_START / TEST_CE
UNIFORM_CE = math.log(CORPUS["vocab"])
UNIFORM_PPL = CORPUS["vocab"]
PPL_GAIN = UNIFORM_PPL / TEST_PPL
CE_GAIN = UNIFORM_CE / TEST_CE

AB_STEP = AB["step"]
AB_ACTUAL = AB["actual_steps"]
AB_MAIN_CE = AB["main_eval_ce_at_step"]
AB_NOAUX_CE = AB["eval_ce"]
AB_MAIN_ROUTING = AB["main_routing_at_step"]
AB_NOAUX_ROUTING = AB["routing"]
AB_MAIN_MAX = max(s["max_share"] for s in AB_MAIN_ROUTING)
AB_NOAUX_MAX = max(s["max_share"] for s in AB_NOAUX_ROUTING)
AB_MAIN_RATIO = AB_MAIN_MAX * CFG["E"]
AB_NOAUX_RATIO = AB_NOAUX_MAX * CFG["E"]
AB_MAIN_DEAD = sum(s["dead"] for s in AB_MAIN_ROUTING)
AB_NOAUX_DEAD = sum(s["dead"] for s in AB_NOAUX_ROUTING)
AB_NOAUX_ENT = sum(s["entropy"] for s in AB_NOAUX_ROUTING) / len(AB_NOAUX_ROUTING)
AB_DELTA_CE = AB_NOAUX_CE - AB_MAIN_CE
AB_DELTA_RATIO = AB_NOAUX_RATIO - AB_MAIN_RATIO

TOKENS = TR["tokens_seen"]
EPOCHS = TR["epochs"]
MAIN_SECONDS = TR["seconds"]
AB_SECONDS = AB["seconds"]
TOTAL_SECONDS = MAIN_SECONDS + AB_SECONDS
STOPPED = TR["stopped_early"]

DEVICE_LABEL = M.get("device_name", "CPU")
if M.get("kaggle"):
    DEVICE_LABEL += " (Kaggle)"
GENERATED = M.get("generated_at", "")


def fmt_int(n):
    return f"{int(n):,}"


def fmt_k(n):
    return f"{n / 1000:.0f}k"


def fmt_duration(seconds):
    if seconds >= 3600:
        h = int(seconds // 3600)
        m = int(round((seconds % 3600) / 60))
        return f"{h}h {m}m"
    if seconds >= 120:
        return f"{seconds / 60:.1f} min"
    return f"{seconds:.1f} s"


def fmt_pct(x, digits=2):
    return f"{100 * x:.{digits}f}%"


def esc(s):
    return html.escape(str(s))


def table(headers, rows, cls=""):
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>"
                   for row in rows)
    return f'<table class="{cls}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def kv_table(rows):
    body = "".join(f"<tr><th>{k}</th><td>{v}</td></tr>" for k, v in rows)
    return f"<table><tbody>{body}</tbody></table>"


def quality_phrase():
    if TEST_CE <= 2.2:
        return "well below"
    if TEST_CE <= 3.0:
        return "clearly below"
    if TEST_CE <= 4.0:
        return "below"
    return "only slightly below"


def cards_html():
    items = [
        ("total parameters", fmt_k(TOTAL), f"{CFG['E']} experts x {CFG['L']} layers"),
        ("active per token", fmt_k(ACTIVE), f"{ACTIVE_PCT:.1f}% of total"),
        ("test perplexity", f"{TEST_PPL:.2f}", "byte-level; uniform = 256"),
        ("test top-1", fmt_pct(MOE_TEST["top1"], 1),
         f"top-5 {fmt_pct(MOE_TEST['top5'], 1)}"),
        ("best val CE", f"{BEST_VAL:.4f}", f"step {BEST_STEP:,} of {TR['steps']:,}"),
        ("training", fmt_duration(MAIN_SECONDS),
         f"{DEVICE_LABEL} - {TOKENS / 1e6:.1f}M tokens"),
    ]
    return "".join(
        f'<div class="card"><div class="k">{k}</div><div class="v">{v}</div>'
        f'<div class="s">{s}</div></div>' for k, v, s in items)


def sec1_table():
    return kv_table([
        ("Model", f"<code>OLMoE</code> (<code>olmoe.py</code>) - decoder-only transformer, "
                  f"{CFG['L']} blocks, {CFG['dim']}-dimensional"),
        ("Parameters", f"{fmt_int(TOTAL)} total; {fmt_int(ACTIVE)} active per token "
                       f"({ACTIVE_PCT:.1f}%)"),
        ("Routing", f"{CFG['E']} experts, top-{CFG['k']}, dropless token-choice, "
                    "no shared experts, no capacity factor, "
                    "<code>norm_topk_prob=false</code>"),
        ("Attention", f"{CFG['nh']} heads, RoPE theta 10000, QK-Norm, causal mask"),
        ("Expert", f"SwiGLU, {CFG['dim']} -> {CFG['h']} -> {CFG['dim']}, "
                   f"{fmt_int(3 * CFG['dim'] * CFG['h'])} parameters each"),
        ("Auxiliary losses", "0.01 x load balancing + 0.001 x router z-loss"),
        ("Initialization", "truncated normal, std 0.02, cut at +/-0.06"),
        ("Optimizer", f"AdamW, lr {TR['lr']:g}, eps 1e-8, constant schedule, batch "
                      f"{TR['batch']} x {TR['seq_len']} bytes, {TR['steps']:,} steps"),
        ("Data", f"WikiText-2, {CORPUS['tokenizer']}, vocab {CORPUS['vocab']}; "
                 f"{fmt_int(CORPUS['train_bytes'])} train / "
                 f"{fmt_int(CORPUS['val_bytes'])} validation / "
                 f"{fmt_int(CORPUS['test_bytes'])} test bytes"),
        ("Checkpoint", f"best validation CE {BEST_VAL:.4f} at step {BEST_STEP:,}; "
                       "the official test split is evaluated once"),
        ("Time", f"{fmt_duration(MAIN_SECONDS)} main run + "
                 f"{fmt_duration(AB_SECONDS)} ablation ({DEVICE_LABEL})"),
    ])


def data_table():
    return kv_table([
        ("corpus", f"{CORPUS['name']} (official train/test split)"),
        ("tokenizer", f"{CORPUS['tokenizer']}; vocabulary {CORPUS['vocab']} "
                      "(every byte is a token, no learned merges)"),
        ("official train.txt", f"{fmt_int(CORPUS['raw_train_bytes'])} bytes"),
        ("train (95%)", f"{fmt_int(CORPUS['train_bytes'])} bytes - next-byte training"),
        ("validation (5%)", f"{fmt_int(CORPUS['val_bytes'])} bytes - checkpoint selection"),
        ("official test.txt", f"{fmt_int(CORPUS['test_bytes'])} bytes - held-out final test"),
        ("context / batch", f"{TR['seq_len']} bytes x {TR['batch']} = "
                            f"{TR['seq_len'] * TR['batch']:,} bytes per step"),
        ("tokens seen", f"{TOKENS / 1e6:.2f}M bytes, about {EPOCHS:.1f} passes "
                        f"over the training split"),
    ])


def milestone_table():
    keep = {MS[0]["step"], MS[-1]["step"], BEST_STEP, AB_STEP}
    period = 1000 if LAST["step"] >= 5000 else 500
    for m in MS:
        if m["step"] % period == 0:
            keep.add(m["step"])
    rows = []
    for m in MS:
        if m["step"] not in keep:
            continue
        r = m["routing"]
        step = f"{m['step']:,}"
        if m["step"] == BEST_STEP:
            step = f"<b>{step}</b>"
        rows.append([
            step,
            f"{m['train_ce']:.4f}",
            f"{m['eval_ce']:.4f}",
            f"{sum(x['lb'] for x in r) / len(r):.3f}",
            fmt_pct(max(x["max_share"] for x in r)),
            f"{sum(x['entropy'] for x in r) / len(r):.3f}",
            f"{sum(x['top8_mass'] for x in r) / len(r):.3f}",
        ])
    return table(["step", "train CE", "validation CE", "LB loss", "max share",
                  "norm. entropy", "top-8 mass"], rows)


def routing_table():
    rows = []
    for li, s in enumerate(RF):
        rows.append([
            f"layer {li + 1}",
            fmt_pct(s["max_share"]),
            fmt_pct(s["min_share"]),
            str(s["dead"]),
            f"{s['cv']:.3f}",
            f"{s['entropy']:.3f}",
            f"{s['top8_mass']:.3f}",
            f"{s['lb']:.3f}",
        ])
    return table(["layer", "max share", "min share", "dead experts", "CV",
                  "norm. entropy", "top-8 mass", "LB loss"], rows)


def ablation_table():
    def row(label, ce, routing, bold=False):
        label = f"<b>{label}</b>" if bold else label
        return [
            label, f"{ce:.4f}",
            fmt_pct(max(x["max_share"] for x in routing)),
            f"{max(x['max_share'] for x in routing) * CFG['E']:.2f}x",
            f"{sum(x['cv'] for x in routing) / len(routing):.3f}",
            str(sum(x["dead"] for x in routing)),
            f"{sum(x['entropy'] for x in routing) / len(routing):.3f}",
        ]
    return table([f"run at step {AB_STEP:,}", "validation CE", "max share",
                  "vs uniform", "CV", "dead", "norm. entropy"], [
        row("with LB loss (0.01)", AB_MAIN_CE, AB_MAIN_ROUTING, bold=True),
        row("without LB loss", AB_NOAUX_CE, AB_NOAUX_ROUTING),
    ])


def param_table():
    rows = []
    for label, n, active in [
        ("expert bank (64 x 2 layers)", PB["experts"], ACTIVE_EXPERTS),
        ("attention (2 blocks)", PB["attention"], PB["attention"]),
        ("router (2 layers)", PB["router"], PB["router"]),
        ("embedding + LM head", PB["embedding"] + PB["head"],
         PB["embedding"] + PB["head"]),
        ("RMSNorm weights", PB["norms"], PB["norms"]),
    ]:
        rows.append([label, fmt_int(n), f"{100 * n / TOTAL:.2f}%", fmt_int(active)])
    rows.append(["<b>total</b>", f"<b>{fmt_int(TOTAL)}</b>", "<b>100.00%</b>",
                 f"<b>{fmt_int(ACTIVE)}</b>"])
    return table(["component", "parameters", "share of total", "active per token"], rows)


def compare_table():
    rows = [
        ("total parameters", f"<b>{fmt_int(TOTAL)}</b>", "6.9B"),
        ("active per token", f"<b>{fmt_int(ACTIVE)} ({ACTIVE_PCT:.1f}%)</b>",
         "1.3B (~19%)"),
        ("layers", str(CFG["L"]), "16"),
        ("d_model", str(CFG["dim"]), "2,048"),
        ("attention heads", str(CFG["nh"]), "16"),
        ("experts per layer", str(CFG["E"]), "64"),
        ("top-k", str(CFG["k"]), "8"),
        ("expert hidden size", str(CFG["h"]), "1,024"),
        ("context length", f"{TR['seq_len']} bytes", "4,096 tokens"),
        ("training tokens", f"{TOKENS / 1e6:.2f}M", "5T"),
        ("training data", "WikiText-2 (10.8 MB)", "5T-token corpus"),
        ("auxiliary weights", "0.01 LB + 0.001 z", "same"),
        ("hardware", DEVICE_LABEL, "GPU cluster"),
    ]
    return table(["property", "this run", "OLMoE-1B-7B"], rows)


def dense_steps_sentence():
    d = DENSE["training"]["steps"]
    t = DENSE_TOTAL["training"]["steps"] if DENSE_TOTAL else None
    if d == TR["steps"] and (t is None or t == TR["steps"]):
        return (f"Both were trained for the same {TR['steps']:,} steps as the MoE.")
    parts = [f"the active-matched baseline ran {d:,} steps"]
    if t is not None:
        parts.append(f"the total-matched baseline ran {t:,} steps")
    return (f"The MoE ran {TR['steps']:,} steps; " + " and ".join(parts) +
            " because a baseline hit the wall-clock cap.")


def benchmark_table():
    rows = []
    dense_steps = ("same steps" if DENSE["training"]["steps"] == TR["steps"]
                   else f"{DENSE['training']['steps']:,} steps (capped)")
    for r in CLASSICAL:
        count = "0" if r["cells"] == 0 else f"{fmt_int(r['cells'])} cells"
        rows.append([r["name"], count, f"{r['ce']:.4f}", f"{r['ppl']:.2f}",
                     f"{r['bpb']:.3f}", fmt_pct(r["top1"]),
                     fmt_pct(r["top5"]), r["note"]])
    rows.append(["dense SwiGLU (active-matched)",
                 f"{fmt_int(DENSE['params']['total'])} total",
                 f"{DENSE_TEST['ce']:.4f}", f"{DENSE_TEST['ppl']:.2f}",
                 f"{DENSE_TEST['bpb']:.3f}", fmt_pct(DENSE_TEST["top1"]),
                 fmt_pct(DENSE_TEST["top5"]),
                 f"h={DENSE['config']['h']}, {dense_steps}"])
    if DENSE_TOTAL_TEST:
        total_steps = ("same steps" if DENSE_TOTAL["training"]["steps"] == TR["steps"]
                       else f"{DENSE_TOTAL['training']['steps']:,} steps (capped)")
        rows.append(["dense SwiGLU (total-matched)",
                     f"{fmt_int(DENSE_TOTAL['params']['total'])} total",
                     f"{DENSE_TOTAL_TEST['ce']:.4f}",
                     f"{DENSE_TOTAL_TEST['ppl']:.2f}",
                     f"{DENSE_TOTAL_TEST['bpb']:.3f}",
                     fmt_pct(DENSE_TOTAL_TEST["top1"]),
                     fmt_pct(DENSE_TOTAL_TEST["top5"]),
                     f"h={DENSE_TOTAL['config']['h']}, {total_steps}"])
    rows.append(["<b>OLMoE top-8</b>",
                 f"<b>{fmt_int(TOTAL)} total / {fmt_int(ACTIVE)} active</b>",
                 f"<b>{MOE_TEST['ce']:.4f}</b>", f"<b>{MOE_TEST['ppl']:.2f}</b>",
                 f"<b>{MOE_TEST['bpb']:.3f}</b>", f"<b>{fmt_pct(MOE_TEST['top1'])}</b>",
                 f"<b>{fmt_pct(MOE_TEST['top5'])}</b>", "this run"])
    return table(["model", "counts / parameters", "test CE", "test PPL",
                  "bits/byte", "top-1", "top-5", "notes"], rows)


def dense_cap_suffix(d):
    if d and d["training"].get("stopped_early"):
        return f" (capped at {d['training']['steps']:,} steps)"
    return ""


def dense_cap_note():
    notes = []
    for label, d in (("active-matched", DENSE), ("total-matched", DENSE_TOTAL)):
        if d and d["training"].get("stopped_early"):
            notes.append(f"The {label} dense baseline hit the wall-clock cap after "
                         f"{d['training']['steps']:,} steps, so its test CE is an "
                         f"undertrained comparison.")
    return " ".join(notes)


def benchmark_verdict():
    if MOE_TEST["ce"] < BEST_CLASSICAL["ce"]:
        count_txt = (f"The MoE beats the best count baseline "
                     f"({BEST_CLASSICAL['name']}, CE {BEST_CLASSICAL['ce']:.4f}) "
                     f"by {BEST_CLASSICAL['ce'] - MOE_TEST['ce']:.4f} nats.")
    else:
        count_txt = (f"The best count baseline is {BEST_CLASSICAL['name']} at CE "
                     f"{BEST_CLASSICAL['ce']:.4f}, which is "
                     f"{MOE_TEST['ce'] - BEST_CLASSICAL['ce']:.4f} nats better "
                     f"than the MoE. A 64-byte-context neural model does not "
                     f"automatically beat a strong byte trigram at this scale.")
    if DENSE_DELTA < -0.01:
        dense_txt = (f"The matched-active dense baseline reaches "
                     f"{DENSE_TEST['ce']:.4f}{dense_cap_suffix(DENSE)}, so the MoE is "
                     f"{-DENSE_DELTA:.4f} nats better at equal active FFN width.")
    elif DENSE_DELTA > 0.01:
        dense_txt = (f"The matched-active dense baseline reaches "
                     f"{DENSE_TEST['ce']:.4f}{dense_cap_suffix(DENSE)}, i.e. "
                     f"{DENSE_DELTA:.4f} nats better than the MoE, so the sparse bank "
                     f"does not pay for its extra total parameters at this budget.")
    else:
        dense_txt = (f"The matched-active dense baseline reaches "
                     f"{DENSE_TEST['ce']:.4f}{dense_cap_suffix(DENSE)}, essentially "
                     f"tied with the MoE.")
    if DENSE_TOTAL_TEST:
        if DENSE_TOTAL_DELTA > 0.01:
            total_txt = (f"The total-parameter-matched dense baseline "
                         f"(h={DENSE_TOTAL['config']['h']}) reaches "
                         f"{DENSE_TOTAL_TEST['ce']:.4f}"
                         f"{dense_cap_suffix(DENSE_TOTAL)}, i.e. "
                         f"{DENSE_TOTAL_DELTA:.4f} nats better than the MoE at "
                         f"essentially the same total parameter count. That dense model "
                         f"also runs about "
                         f"{DENSE_TOTAL['params']['active'] / ACTIVE:.1f}x the "
                         f"active parameters per token, so this is a "
                         f"quality-per-stored-parameter comparison, not a "
                         f"compute-matched one.")
        elif DENSE_TOTAL_DELTA < -0.01:
            total_txt = (f"The total-parameter-matched dense baseline reaches "
                         f"{DENSE_TOTAL_TEST['ce']:.4f}{dense_cap_suffix(DENSE_TOTAL)}, "
                         f"so the MoE is {-DENSE_TOTAL_DELTA:.4f} nats better at the "
                         f"same total parameter count.")
        else:
            total_delta = DENSE_TOTAL_TEST['ce'] - MOE_TEST['ce']
            total_txt = (f"The total-parameter-matched dense baseline reaches "
                         f"{DENSE_TOTAL_TEST['ce']:.4f}{dense_cap_suffix(DENSE_TOTAL)}, "
                         f"{abs(total_delta):.4f} nats "
                         f"{'lower' if total_delta < 0 else 'higher'} than the MoE; at "
                         f"this sample size the two are essentially tied.")
        dense_txt += " " + total_txt
    cap_note = dense_cap_note()
    return count_txt + " " + dense_txt + ((" " + cap_note) if cap_note else "")


def dense_total_delta_phrase():
    if not DENSE_TOTAL_TEST:
        return ""
    delta = DENSE_TOTAL_TEST["ce"] - TEST_CE
    direction = "lower" if delta < 0 else "higher"
    if abs(delta) <= 0.01:
        return f"{abs(delta):.4f} nats {direction}, essentially tied"
    return f"{abs(delta):.4f} nats {direction}"


def category_table():
    dmap = {c["name"]: c for c in DENSE_TEST["categories"]}
    tmap = ({c["name"]: c for c in DENSE_TOTAL_TEST["categories"]}
            if DENSE_TOTAL_TEST else {})
    rows = []
    for c in MOE_TEST["categories"]:
        if c["tokens"] == 0:
            continue
        d = dmap[c["name"]]
        t = tmap.get(c["name"])
        rows.append([
            c["name"], fmt_int(c["tokens"]), fmt_pct(c["share"], 1),
            f"{c['ce']:.3f}", f"{c['ppl']:.2f}", f"{c['bpb']:.3f}",
            fmt_pct(c["top1"]),
            f"{d['ce']:.3f}" if d["ce"] is not None else "-",
            f"{c['ce'] - d['ce']:+.3f}" if d["ce"] is not None else "-",
            f"{t['ce']:.3f}" if t and t["ce"] is not None else "-",
            f"{c['ce'] - t['ce']:+.3f}" if t and t["ce"] is not None else "-",
        ])
    return table(["target category", "test bytes", "share", "MoE CE",
                  "MoE PPL", "MoE bits/byte", "MoE top-1",
                  "dense active CE", "MoE - active",
                  "dense total CE", "MoE - total"], rows)


def calibration_table():
    rows = []
    models = [("OLMoE top-8", MOE_TEST), ("dense active-matched", DENSE_TEST)]
    if DENSE_TOTAL_TEST:
        models.append(("dense total-matched", DENSE_TOTAL_TEST))
    for name, t in models:
        rows.append([name, f"{t['ce']:.4f}", fmt_pct(t["top1"]),
                     fmt_pct(t["top5"]), f"{t['ece']:.4f}",
                     f"{t['mce']:.4f}", f"{t['brier']:.4f}"])
    return table(["model", "test CE", "top-1", "top-5", "ECE", "MCE",
                  "Brier (top-1)"], rows)


def calibration_note():
    n = MOE_TEST.get("n_populated_bins")
    if n is None:
        return ""
    if n <= 2:
        return (f"At this checkpoint every top-1 confidence falls into "
                f"{n} of the 15 equal-width bins, so ECE and MCE nearly "
                f"coincide and the reliability curve has only {n} populated "
                f"point{'s' if n != 1 else ''}. Read the number as the average "
                f"gap in the observed confidence range, not as a full "
                f"calibration curve. A larger model or a temperature sweep "
                f"would populate more bins.")
    if n == 15:
        return ("All 15 equal-width confidence bins are populated, so the "
                "reliability curve has 15 points.")
    return (f"{n} of the 15 equal-width confidence bins are populated, so the "
            f"reliability curve has {n} points.")


def k_sweep_table():
    if not K_SWEEP:
        return '<p class="meta">No k sweep was recorded for this run.</p>'
    rows = []
    for r in K_SWEEP:
        rows.append([str(r["k"]), fmt_int(r["active"]),
                     fmt_pct(r["active"] / TOTAL, 1), f"{r['ce']:.4f}",
                     f"{r['ppl']:.2f}", f"{r['bpb']:.3f}",
                     fmt_pct(r["top1"]), fmt_pct(r["top5"])])
    return table(["k", "active params", "share of total", "test CE", "PPL",
                  "bits/byte", "top-1", "top-5"], rows)


def k_sweep_verdict():
    if not K_SWEEP:
        return "No inference-time routing-width sweep was recorded."
    best = min(K_SWEEP, key=lambda r: r["ce"])
    at8 = next((r for r in K_SWEEP if r["k"] == CFG["k"]), None)
    txt = (f"On the trained checkpoint, the best inference width is k={best['k']} "
           f"at test CE {best['ce']:.4f} ({fmt_int(best['active'])} active "
           f"parameters); k={K_SWEEP[0]['k']} reaches {K_SWEEP[0]['ce']:.4f}.")
    if at8 and best["k"] == at8["k"]:
        txt += (f" The trained operating point k={CFG['k']} is also the best "
                f"point in this sweep.")
    elif at8:
        delta = at8["ce"] - best["ce"]
        txt += (f" k={CFG['k']}, the value used in training, is "
                f"{delta:.4f} nats worse than k={best['k']}.")
    span = max(r["ce"] for r in K_SWEEP) - min(r["ce"] for r in K_SWEEP)
    factor = K_SWEEP[-1]["active"] / max(K_SWEEP[0]["active"], 1)
    if span < 0.1:
        txt += (f" The whole sweep spans only {span:.4f} nats while active "
                f"parameters grow {factor:.1f}x, so routing width barely changes "
                f"quality at this checkpoint.")
    else:
        txt += (f" The sweep spans {span:.4f} nats while active parameters grow "
                f"{factor:.1f}x, so routing width does matter at this checkpoint.")
    txt += (" These points are a diagnostic, not a trained-k ablation: the "
            "router and experts were optimized for top-8, so only the k=8 "
            "point is in-distribution.")
    return txt


def random_control_table():
    if not RANDOM_CONTROL:
        return '<p class="meta">No random-routing control was recorded for this run.</p>'
    rows = [[r["mode"], f"{r['ce']:.4f}", f"{r['ppl']:.2f}",
             fmt_pct(r["top1"]), fmt_pct(r["top5"])] for r in RANDOM_CONTROL]
    return table(["routing at inference", "test CE", "PPL", "top-1", "top-5"],
                 rows)


def random_control_verdict():
    if len(RANDOM_CONTROL) < 4:
        return "No random-routing control was recorded for this run."
    learned, shuffled, router_rand, uniform_rand = RANDOM_CONTROL[:4]
    d_shuffle = shuffled["ce"] - learned["ce"]
    if d_shuffle > 0.02:
        shuffle_txt = (f"Shuffling the learned routing decisions across tokens raises "
                       f"test CE by {d_shuffle:.4f} nats, so the assignment is "
                       f"token-specific.")
    else:
        shuffle_txt = (f"Shuffling the learned routing decisions across tokens changes "
                       f"test CE by only {d_shuffle:+.4f} nats, so at this scale the "
                       f"token-specific choice matters less than the capacity itself.")
    d_router = router_rand["ce"] - learned["ce"]
    d_uniform = uniform_rand["ce"] - learned["ce"]
    return (f"{shuffle_txt} Replacing the learned top-8 with a random top-8 raises test "
            f"CE from {learned['ce']:.4f} to {router_rand['ce']:.4f} with router weights "
            f"({d_router:+.4f} nats) and to {uniform_rand['ce']:.4f} with uniform weights "
            f"({d_uniform:+.4f} nats). The router-weight variant also changes the total "
            f"gate mass, so the uniform-weight variant is the cleaner test of expert "
            f"choice. This is an inference-time control, not a model trained with random "
            f"routing.")


def specialization_table():
    l1 = {c["name"]: c for c in SPEC[0]["categories"]}
    l2 = ({c["name"]: c for c in SPEC[1]["categories"]}
          if len(SPEC) > 1 else {})

    def cells(x):
        if not x or x["top_expert"] is None:
            return ["-", "-", "-"]
        return [str(x["top_expert"]), fmt_pct(x["top_share"]),
                f"{x['lift']:.2f}x"]

    rows = []
    for c in SPEC[0]["categories"]:
        if c["tokens"] == 0:
            continue
        rows.append([c["name"], fmt_int(c["tokens"]),
                     fmt_pct(c["share"], 1), *cells(l1[c["name"]]),
                     *cells(l2.get(c["name"]))])
    return table(["category", "tokens", "share", "L1 top expert", "L1 share",
                  "L1 lift", "L2 top expert", "L2 share", "L2 lift"], rows)


def layer_agreement_table():
    if not AGREE:
        return '<p class="meta">Not enough layers for this comparison.</p>'
    return kv_table([
        ("tokens compared", fmt_int(AGREE["tokens"])),
        ("mean Jaccard", f"{AGREE['jaccard_mean']:.4f}"),
        ("median Jaccard", f"{AGREE['jaccard_median']:.4f}"),
        ("mean overlap", f"{AGREE['overlap_mean']:.3f} of {CFG['k']} experts"),
        ("random 8-of-64 expectation",
         f"{AGREE['expected_overlap']:.3f} overlap, "
         f"{AGREE['expected_jaccard']:.4f} Jaccard"),
    ])


def throughput_table():
    m, d = TP["moe"], TP["dense"]
    dt = TP.get("dense_total")
    tok_step = TR["batch"] * TR["seq_len"]
    rows = [
        ["forward median", f"{m['median_ms']:.2f} ms",
         f"{d['median_ms']:.2f} ms",
         f"{dt['median_ms']:.2f} ms" if dt else "-",
         f"{m['median_ms'] / d['median_ms']:.2f}x"],
        ["forward p90", f"{m['p90_ms']:.2f} ms",
         f"{d['p90_ms']:.2f} ms",
         f"{dt['p90_ms']:.2f} ms" if dt else "-",
         f"{m['p90_ms'] / d['p90_ms']:.2f}x"],
        ["forward tokens/s", f"{m['tokens_per_s']:.0f}",
         f"{d['tokens_per_s']:.0f}",
         f"{dt['tokens_per_s']:.0f}" if dt else "-",
         f"{m['tokens_per_s'] / d['tokens_per_s']:.2f}x"],
        ["training ms/step", f"{TR['ms_per_step']:.1f}",
         f"{DENSE['training']['ms_per_step']:.1f}",
         f"{DENSE_TOTAL['training']['ms_per_step']:.1f}"
         if DENSE_TOTAL else "-",
         f"{TR['ms_per_step'] / DENSE['training']['ms_per_step']:.2f}x"],
        ["training tokens/s",
         f"{tok_step / (TR['ms_per_step'] / 1000):.0f}",
         f"{tok_step / (DENSE['training']['ms_per_step'] / 1000):.0f}",
         f"{tok_step / (DENSE_TOTAL['training']['ms_per_step'] / 1000):.0f}"
         if DENSE_TOTAL else "-",
         f"{(tok_step / (TR['ms_per_step'] / 1000)) / (tok_step / (DENSE['training']['ms_per_step'] / 1000)):.2f}x"],
        ["total params", fmt_int(TOTAL), fmt_int(DENSE["params"]["total"]),
         fmt_int(DENSE_TOTAL["params"]["total"]) if DENSE_TOTAL else "-",
         f"{TOTAL / DENSE['params']['total']:.2f}x"],
        ["active params", fmt_int(ACTIVE), fmt_int(DENSE["params"]["active"]),
         fmt_int(DENSE_TOTAL["params"]["active"]) if DENSE_TOTAL else "-",
         f"{ACTIVE / DENSE['params']['active']:.2f}x"],
    ]
    return table(["metric", "OLMoE top-8", "dense active-matched",
                  "dense total-matched", "MoE / dense-active"], rows)


def failure_table():
    rows = [[esc(mode), esc(evidence), esc(meaning)]
            for mode, evidence, meaning in FAILURES]
    return table(["failure mode", "evidence from this run", "what it means"],
                 rows)


GAPS = [
    ("Downstream tasks",
     "Next-byte cross-entropy says nothing about instruction following, reasoning, "
     "or generation quality.",
     "Fine-tune and evaluate on GLUE/SQuAD or a small generation benchmark; report "
     "task metrics with confidence intervals."),
    ("Seeds and error bars",
     "One seed per model; a small CE difference could be run-to-run noise.",
     "Train 3-5 seeds, report mean +/- std, and run a paired bootstrap over test "
     "batches."),
    ("Test-set coverage",
     f"Metrics use a {BENCH['n_test_tokens']:,}-byte sample of the "
     f"{CORPUS['test_bytes'] / 1e6:.2f} MB official test split, not the full split, "
     f"and there is no confidence interval.",
     "Evaluate the full test split and report bootstrap confidence intervals for CE, "
     "top-1, and top-5."),
    ("Hyperparameters",
     "One constant learning rate, batch size, and schedule; no LR or batch-size sweep.",
     "Sweep learning rate and batch size at a fixed token budget, add warmup/decay, "
     "and report the best and median runs."),
    ("Architecture ablations",
     "One E=64, k=8, no-shared-expert configuration; QK-Norm is applied to the "
     "full projection. The inference k-sweep is off-distribution, not a trained-k "
     "ablation.",
     "Train k in {2,4,8,16}, E in {8,32,64}, shared vs. non-shared experts, and "
     "per-head vs. whole-projection QK-Norm at a fixed token budget."),
    ("Count-model depth",
     "Only 0-3 gram baselines. A 4/5-gram or Kneser-Ney model can be stronger and is "
     "cheap on a 10 MB corpus.",
     "Add 4/5-gram and Kneser-Ney baselines scored on the same test bytes."),
    ("Router z-loss",
     "The 0.001 weight is inherited from the paper, not tested here.",
     "Sweep the z-loss weight and measure router logit scale, stability, and CE."),
    ("Compute accounting",
     "No FLOP count. Throughput is a naive Python expert loop, not an optimized "
     "kernel.",
     "Add a FLOP counter or profiler and compare with grouped-GEMM / optimized MoE "
     "kernels."),
    ("Tokenizer and corpus",
     "Byte-level, 10.8 MB WikiText-2. These perplexities are not comparable to "
     "word-level or BPE numbers.",
     "Repeat with BPE on WikiText-103 or C4; report bits/byte and word-level PPL."),
    ("Context and scale",
     "64-byte context and 0.86M total parameters; there is no scaling curve.",
     "Train at longer context and 2-3 model sizes; fit and report a scaling trend."),
    ("Routing causality",
     "Specialization is descriptive. The random-routing control is a sanity check, "
     "not a causal intervention.",
     "Ablate individual experts and intervene on routes, then measure the CE delta."),
    ("Calibration",
     "ECE/MCE/Brier only; no temperature scaling and no per-category reliability "
     "diagram.",
     "Fit temperature on validation and report post-hoc ECE plus per-category "
     "reliability."),
    ("Data quality",
     "No deduplication or benchmark-contamination check.",
     "Run near-duplicate detection and overlap analysis against the evaluation sets."),
]


def gap_table():
    rows = [[f"<b>{gap}</b>", why, what]
            for gap, why, what in GAPS]
    return table(["gap", "why it matters", "what a full study would add"], rows)


def sample_cards(items):
    if not items:
        return '<p class="meta">No samples were recorded for this run.</p>'
    out = ['<div class="samples">']
    for it in items:
        label = it.get("label") or f"step {it['step']:,}"
        out.append(
            f'<div class="sample-card"><div class="sample-head">{esc(label)}</div>'
            f'<pre>{esc(it["text"])}</pre></div>')
    out.append("</div>")
    return "".join(out)


def checks_table():
    rows = []
    for c in CHECKS:
        mark = "&#10003;" if c["pass"] else "&#10007;"
        cls = "ok" if c["pass"] else "bad"
        rows.append([esc(c["name"]), esc(c["expected"]), esc(c["observed"]),
                     f'<span class="{cls}">{mark}</span>'])
    return table(["check", "expected", "observed", "result"], rows)


def data_uri(name):
    p = GRAPHS / name
    return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode("ascii")


# === SVG BUILDERS ===

def svg_text(x, y, s, size=12, anchor="middle", fill="var(--ink)",
             weight="400", family=None, opacity=None):
    fam = f"font-family:{family};" if family else ""
    op = f"opacity:{opacity};" if opacity is not None else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" '
            f'text-anchor="{anchor}" style="fill:{fill};font-weight:{weight};'
            f'{fam}{op}">{esc(s)}</text>')


def svg_box(x, y, w, h, title, sub="", fill="var(--card)",
            stroke="var(--line)", rx=10, title_size=13, sub_size=10, dash=None):
    dash_style = f"stroke-dasharray:{dash};" if dash else ""
    out = (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" '
           f'style="fill:{fill};stroke:{stroke};stroke-width:1.3;{dash_style}"/>')
    lines = sub.split("\n") if sub else []
    line_h = sub_size * 1.3
    total_h = title_size + (len(lines) * line_h if lines else 0)
    ty = y + h / 2 - total_h / 2 + title_size * 0.82
    out += svg_text(x + w / 2, ty, title, size=title_size, weight="600")
    for j, line in enumerate(lines):
        out += svg_text(x + w / 2, ty + line_h * (j + 1), line,
                        size=sub_size, fill="var(--muted)")
    return out


def svg_arrow(x1, y1, x2, y2, color="var(--muted)", marker="arrow",
              dash=None, width=1.6):
    dash_style = f"stroke-dasharray:{dash};" if dash else ""
    return (f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'style="stroke:{color};stroke-width:{width};{dash_style}" '
            f'marker-end="url(#{marker})"/>')


def svg_path(d, color="var(--muted)", marker="arrow", dash=None, width=1.6):
    dash_style = f"stroke-dasharray:{dash};" if dash else ""
    return (f'<path d="{d}" fill="none" style="stroke:{color};stroke-width:{width};'
            f'{dash_style}" marker-end="url(#{marker})"/>')


def svg_plus(cx, cy, r=13):
    return (f'<circle cx="{cx}" cy="{cy}" r="{r}" '
            f'style="fill:var(--card);stroke:var(--muted);stroke-width:1.3"/>'
            + svg_text(cx, cy + 4.5, "+", size=15, weight="600"))


def build_arch_svg():
    W, H = 1000, 800
    p = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
         f'width="100%" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Roboto,'
         f'Helvetica,Arial,sans-serif" role="img" aria-label="Tiny OLMoE architecture">']
    p.append("""<defs>
<marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" style="fill:var(--muted)"/></marker>
<marker id="arrow-blue" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" style="fill:var(--accent)"/></marker>
<marker id="arrow-orange" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" style="fill:var(--s2)"/></marker>
</defs>""")

    # left column: the whole model
    p.append(svg_text(185, 20, "the model", size=10, fill="var(--muted)"))
    p.append(svg_box(60, 30, 250, 44, "token ids", "[B, T]"))
    p.append(svg_arrow(185, 74, 185, 100))
    p.append(svg_box(60, 100, 250, 52, "Embedding",
                     f"vocab {CORPUS['vocab']} x {CFG['dim']}"))
    p.append(svg_arrow(185, 152, 185, 180))
    p.append(svg_box(60, 180, 250, 72, "Transformer block 1",
                     "pre-norm attention\n+ sparse MoE", fill="var(--accent-soft)",
                     stroke="var(--accent)"))
    p.append(svg_arrow(185, 252, 185, 280))
    p.append(svg_box(60, 280, 250, 72, "Transformer block 2",
                     "same shape, own router", fill="var(--accent-soft)",
                     stroke="var(--accent)"))
    p.append(svg_arrow(185, 352, 185, 380))
    p.append(svg_box(60, 380, 250, 46, "Final RMSNorm", f"d = {CFG['dim']}"))
    p.append(svg_arrow(185, 426, 185, 454))
    p.append(svg_box(60, 454, 250, 52, "LM head",
                     f"{CFG['dim']} x {CORPUS['vocab']}"))
    p.append(svg_arrow(185, 506, 185, 534))
    p.append(svg_box(60, 534, 250, 46, "logits", "[B, T, vocab]"))

    # legend under the left column
    p.append(svg_text(60, 620, "legend", size=10, fill="var(--muted)", anchor="start"))
    p.append('<rect x="60" y="632" width="18" height="12" rx="3" style="fill:var(--accent-soft);stroke:var(--accent)"/>')
    p.append(svg_text(86, 642, "attention + residual", size=10, anchor="start"))
    p.append('<rect x="60" y="654" width="18" height="12" rx="3" style="fill:var(--moefill);stroke:var(--moeline)"/>')
    p.append(svg_text(86, 664, "router + experts", size=10, anchor="start"))
    p.append('<line x1="60" y1="682" x2="78" y2="682" style="stroke:var(--muted);stroke-width:1.6"/>')
    p.append(svg_text(86, 686, "residual connection", size=10, anchor="start"))
    p.append(svg_text(60, 718, f"{CFG['L']} blocks shown; each block has its own router.",
                      size=9.5, fill="var(--muted)", anchor="start"))

    # right panel: one block expanded
    p.append('<rect x="370" y="20" width="600" height="760" rx="16" '
             'style="fill:none;stroke:var(--line);stroke-width:1.3;stroke-dasharray:6 5"/>')
    p.append(svg_text(670, 45, "one transformer block, expanded", size=13, weight="600"))
    p.append(svg_text(670, 78, f"x   [B, T, {CFG['dim']}]", size=12, weight="600"))
    p.append(svg_arrow(670, 86, 670, 100))

    p.append(svg_box(540, 100, 260, 38, "RMSNorm", fill="var(--card)"))
    p.append(svg_arrow(670, 138, 670, 155))
    p.append(svg_box(540, 155, 260, 58, "Causal self-attention",
                     f"{CFG['nh']} heads - RoPE - QK-Norm",
                     fill="var(--accent-soft)", stroke="var(--accent)"))
    p.append(svg_arrow(670, 213, 670, 232))
    p.append(svg_plus(670, 245))
    p.append(svg_arrow(670, 258, 670, 285))

    p.append(svg_box(540, 285, 260, 38, "RMSNorm", fill="var(--card)"))
    p.append(svg_arrow(670, 323, 670, 340))
    p.append(svg_box(540, 340, 260, 50, "Router",
                     f"linear {CFG['dim']} -> {CFG['E']} experts",
                     fill="var(--moefill)", stroke="var(--moeline)"))
    p.append(svg_arrow(670, 390, 670, 408))
    p.append(svg_box(540, 408, 260, 42, f"top-{CFG['k']} of {CFG['E']}",
                     "softmax, no renormalization, dropless",
                     fill="var(--moefill)", stroke="var(--moeline)"))
    p.append(svg_arrow(670, 450, 670, 468))
    p.append(svg_box(540, 468, 260, 70, f"{CFG['k']} x SwiGLU expert",
                     f"{CFG['dim']} -> {CFG['h']} -> {CFG['dim']}\n"
                     f"{fmt_int(3 * CFG['dim'] * CFG['h'])} parameters each",
                     fill="var(--moefill)", stroke="var(--moeline)"))
    p.append(svg_arrow(670, 538, 670, 556))
    p.append(svg_box(540, 556, 260, 42, "weighted sum",
                     "sum p_i * expert_i(x)",
                     fill="var(--moefill)", stroke="var(--moeline)"))
    p.append(svg_arrow(670, 598, 670, 617))
    p.append(svg_plus(670, 630))
    p.append(svg_arrow(670, 643, 670, 685))
    p.append(svg_text(670, 703, "block output", size=12, weight="600"))

    # residuals
    p.append(svg_path("M670,86 H470 V245 H657", color="var(--muted)", width=1.5))
    p.append(svg_path("M670,258 H450 V630 H657", color="var(--muted)", width=1.5))
    p.append(svg_text(482, 170, "residual", size=9, fill="var(--muted)",
                      anchor="start", opacity="0.9"))

    # dimension notes
    for yy, label in [(120, f"d = {CFG['dim']}"), (185, f"{CFG['nh']} heads"),
                      (365, f"E = {CFG['E']}"), (429, f"k = {CFG['k']}"),
                      (503, f"h = {CFG['h']}")]:
        p.append(svg_text(525, yy, label, size=9.5, fill="var(--muted)", anchor="end"))

    # auxiliary losses
    p.append(svg_box(540, 720, 260, 44, "auxiliary losses",
                     "0.01 x LB + 0.001 x z", fill="var(--card)",
                     stroke="var(--s2)", dash="5 4"))
    p.append(svg_path("M800,365 H880 V742 H800", color="var(--s2)",
                      marker="arrow-orange", dash="5 4", width=1.4))
    p.append(svg_text(888, 560, "router statistics", size=9, fill="var(--s2)",
                      anchor="middle", opacity="0.9").replace(
        '<text ', '<text transform="rotate(90 888 560)" '))

    p.append("</svg>")
    return "".join(p)


def build_expert_grid_svg():
    tok = GRID["token"]
    if tok == " ":
        tok_label = "space"
    elif tok == "?":
        tok_label = "non-printable byte"
    else:
        tok_label = f"'{tok}'"
    probs = GRID["probs"]
    pos = GRID["position"]
    W, H = 780, 440
    p = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
         f'width="100%" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Roboto,'
         f'Helvetica,Arial,sans-serif" role="img" aria-label="64-way router distribution">']
    for li, prob in enumerate(probs):
        x0 = 40 + li * 380
        y0 = 80
        cell, gap = 26, 6
        mx = max(prob) or 1.0
        order = sorted(range(len(prob)), key=lambda i: -prob[i])
        top = set(order[:CFG["k"]])
        rank = {idx: r + 1 for r, idx in enumerate(order[:CFG["k"]])}
        p.append(svg_text(x0 + 125, 38, f"layer {li + 1}", size=13, weight="600"))
        p.append(svg_text(x0 + 125, 56,
                          f"token {tok_label} at position {pos}", size=10,
                          fill="var(--muted)"))
        for idx in range(CFG["E"]):
            row, col = divmod(idx, 8)
            x = x0 + col * (cell + gap)
            y = y0 + row * (cell + gap)
            op = 0.06 + 0.88 * (prob[idx] / mx)
            stroke = "var(--s2)" if idx in top else "var(--line)"
            sw = 2.4 if idx in top else 0.8
            p.append(f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" rx="4" '
                     f'style="fill:var(--accent);fill-opacity:{op:.3f};'
                     f'stroke:{stroke};stroke-width:{sw}"/>')
            if idx in top:
                fill = "#ffffff" if op > 0.55 else "var(--ink)"
                p.append(svg_text(x + cell / 2, y + cell / 2 + 3,
                                  str(rank[idx]), size=9, fill=fill, weight="600"))
        p.append(svg_text(x0 + 125, y0 + 8 * (cell + gap) + 14,
                          "experts 0 ... 63", size=9, fill="var(--muted)"))
        p.append(svg_text(x0 + 125, y0 + 8 * (cell + gap) + 32,
                          f"top-8 mass {sum(sorted(prob, reverse=True)[:CFG['k']]):.3f}",
                          size=9, fill="var(--muted)"))
    p.append(svg_text(40, 398, "shade = router probability", size=9,
                      fill="var(--muted)", anchor="start"))
    for j, op in enumerate([0.10, 0.30, 0.50, 0.70, 0.90]):
        p.append(f'<rect x="{220 + j * 30}" y="388" width="18" height="12" rx="3" '
                 f'style="fill:var(--accent);fill-opacity:{op};stroke:var(--line);stroke-width:0.6"/>')
    p.append(svg_text(370, 398, "low -> high", size=9, fill="var(--muted)", anchor="start"))
    p.append('<rect x="470" y="388" width="18" height="12" rx="3" '
             'style="fill:var(--card);stroke:var(--s2);stroke-width:2.4"/>')
    p.append(svg_text(496, 398, "selected top-8", size=9, fill="var(--muted)", anchor="start"))
    p.append(svg_text(40, 420, "numbers = rank among the selected experts", size=9,
                      fill="var(--muted)", anchor="start"))
    p.append("</svg>")
    return "".join(p)


# === RENDER ===

def build_lede():
    if DENSE_DELTA < -0.01:
        dense_txt = (f"The matched-active dense baseline reaches "
                     f"{DENSE_TEST['ce']:.4f}{dense_cap_suffix(DENSE)}, so the MoE is "
                     f"{-DENSE_DELTA:.4f} nats better at this budget.")
    elif DENSE_DELTA > 0.01:
        dense_txt = (f"The matched-active dense baseline reaches "
                     f"{DENSE_TEST['ce']:.4f}{dense_cap_suffix(DENSE)}, i.e. "
                     f"{DENSE_DELTA:.4f} nats better at this budget.")
    else:
        dense_txt = (f"The matched-active dense baseline reaches "
                     f"{DENSE_TEST['ce']:.4f}{dense_cap_suffix(DENSE)}, essentially "
                     f"tied with the MoE.")
    if DENSE_TOTAL_TEST:
        total_delta = DENSE_TOTAL_TEST["ce"] - TEST_CE
        if abs(total_delta) <= 0.01:
            total_verdict = (f"{abs(total_delta):.4f} nats "
                             f"{'lower' if total_delta < 0 else 'higher'} than the MoE, "
                             f"so the two are essentially tied at this sample size.")
        elif total_delta < 0:
            total_verdict = (f"{abs(total_delta):.4f} nats lower than the MoE, so the "
                             f"dense model is better at the same total parameter count.")
        else:
            total_verdict = (f"{abs(total_delta):.4f} nats higher than the MoE, so the "
                             f"MoE is better at the same total parameter count.")
        dense_txt += (f" The total-matched dense baseline reaches "
                      f"{DENSE_TOTAL_TEST['ce']:.4f}"
                      f"{dense_cap_suffix(DENSE_TOTAL)}, {total_verdict}")
    return (
        f"An {fmt_int(TOTAL)}-parameter sparse mixture of experts - {CFG['E']} fine-grained "
        f"SwiGLU experts per layer, top-{CFG['k']} dropless token-choice routing, QK-Norm "
        f"and RoPE - trained from scratch on WikiText-2 for {TR['steps']:,} steps "
        f"({TOKENS / 1e6:.2f}M byte tokens, about {EPOCHS:.1f} passes) on {DEVICE_LABEL}. "
        f"Every token activates exactly {CFG['k']} experts, so only {ACTIVE_PCT:.1f}% of "
        f"the parameters run per token. On the official held-out test split the model "
        f"reaches cross-entropy {TEST_CE:.4f} - perplexity {TEST_PPL:.2f} over "
        f"{CORPUS['vocab']} byte values, or {TEST_BPB:.3f} bits/byte - which is "
        f"{quality_phrase()} the {UNIFORM_CE:.3f} / {UNIFORM_PPL} uniform-byte baseline. "
        f"{dense_txt} The busiest expert receives {fmt_pct(MAX_SHARE)} of assignments "
        f"({MAX_RATIO:.2f}x uniform)."
    )


def build_meta():
    where = "trained on Kaggle" if M.get("kaggle") else "trained locally"
    return (f"Companion to <code>RESULTS.md</code> &middot; every number is in "
            f"<code>eval/metrics.json</code> &middot; every graph is in "
            f"<code>eval/graphs/</code> (embedded below) &middot; {where} "
            f"&middot; generated {GENERATED}")


def ablation_verdict():
    if AB_DELTA_RATIO > 0.15:
        lead = (f"Without the load-balancing term the busiest expert rises to "
                f"{fmt_pct(AB_NOAUX_MAX)} of assignments ({AB_NOAUX_RATIO:.2f}x uniform) "
                f"versus {fmt_pct(AB_MAIN_MAX)} ({AB_MAIN_RATIO:.2f}x) with it, so the "
                f"term is doing visible work at this budget.")
    elif AB_DELTA_RATIO < -0.15:
        lead = (f"Without the term the router is slightly more balanced "
                f"({fmt_pct(AB_NOAUX_MAX)}, {AB_NOAUX_RATIO:.2f}x uniform, versus "
                f"{fmt_pct(AB_MAIN_MAX)}, {AB_MAIN_RATIO:.2f}x), so at this scale the "
                f"term is cheap insurance rather than the main balancing force.")
    else:
        lead = (f"At {AB_STEP:,} steps the two runs land within "
                f"{abs(AB_DELTA_RATIO):.2f}x of uniform of each other "
                f"({AB_NOAUX_RATIO:.2f}x without LB vs {AB_MAIN_RATIO:.2f}x with it), so "
                f"the term is cheap insurance rather than a dramatic effect at this budget.")
    if abs(AB_DELTA_CE) < 0.02:
        ce_txt = f"Validation CE is essentially unchanged (delta {AB_DELTA_CE:+.4f})."
    elif AB_DELTA_CE > 0:
        ce_txt = f"Validation CE is {AB_DELTA_CE:.4f} higher without it."
    else:
        ce_txt = f"Validation CE is {-AB_DELTA_CE:.4f} lower without it."
    return lead + " " + ce_txt


def ablation_interview():
    if AB_DELTA_RATIO > 0.15:
        return (f"Removing it for {AB_ACTUAL:,} steps pushes the busiest expert to "
                f"{fmt_pct(AB_NOAUX_MAX)} ({AB_NOAUX_RATIO:.2f}x uniform) versus "
                f"{fmt_pct(AB_MAIN_MAX)} ({AB_MAIN_RATIO:.2f}x) with it, so the term is "
                f"doing real work at this scale.")
    if AB_DELTA_RATIO < -0.15:
        return (f"Removing it for {AB_ACTUAL:,} steps leaves the router slightly more "
                f"balanced ({fmt_pct(AB_NOAUX_MAX)}, {AB_NOAUX_RATIO:.2f}x uniform, versus "
                f"{fmt_pct(AB_MAIN_MAX)}, {AB_MAIN_RATIO:.2f}x), so at this scale it is "
                f"cheap insurance rather than the main balancing force.")
    return (f"Removing it for {AB_ACTUAL:,} steps leaves the router within "
            f"{abs(AB_DELTA_RATIO):.2f}x of uniform of the run with it "
            f"({AB_NOAUX_RATIO:.2f}x vs {AB_MAIN_RATIO:.2f}x), so the term is cheap "
            f"insurance at this scale.")


def agreement_verdict():
    if not AGREE:
        return "Not enough layers for a layer-agreement comparison."
    ratio = AGREE["jaccard_mean"] / max(AGREE["expected_jaccard"], 1e-9)
    if ratio < 1.35:
        return ("The observed overlap is close to the random baseline: the two "
                "routers are nearly independent at this scale, so the second layer "
                "is not copying the first, but it is also not learning a strongly "
                "complementary partition.")
    if ratio < 2.5:
        return ("The observed overlap is above the random baseline but far from "
                "identical: the layers share some expert structure without copying "
                "each other.")
    return ("The observed overlap is far above the random baseline: the two routers "
            "converge on a similar expert partition, so much of the second layer's "
            "routing is redundant with the first.")


def agreement_caption():
    if not AGREE:
        return ""
    ratio = AGREE["jaccard_mean"] / max(AGREE["expected_jaccard"], 1e-9)
    if ratio < 1.35:
        return "The observed distribution is close to the random baseline."
    if ratio < 2.5:
        return ("The observed distribution is above the random baseline but far "
                "from identical.")
    return "The observed distribution is far above the random baseline."


def milestone_note():
    return (f"Showing the first, periodic, the best-validation "
            f"({BEST_STEP:,}), and the final ({LAST['step']:,}) checkpoints. All "
            f"{len(MS)} evaluation points are in <code>eval/metrics.json</code>.")


def stopped_note():
    if STOPPED:
        return (f"Training hit the wall-clock cap at step {TR['steps']:,}; the "
                f"best-validation checkpoint is from step {BEST_STEP:,}.")
    return (f"Training completed all {TR['steps']:,} steps; the best-validation "
            f"checkpoint is from step {BEST_STEP:,}.")


def samples_note():
    prog = SAMPLES["progression"]
    n = len(prog)
    if n == 0:
        return ("This run was too short to record intermediate samples; the "
                "best-validation checkpoint is shown below.")
    if n == 1:
        return (f"The best-validation checkpoint (step {prog[0]['step']:,}, "
                f"temperature 0.8) is shown below at four decoding settings.")
    return (f"Temperature 0.8 across {n} recorded checkpoints (steps "
            f"{prog[0]['step']:,}-{prog[-1]['step']:,}); the best-validation "
            f"checkpoint is then shown at four decoding settings.")


def build_mapping():
    return {
        "LEDE": build_lede(),
        "META": build_meta(),
        "ABLATION_TAKEAWAY": ablation_verdict(),
        "ABLATION_INTERVIEW": ablation_interview(),
        "AGREE_VERDICT": agreement_verdict(),
        "AGREE_CAPTION": agreement_caption(),
        "CARDS": cards_html(),
        "SEC1_TABLE": sec1_table(),
        "DATA_TABLE": data_table(),
        "ARCH_SVG": build_arch_svg(),
        "EXPERT_GRID_SVG": build_expert_grid_svg(),
        "G01": data_uri("g01_training_curves.png"),
        "G02": data_uri("g02_expert_utilization.png"),
        "G03": data_uri("g03_routing_entropy.png"),
        "G04": data_uri("g04_routing_heatmap.png"),
        "G05": data_uri("g05_aux_ablation.png"),
        "G06": data_uri("g06_parameter_budget.png"),
        "MILESTONE_TABLE": milestone_table(),
        "MILESTONE_NOTE": milestone_note(),
        "ROUTING_TABLE": routing_table(),
        "ABLATION_TABLE": ablation_table(),
        "PARAM_TABLE": param_table(),
        "COMPARE_TABLE": compare_table(),
        "BENCH_TABLE": benchmark_table(),
        "BENCH_VERDICT": benchmark_verdict(),
        "DENSE_STEPS_SENTENCE": dense_steps_sentence(),
        "SPEC_TABLE": specialization_table(),
        "LAYER_AGREEMENT_TABLE": layer_agreement_table(),
        "K_SWEEP_TABLE": k_sweep_table(),
        "K_SWEEP_VERDICT": k_sweep_verdict(),
        "RANDOM_CONTROL_TABLE": random_control_table(),
        "RANDOM_CONTROL_VERDICT": random_control_verdict(),
        "CALIBRATION_TABLE": calibration_table(),
        "CALIBRATION_NOTE": calibration_note(),
        "CATEGORY_TABLE": category_table(),
        "THROUGHPUT_TABLE": throughput_table(),
        "FAILURE_TABLE": failure_table(),
        "GAP_TABLE": gap_table(),
        "G07": data_uri("g07_benchmarks.png"),
        "G08": data_uri("g08_category_ce.png"),
        "G09": data_uri("g09_specialization.png"),
        "G10": data_uri("g10_calibration.png"),
        "G11": data_uri("g11_layer_agreement.png"),
        "G12": data_uri("g12_k_sweep.png"),
        "SAMPLES_PROGRESSION": (sample_cards(SAMPLES["progression"])
                                if len(SAMPLES["progression"]) > 1 else ""),
        "SAMPLES_FINAL": sample_cards(SAMPLES["final"]),
        "SAMPLES_NOTE": samples_note(),
        "CHECKS_TABLE": checks_table(),
        "CHECKS_SUMMARY": f"{sum(c['pass'] for c in CHECKS)}/{len(CHECKS)} checks passed.",
        "N_CHECKS": str(len(CHECKS)),
        "TOTAL_PARAMS": fmt_int(TOTAL),
        "ACTIVE_PARAMS": fmt_int(ACTIVE),
        "ACTIVE_PCT": f"{ACTIVE_PCT:.1f}%",
        "TOTAL_K": fmt_k(TOTAL),
        "ACTIVE_K": fmt_k(ACTIVE),
        "EXPERT_PARAMS": fmt_int(EXPERT_PARAMS),
        "EXPERT_SHARE": f"{EXPERT_SHARE:.1f}%",
        "ACTIVE_EXPERTS": fmt_int(ACTIVE_EXPERTS),
        "N_STEPS": f"{TR['steps']:,}",
        "MAX_STEPS": f"{TR['max_steps']:,}",
        "MAX_MINUTES": f"{TR.get('max_seconds', 5400) / 60:.0f}",
        "ABLATION_STEPS": f"{AB_STEP:,}",
        "ABLATION_ACTUAL": f"{AB_ACTUAL:,}",
        "TOKENS_SEEN": f"{TOKENS / 1e6:.2f}M",
        "EPOCHS": f"{EPOCHS:.2f}",
        "TRAIN_SECONDS": fmt_duration(MAIN_SECONDS),
        "ABLATION_SECONDS": fmt_duration(AB_SECONDS),
        "DENSE_SECONDS": fmt_duration(DENSE["training"]["seconds"]),
        "DENSE_TOTAL_H": (str(DENSE_TOTAL["config"]["h"])
                          if DENSE_TOTAL else "-"),
        "DENSE_TOTAL_PARAMS": (fmt_int(DENSE_TOTAL["params"]["total"])
                               if DENSE_TOTAL else "-"),
        "DENSE_ACTIVE_GAP": f"{DENSE_ACTIVE_GAP:.1f}%",
        "DENSE_TOTAL_CE": (f"{DENSE_TOTAL_TEST['ce']:.4f}"
                           if DENSE_TOTAL_TEST else "-"),
        "DENSE_TOTAL_DELTA": dense_total_delta_phrase(),
        "DENSE_TOTAL_ECE": (f"{DENSE_TOTAL_TEST['ece']:.4f}"
                            if DENSE_TOTAL_TEST else "-"),
        "DENSE_TOTAL_SECONDS": (fmt_duration(DENSE_TOTAL["training"]["seconds"])
                                if DENSE_TOTAL else "-"),
        "DENSE_TOTAL_MS": (f"{DENSE_TOTAL['training']['ms_per_step']:.0f}"
                           if DENSE_TOTAL else "-"),
        "DENSE_TOTAL_FWD": (f"{TP['dense_total']['median_ms']:.2f}"
                            if TP.get("dense_total") else "-"),
        "TOTAL_SECONDS": fmt_duration(TOTAL_SECONDS),
        "MS_PER_STEP": f"{TR['ms_per_step']:.0f}",
        "DEVICE_LABEL": DEVICE_LABEL,
        "CE_START": f"{CE_START:.4f}",
        "TEST_CE": f"{TEST_CE:.4f}",
        "TEST_PPL": f"{TEST_PPL:.2f}",
        "TEST_BPB": f"{TEST_BPB:.3f}",
        "TRAIN_CE": f"{TRAIN_CE:.4f}",
        "VAL_CE": f"{VAL_CE:.4f}",
        "BEST_VAL": f"{BEST_VAL:.4f}",
        "BEST_STEP": f"{BEST_STEP:,}",
        "CE_RATIO": f"{CE_RATIO:.1f}",
        "UNIFORM_CE": f"{UNIFORM_CE:.4f}",
        "UNIFORM_PPL": str(UNIFORM_PPL),
        "PPL_GAIN": f"{PPL_GAIN:.1f}",
        "CE_GAIN": f"{CE_GAIN:.2f}",
        "LB_FINAL": f"{LB:.3f}",
        "Z_FINAL": f"{Z:.2f}",
        "MAX_SHARE": fmt_pct(MAX_SHARE),
        "MAX_RATIO": f"{MAX_RATIO:.2f}",
        "DEAD_FINAL": str(DEAD),
        "DEAD_SUFFIX": "" if DEAD == 1 else "s",
        "DEAD_VERB": "falls" if DEAD == 1 else "fall",
        "ENTROPY_FINAL": f"{ENTROPY:.3f}",
        "TOP8_FINAL": f"{TOP8:.3f}",
        "AB_STEP": f"{AB_STEP:,}",
        "AB_MAIN_CE": f"{AB_MAIN_CE:.4f}",
        "AB_MAIN_MAX_SHARE": fmt_pct(AB_MAIN_MAX),
        "AB_MAIN_RATIO": f"{AB_MAIN_RATIO:.2f}",
        "AB_MAIN_DEAD": str(AB_MAIN_DEAD),
        "AB_NOAUX_CE": f"{AB_NOAUX_CE:.4f}",
        "AB_NOAUX_MAX_SHARE": fmt_pct(AB_NOAUX_MAX),
        "AB_NOAUX_RATIO": f"{AB_NOAUX_RATIO:.2f}",
        "AB_NOAUX_DEAD": str(AB_NOAUX_DEAD),
        "AB_NOAUX_ENTROPY": f"{AB_NOAUX_ENT:.3f}",
        "AB_DELTA_CE": f"{AB_DELTA_CE:+.4f}",
        "AB_DELTA_RATIO": f"{AB_DELTA_RATIO:+.2f}",
        "STOPPED_EARLY_NOTE": stopped_note(),
        "VOCAB": str(CORPUS["vocab"]),
        "CORPUS_NAME": CORPUS["name"],
        "TRAIN_BYTES": fmt_int(CORPUS["train_bytes"]),
        "VAL_BYTES": fmt_int(CORPUS["val_bytes"]),
        "TEST_BYTES": fmt_int(CORPUS["test_bytes"]),
        "RAW_TRAIN_BYTES": fmt_int(CORPUS["raw_train_bytes"]),
        "RAW_TEST_BYTES": fmt_int(CORPUS["raw_test_bytes"]),
        "TOKENIZER": CORPUS["tokenizer"],
        "TRAIN_MB": f"{CORPUS['train_bytes'] / 1e6:.1f} MB",
        "TEST_MB": f"{CORPUS['test_bytes'] / 1e6:.1f} MB",
        "SAMPLE_LEN": str(len(SAMPLES["final"][0]["text"]) if SAMPLES["final"] else 0),
        "N_PROGRESSION": str(len(SAMPLES["progression"])),
        "E": str(CFG["E"]),
        "K": str(CFG["k"]),
        "DIM": str(CFG["dim"]),
        "H": str(CFG["h"]),
        "NH": str(CFG["nh"]),
        "L": str(CFG["L"]),
        "DENSE_CE": f"{DENSE_TEST['ce']:.4f}",
        "DENSE_PPL": f"{DENSE_TEST['ppl']:.2f}",
        "DENSE_BPB": f"{DENSE_TEST['bpb']:.3f}",
        "DENSE_TOP1": fmt_pct(DENSE_TEST["top1"]),
        "DENSE_TOP5": fmt_pct(DENSE_TEST["top5"]),
        "DENSE_ECE": f"{DENSE_TEST['ece']:.4f}",
        "DENSE_PARAMS": fmt_int(DENSE["params"]["total"]),
        "DENSE_H": str(DENSE["config"]["h"]),
        "MOE_TOP1": fmt_pct(MOE_TEST["top1"]),
        "MOE_TOP5": fmt_pct(MOE_TEST["top5"]),
        "MOE_ECE": f"{MOE_TEST['ece']:.4f}",
        "MOE_MCE": f"{MOE_TEST['mce']:.4f}",
        "MOE_BRIER": f"{MOE_TEST['brier']:.4f}",
        "BEST_CLASSICAL_NAME": BEST_CLASSICAL["name"],
        "BEST_CLASSICAL_CE": f"{BEST_CLASSICAL['ce']:.4f}",
        "BEST_CLASSICAL_TOP1": fmt_pct(BEST_CLASSICAL["top1"]),
        "N_BENCH": fmt_int(BENCH["n_test_tokens"]),
        "TP_MOE_MS": f"{TP['moe']['median_ms']:.2f}",
        "TP_DENSE_MS": f"{TP['dense']['median_ms']:.2f}",
        "TP_MOE_TPS": f"{TP['moe']['tokens_per_s']:.0f}",
        "TP_DENSE_TPS": f"{TP['dense']['tokens_per_s']:.0f}",
        "TP_RATIO": f"{TP['moe']['median_ms'] / TP['dense']['median_ms']:.2f}",
        "TP_BATCH": fmt_int(TP["batch_tokens"]),
        "AGREE_JACCARD": f"{AGREE['jaccard_mean']:.4f}" if AGREE else "-",
        "AGREE_OVERLAP": f"{AGREE['overlap_mean']:.3f}" if AGREE else "-",
        "AGREE_EXPECTED": f"{AGREE['expected_jaccard']:.4f}" if AGREE else "-",
        "GENERATED_AT": GENERATED,
        "TOTAL_JS": str(TOTAL),
        "EXPERT_JS": str(EXPERT_PARAMS),
        "E_JS": str(CFG["E"]),
        "K_JS": str(CFG["k"]),
    }


def render_html():
    template = (BASE / "results_template.html").read_text(encoding="utf-8")
    mapping = build_mapping()
    out = re.sub(r"\{\{([A-Z0-9_]+)\}\}",
                 lambda m: str(mapping.get(m.group(1), "")), template)
    left = sorted(set(re.findall(r"\{\{[A-Z0-9_]+\}\}", out)))
    if left:
        print("WARNING unresolved placeholders:", left)
    (BASE / "RESULTS.html").write_text(out, encoding="utf-8")
    print(f"wrote {BASE / 'RESULTS.html'} ({len(out) / 1e6:.2f} MB)")


def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(out)


def render_md():
    bench_rows = []
    for r in CLASSICAL:
        count = "0" if r["cells"] == 0 else f"{fmt_int(r['cells'])} cells"
        bench_rows.append([r["name"], count, f"{r['ce']:.4f}",
                           f"{r['ppl']:.2f}", f"{r['bpb']:.3f}",
                           fmt_pct(r["top1"]), fmt_pct(r["top5"]), r["note"]])
    bench_rows.append(["dense SwiGLU (active-matched)",
                       f"{fmt_int(DENSE['params']['total'])} total",
                       f"{DENSE_TEST['ce']:.4f}", f"{DENSE_TEST['ppl']:.2f}",
                       f"{DENSE_TEST['bpb']:.3f}", fmt_pct(DENSE_TEST["top1"]),
                       fmt_pct(DENSE_TEST["top5"]),
                       f"h={DENSE['config']['h']}, "
                       + ("same steps" if DENSE["training"]["steps"] == TR["steps"]
                          else f"{DENSE['training']['steps']:,} steps (capped)")])
    if DENSE_TOTAL_TEST:
        bench_rows.append(["dense SwiGLU (total-matched)",
                           f"{fmt_int(DENSE_TOTAL['params']['total'])} total",
                           f"{DENSE_TOTAL_TEST['ce']:.4f}",
                           f"{DENSE_TOTAL_TEST['ppl']:.2f}",
                           f"{DENSE_TOTAL_TEST['bpb']:.3f}",
                           fmt_pct(DENSE_TOTAL_TEST["top1"]),
                           fmt_pct(DENSE_TOTAL_TEST["top5"]),
                           f"h={DENSE_TOTAL['config']['h']}, "
                           + ("same steps"
                              if DENSE_TOTAL["training"]["steps"] == TR["steps"]
                              else f"{DENSE_TOTAL['training']['steps']:,} steps (capped)")])
    bench_rows.append(["**OLMoE top-8**",
                       f"**{fmt_int(TOTAL)} total / {fmt_int(ACTIVE)} active**",
                       f"**{MOE_TEST['ce']:.4f}**", f"**{MOE_TEST['ppl']:.2f}**",
                       f"**{MOE_TEST['bpb']:.3f}**", f"**{fmt_pct(MOE_TEST['top1'])}**",
                       f"**{fmt_pct(MOE_TEST['top5'])}**", "this run"])
    cat_rows = []
    dmap = {c["name"]: c for c in DENSE_TEST["categories"]}
    tmap = ({c["name"]: c for c in DENSE_TOTAL_TEST["categories"]}
            if DENSE_TOTAL_TEST else {})
    for c in MOE_TEST["categories"]:
        if c["tokens"] == 0:
            continue
        d = dmap[c["name"]]
        t = tmap.get(c["name"])
        cat_rows.append([c["name"], fmt_int(c["tokens"]), fmt_pct(c["share"], 1),
                         f"{c['ce']:.3f}", f"{c['ppl']:.2f}", f"{c['bpb']:.3f}",
                         fmt_pct(c["top1"]),
                         f"{d['ce']:.3f}" if d["ce"] is not None else "-",
                         f"{t['ce']:.3f}" if t and t["ce"] is not None else "-"])
    cal_rows = []
    cal_models = [("OLMoE top-8", MOE_TEST), ("dense active", DENSE_TEST)]
    if DENSE_TOTAL_TEST:
        cal_models.append(("dense total", DENSE_TOTAL_TEST))
    for name, t in cal_models:
        cal_rows.append([name, f"{t['ce']:.4f}", fmt_pct(t["top1"]),
                         fmt_pct(t["top5"]), f"{t['ece']:.4f}",
                         f"{t['mce']:.4f}", f"{t['brier']:.4f}"])
    spec_rows = []
    l1 = {c["name"]: c for c in SPEC[0]["categories"]}
    l2 = {c["name"]: c for c in SPEC[1]["categories"]} if len(SPEC) > 1 else {}
    for c in SPEC[0]["categories"]:
        if c["tokens"] == 0:
            continue
        def sc(x):
            if not x or x["top_expert"] is None:
                return ["-", "-", "-"]
            return [str(x["top_expert"]), fmt_pct(x["top_share"]),
                    f"{x['lift']:.2f}x"]
        spec_rows.append([c["name"], fmt_int(c["tokens"]),
                          fmt_pct(c["share"], 1),
                          *sc(l1[c["name"]]), *sc(l2.get(c["name"]))])
    tok_step = TR["batch"] * TR["seq_len"]
    tp_rows = [
        ["forward median", f"{TP['moe']['median_ms']:.2f} ms",
         f"{TP['dense']['median_ms']:.2f} ms",
         f"{TP['dense_total']['median_ms']:.2f} ms"
         if TP.get("dense_total") else "-",
         f"{TP['moe']['median_ms'] / TP['dense']['median_ms']:.2f}x"],
        ["forward tokens/s", f"{TP['moe']['tokens_per_s']:.0f}",
         f"{TP['dense']['tokens_per_s']:.0f}",
         f"{TP['dense_total']['tokens_per_s']:.0f}"
         if TP.get("dense_total") else "-",
         f"{TP['moe']['tokens_per_s'] / TP['dense']['tokens_per_s']:.2f}x"],
        ["training ms/step", f"{TR['ms_per_step']:.1f}",
         f"{DENSE['training']['ms_per_step']:.1f}",
         f"{DENSE_TOTAL['training']['ms_per_step']:.1f}"
         if DENSE_TOTAL else "-",
         f"{TR['ms_per_step'] / DENSE['training']['ms_per_step']:.2f}x"],
        ["total params", fmt_int(TOTAL), fmt_int(DENSE["params"]["total"]),
         fmt_int(DENSE_TOTAL["params"]["total"]) if DENSE_TOTAL else "-",
         f"{TOTAL / DENSE['params']['total']:.2f}x"],
        ["active params", fmt_int(ACTIVE), fmt_int(DENSE["params"]["active"]),
         fmt_int(DENSE_TOTAL["params"]["active"]) if DENSE_TOTAL else "-",
         f"{ACTIVE / DENSE['params']['active']:.2f}x"],
    ]
    fail_rows = [[mode, evidence, meaning]
                 for mode, evidence, meaning in FAILURES]
    rf_rows = [[f"layer {i + 1}", fmt_pct(s["max_share"]),
                fmt_pct(s["min_share"]), str(s["dead"]), f"{s['cv']:.3f}",
                f"{s['entropy']:.3f}", f"{s['top8_mass']:.3f}",
                f"{s['lb']:.3f}"] for i, s in enumerate(RF)]
    agree_rows = ([[
        "mean Jaccard", f"{AGREE['jaccard_mean']:.4f}"],
        ["median Jaccard", f"{AGREE['jaccard_median']:.4f}"],
        ["mean overlap", f"{AGREE['overlap_mean']:.3f} of {CFG['k']} experts"],
        ["random 8-of-64 expectation",
         f"{AGREE['expected_overlap']:.3f} overlap, "
         f"{AGREE['expected_jaccard']:.4f} Jaccard"],
    ] if AGREE else [])
    lines = [
        "# OLMoE on WikiText-2 - results",
        "",
        f"An {fmt_int(TOTAL)}-parameter sparse mixture of experts with {CFG['E']} "
        f"fine-grained SwiGLU experts and top-{CFG['k']} dropless routing, trained "
        f"from scratch on WikiText-2 for {TR['steps']:,} steps "
        f"({TOKENS / 1e6:.2f}M byte tokens, about {EPOCHS:.1f} passes) on "
        f"{DEVICE_LABEL}. Every token activates exactly {CFG['k']} experts, so only "
        f"{ACTIVE_PCT:.1f}% of the parameters run per token. On the official held-out "
        f"test split the model reaches cross-entropy **{TEST_CE:.4f}** "
        f"(perplexity **{TEST_PPL:.2f}**, **{TEST_BPB:.3f}** bits/byte), versus "
        f"{UNIFORM_CE:.3f} / {UNIFORM_PPL} for a uniform byte predictor.",
        "",
        "Every number is in `eval/metrics.json`; every graph is in `eval/graphs/`.",
        "",
        "## 1. What was trained",
        "",
        "| | |",
        "|---|---|",
        f"| Model | `OLMoE` (`olmoe.py`), {CFG['L']} blocks, d={CFG['dim']} |",
        f"| Parameters | {fmt_int(TOTAL)} total; {fmt_int(ACTIVE)} active/token "
        f"({ACTIVE_PCT:.1f}%) |",
        f"| Routing | {CFG['E']} experts, top-{CFG['k']}, dropless, no shared experts |",
        f"| Attention | {CFG['nh']} heads, RoPE theta 10000, QK-Norm, causal |",
        f"| Expert | SwiGLU {CFG['dim']}->{CFG['h']}->{CFG['dim']} |",
        "| Aux losses | 0.01 LB + 0.001 z |",
        f"| Optimizer | AdamW, lr {TR['lr']:g}, batch {TR['batch']} x {TR['seq_len']}, "
        f"{TR['steps']:,} steps |",
        f"| Data | WikiText-2, byte-level UTF-8, vocab {CORPUS['vocab']} |",
        f"| Train / val / test | {fmt_int(CORPUS['train_bytes'])} / "
        f"{fmt_int(CORPUS['val_bytes'])} / {fmt_int(CORPUS['test_bytes'])} bytes |",
        f"| Time | {fmt_duration(MAIN_SECONDS)} main + {fmt_duration(AB_SECONDS)} "
        f"ablation ({DEVICE_LABEL}) |",
        "",
        "The official `train.txt` is split into the first 95% for training and the last "
        "5% for validation; the official `test.txt` is held out until the final "
        "evaluation. The tokenizer is byte-level, so no vocabulary is learned and every "
        "UTF-8 byte is a token. Wiki markup and `<unk>` markers are literal bytes.",
        "",
        "## 2. Data",
        "",
        f"WikiText-2 official train/test split, byte-level UTF-8, vocabulary "
        f"{CORPUS['vocab']}. The 95% training split is "
        f"{fmt_int(CORPUS['train_bytes'])} bytes; the held-out 5% validation split is "
        f"{fmt_int(CORPUS['val_bytes'])} bytes; the official test split is "
        f"{fmt_int(CORPUS['test_bytes'])} bytes. The test split is touched once, after "
        f"checkpoint selection.",
        "",
        "## 3. Headline metrics and baselines",
        "",
        f"All models are scored on the same {BENCH['n_test_tokens']:,} held-out test "
        f"bytes. That is a fixed random sample of the official test split "
        f"({fmt_int(CORPUS['test_bytes'])} bytes total), drawn once with a fixed seed "
        f"and shared by every model; it is a sample, so small CE differences carry "
        f"sampling error. The count baselines are byte uniform, unigram, bigram, and trigram "
        f"models with add-1 smoothing. There are two dense neural baselines with the "
        f"same attention and embedding stack, seed, data order, optimizer, and "
        f"learning rate. {dense_steps_sentence()} The active-matched model has hidden "
        f"size {DENSE['config']['h']} ({fmt_int(DENSE['params']['total'])} parameters, "
        f"all active, about {DENSE_ACTIVE_GAP:.1f}% fewer than the MoE's active count "
        f"because it has no routers); the total-matched model has hidden size "
        f"{DENSE_TOTAL['config']['h']} "
        f"({fmt_int(DENSE_TOTAL['params']['total'])} parameters, within 0.03% of the "
        f"MoE's {fmt_int(TOTAL)} total). The MoE has {fmt_int(TOTAL)} total but "
        f"{fmt_int(ACTIVE)} active per token.",
        "",
        md_table(["model", "counts / parameters", "test CE", "test PPL",
                  "bits/byte", "top-1", "top-5", "notes"], bench_rows),
        "",
        benchmark_verdict(),
        "",
        f"I do not report MMLU, GSM8K, or HellaSwag. A {fmt_int(TOTAL)}-parameter "
        f"byte-level model trained on {CORPUS['train_bytes'] / 1e6:.1f} MB of text "
        f"cannot produce a meaningful score on them. The benchmark that is meaningful "
        f"at this scale is held-out next-byte prediction against count and dense "
        f"baselines on exactly the same bytes.",
        "",
        "![benchmarks](eval/graphs/g07_benchmarks.png)",
        "",
        "## 4. Training",
        "",
        f"Validation cross-entropy falls from {CE_START:.4f} at step 1 to "
        f"**{BEST_VAL:.4f}** at the best checkpoint (step {BEST_STEP:,}); the final "
        f"held-out test CE is **{TEST_CE:.4f}**. Training CE is {TRAIN_CE:.4f} and "
        f"validation CE is {VAL_CE:.4f} on the fixed evaluation batches. The raw "
        f"load-balancing loss at the last step is {LB_LAST:.2f} (uniform = 1.0) and "
        f"the raw router z-loss is {Z:.2f}.",
        "",
        "![training curves](eval/graphs/g01_training_curves.png)",
        "",
        f"![expert utilization](eval/graphs/g02_expert_utilization.png)",
        "",
        "## 5. Routing and specialization",
        "",
        f"Uniform expert share is {100 / CFG['E']:.2f}%. The largest expert gets "
        f"**{fmt_pct(MAX_SHARE)}** ({MAX_RATIO:.2f}x uniform); {DEAD} "
        f"expert{'s' if DEAD != 1 else ''} {'fall' if DEAD != 1 else 'falls'} below "
        f"a quarter of uniform share. Mean normalized routing entropy is "
        f"**{ENTROPY:.3f}** (1.0 = uniform over {CFG['E']}, 0.5 = uniform over the "
        f"chosen {CFG['k']}); mean top-{CFG['k']} mass is {TOP8:.3f}.",
        "",
        "![routing entropy](eval/graphs/g03_routing_entropy.png)",
        "",
        "![routing heatmap](eval/graphs/g04_routing_heatmap.png)",
        "",
        md_table(["layer", "max share", "min share", "dead", "CV",
                  "norm. entropy", "top-8 mass", "LB loss"], rf_rows),
        "",
        "**Expert specialization by byte category.** Each validation token's top-8 "
        "assignments are grouped by the byte it predicts. The table reports the "
        "busiest expert per category per layer, its share of that category's "
        "assignments, and the lift over that expert's global share. This is "
        "descriptive, not a causal claim about what an expert represents.",
        "",
        md_table(["category", "tokens", "share", "L1 top expert", "L1 share",
                  "L1 lift", "L2 top expert", "L2 share", "L2 lift"], spec_rows),
        "",
        "![specialization](eval/graphs/g09_specialization.png)",
        "",
        f"**Do the two layers route alike?** Two independent random 8-of-64 sets "
        f"share one expert on average, with a Jaccard overlap of about "
        f"{AGREE['expected_jaccard']:.4f}." if AGREE else
        "**Do the two layers route alike?** Not enough layers for this comparison.",
        "",
        agreement_verdict() if AGREE else "",
        "",
        md_table(["metric", "value"], agree_rows) if AGREE else "",
        "",
        "![layer agreement](eval/graphs/g11_layer_agreement.png)" if AGREE else "",
        "",
        f"**Routing width at inference.** {k_sweep_verdict()}",
        "",
        md_table(["k", "active params", "share of total", "test CE", "PPL",
                  "bits/byte", "top-1", "top-5"],
                 [[str(r["k"]), fmt_int(r["active"]),
                   fmt_pct(r["active"] / TOTAL, 1), f"{r['ce']:.4f}",
                   f"{r['ppl']:.2f}", f"{r['bpb']:.3f}",
                   fmt_pct(r["top1"]), fmt_pct(r["top5"])] for r in K_SWEEP])
        if K_SWEEP else "",
        "",
        "![k sweep](eval/graphs/g12_k_sweep.png)" if K_SWEEP else "",
        "",
        f"**Is the router doing anything?** {random_control_verdict()}",
        "",
        md_table(["routing at inference", "test CE", "PPL", "top-1", "top-5"],
                 [[r["mode"], f"{r['ce']:.4f}", f"{r['ppl']:.2f}",
                   fmt_pct(r["top1"]), fmt_pct(r["top5"])]
                  for r in RANDOM_CONTROL]) if RANDOM_CONTROL else "",
        "",
        "## 6. Does the load-balancing loss matter?",
        "",
        f"At step {AB_STEP:,}, with LB the model reaches validation CE "
        f"{AB_MAIN_CE:.4f} and a maximum share of {fmt_pct(AB_MAIN_MAX)} "
        f"({AB_MAIN_RATIO:.2f}x uniform). Without LB it reaches CE {AB_NOAUX_CE:.4f} "
        f"and a maximum share of {fmt_pct(AB_NOAUX_MAX)} ({AB_NOAUX_RATIO:.2f}x), with "
        f"{AB_NOAUX_DEAD} dead experts versus {AB_MAIN_DEAD}.",
        "",
        "![aux ablation](eval/graphs/g05_aux_ablation.png)",
        "",
        "## 7. Parameter budget",
        "",
        f"Only {ACTIVE_PCT:.1f}% of parameters run per token. The expert bank is "
        f"{EXPERT_SHARE:.1f}% of total parameters; at k={CFG['k']} one eighth of it runs.",
        "",
        "![parameter budget](eval/graphs/g06_parameter_budget.png)",
        "",
        "| component | parameters | share | active/token |",
        "|---|---:|---:|---:|",
        f"| expert bank | {fmt_int(EXPERT_PARAMS)} | {EXPERT_SHARE:.1f}% | "
        f"{fmt_int(ACTIVE_EXPERTS)} |",
        f"| attention | {fmt_int(PB['attention'])} | "
        f"{100 * PB['attention'] / TOTAL:.2f}% | {fmt_int(PB['attention'])} |",
        f"| router | {fmt_int(PB['router'])} | {100 * PB['router'] / TOTAL:.2f}% | "
        f"{fmt_int(PB['router'])} |",
        f"| embed + head | {fmt_int(PB['embedding'] + PB['head'])} | "
        f"{100 * (PB['embedding'] + PB['head']) / TOTAL:.2f}% | "
        f"{fmt_int(PB['embedding'] + PB['head'])} |",
        f"| norms | {fmt_int(PB['norms'])} | {100 * PB['norms'] / TOTAL:.2f}% | "
        f"{fmt_int(PB['norms'])} |",
        f"| **total** | **{fmt_int(TOTAL)}** | **100%** | **{fmt_int(ACTIVE)}** |",
        "",
        "## 8. Calibration, error analysis, failure modes",
        "",
        f"The MoE's expected calibration error is **{MOE_TEST['ece']:.4f}** "
        f"(MCE {MOE_TEST['mce']:.4f}, Brier {MOE_TEST['brier']:.4f}); the "
        f"active-matched dense baseline's ECE is **{DENSE_TEST['ece']:.4f}** and "
        f"the total-matched baseline's is "
        f"**{DENSE_TOTAL_TEST['ece'] if DENSE_TOTAL_TEST else float('nan'):.4f}**. "
        f"Softmax confidence is not a calibrated probability of correctness at this "
        f"scale.",
        "",
        md_table(["model", "test CE", "top-1", "top-5", "ECE", "MCE",
                  "Brier (top-1)"], cal_rows),
        "",
        calibration_note(),
        "",
        "![calibration](eval/graphs/g10_calibration.png)",
        "",
        "Test error by target byte category (both dense baselines are shown for "
        "comparison):",
        "",
        md_table(["target category", "test bytes", "share", "MoE CE", "MoE PPL",
                  "MoE bits/byte", "MoE top-1", "dense active CE",
                  "dense total CE"], cat_rows),
        "",
        "![category CE](eval/graphs/g08_category_ce.png)",
        "",
        md_table(["failure mode", "evidence from this run", "what it means"],
                 fail_rows),
        "",
        "## 9. Throughput",
        "",
        f"The MoE implementation loops over the {CFG['E']} experts in Python, so it "
        f"is correctness-first, not an optimized grouped-GEMM kernel. Forward latency "
        f"is the median of 20 iterations after 5 warmups on a fixed "
        f"{TP['batch_tokens']:,}-byte batch; training ms/step is the median of the "
        f"last 100 steps. The MoE forward pass is "
        f"{TP['moe']['median_ms'] / TP['dense']['median_ms']:.2f}x the active-matched "
        f"dense latency. The total-matched dense model measures "
        f"{TP['dense_total']['median_ms']:.2f} ms. At this tiny batch the GPU is not "
        f"saturated, so this is not a compute-bound FLOP measurement.",
        "",
        md_table(["metric", "OLMoE top-8", "dense active-matched",
                  "dense total-matched", "MoE / dense-active"], tp_rows),
        "",
        "## 10. Samples",
        "",
    ]
    if len(SAMPLES["progression"]) > 1:
        lines += ["Same prompt and seed across the checkpoints (temperature 0.8):", ""]
        for s in SAMPLES["progression"]:
            lines += [f"**step {s['step']:,}**", "", "```text", s["text"], "```", ""]
    lines += ["Best-validation checkpoint, four decoding settings:", ""]
    for s in SAMPLES["final"]:
        lines += [f"**{s['label']}**", "", "```text", s["text"], "```", ""]
    lines += [
        "Byte-level samples from a sub-million-parameter model are not fluent. They "
        "show that the tokenizer, router, experts, and LM head are wired correctly; "
        "they are not a language-model quality claim.",
        "",
        "## 11. Checks",
        "",
        f"{sum(c['pass'] for c in CHECKS)}/{len(CHECKS)} implementation checks passed:",
        "",
    ]
    for c in CHECKS:
        mark = "PASS" if c["pass"] else "FAIL"
        lines.append(f"- **{mark}** {c['name']}: {c['observed']}")
    lines += [
        "",
        "## 12. Where everything is",
        "",
        "```text",
        "eval/metrics.json          all numbers (source of truth)",
        "eval/graphs/g01..g12.png   twelve figures",
        "checkpoints/olmoe_final.pt best-validation state_dict (main run)",
        "checkpoints/olmoe_noaux.pt final state_dict (no-LB ablation)",
        "checkpoints/dense_baseline.pt matched-active dense baseline",
        "checkpoints/dense_total.pt matched-total dense baseline",
        "make_results.py            train + evaluate + plot",
        "make_report.py             metrics.json -> RESULTS.html / RESULTS.md",
        "results_template.html      HTML template",
        "```",
        "",
        "## 13. What I do not claim",
        "",
        "- Not a reproduction of OLMoE-1B-7B: this is about 1/8,000th the parameter "
        "count, byte-level, and trained on 10.8 MB of text instead of 5T tokens.",
        "- No downstream benchmarks, instruction tuning, or broad generalization. The "
        "test split is WikiText-2 only, and the model is tiny.",
        "- The specialization analysis is descriptive: it groups assignments by byte "
        "category and reports concentration; it does not prove that an expert learned "
        "a linguistic concept.",
        "- The throughput number is a naive PyTorch implementation on one device, not "
        "an optimized MoE kernel and not a FLOPs claim.",
        "- The count and dense baselines are small-scale sanity checks; they do not "
        "establish that MoE is better or worse in general.",
        f"- The no-LB ablation is one seed at {AB_ACTUAL:,} steps. It shows the "
        "mechanism, not a scaling law.",
        "- The main comparison and both dense baselines are a single seed. There are "
        "no error bars or significance tests, so small differences should not be "
        "over-read.",
        "- There is no router z-loss ablation and no trained-k ablation. The k sweep "
        "evaluates one trained checkpoint at different inference widths; it is not a "
        "set of models trained with different k.",
        "- No FLOP measurement. The comparison uses stored and active parameter counts "
        "plus wall-clock latency, not hardware-counter FLOPs.",
        "- Byte-level tokenization means these perplexities are not comparable to "
        "word-level or BPE-level numbers in the OLMoE paper.",
        "- QK-Norm is applied to the full q/k projection before the head split, not "
        "per head as in the paper. At this width the difference is small, but it is a "
        "deviation from the reference implementation.",
        "- No shared experts, no token dropping, no capacity factor, no FP8/BF16, no "
        "distributed training. The implementation keeps the routing structure, not the "
        "systems stack.",
        "",
        "### Gap analysis",
        "",
        "The list above is about claims; this table is about coverage. It separates "
        "what this run actually measures from what a full study would need, so the "
        "missing pieces are explicit rather than implied.",
        "",
        "| gap | why it matters | what a full study would add |",
        "| --- | --- | --- |",
        *[f"| {gap} | {why} | {what} |" for gap, why, what in GAPS],
        "",
        "## 14. Interview version",
        "",
        f"I implemented OLMoE's sparse MoE block in about 100 lines: 64 fine-grained "
        f"SwiGLU experts per layer, top-8 dropless token-choice routing, QK-Norm, "
        f"RoPE, and the paper's 0.01 load-balancing plus 0.001 router z-loss. The "
        f"model has {fmt_int(TOTAL)} parameters but only {fmt_int(ACTIVE)} active per "
        f"token ({ACTIVE_PCT:.1f}%), and I trained it from scratch on WikiText-2 for "
        f"{TR['steps']:,} steps on {DEVICE_LABEL}.",
        "",
        f"The router does not collapse: the busiest expert gets {fmt_pct(MAX_SHARE)} of "
        f"assignments ({MAX_RATIO:.2f}x uniform), and per-token routing entropy is "
        f"{ENTROPY:.3f} of the maximum. {ablation_interview()}",
        "",
        f"On the official test split the MoE reaches CE {TEST_CE:.4f} "
        f"(PPL {TEST_PPL:.2f}, {TEST_BPB:.3f} bits/byte, top-1 {fmt_pct(MOE_TEST['top1'])}, "
        f"top-5 {fmt_pct(MOE_TEST['top5'])}), versus {UNIFORM_CE:.4f} / "
        f"{UNIFORM_PPL} for a uniform byte predictor. The best count baseline is "
        f"{BEST_CLASSICAL['name']} at {BEST_CLASSICAL['ce']:.4f}, the "
        f"matched-active dense baseline is at {DENSE_TEST['ce']:.4f}, and the "
        f"total-matched dense baseline is at "
        f"{DENSE_TOTAL_TEST['ce'] if DENSE_TOTAL_TEST else float('nan'):.4f} "
        f"({dense_total_delta_phrase()}).",
        "",
        f"I verified the implementation with {sum(c['pass'] for c in CHECKS)}/"
        f"{len(CHECKS)} unit checks, including hand-recomputed load-balancing and "
        f"z-loss values, a causal-mask test, and a top-k no-renormalization check. "
        f"The honest caveat is throughput: the naive expert loop is "
        f"{TP['moe']['median_ms'] / TP['dense']['median_ms']:.2f}x the active-matched "
        f"dense forward latency, so this demonstrates the routing mechanics, not an "
        f"efficient MoE kernel.",
        "",
    ]
    (BASE / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {BASE / 'RESULTS.md'}")


if __name__ == "__main__":
    render_html()
    render_md()
