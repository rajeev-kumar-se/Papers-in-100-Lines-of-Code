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

FINAL = TR["milestones"][-1]
FIRST = TR["milestones"][0]
MAIN750 = next(m for m in TR["milestones"] if m["step"] == AB["step"])

TOTAL = PR["total"]
ACTIVE = PR["active"]
ACTIVE_PCT = 100.0 * ACTIVE / TOTAL
EXPERT_PARAMS = PB["experts"]
EXPERT_SHARE = 100.0 * EXPERT_PARAMS / TOTAL
ACTIVE_EXPERTS = PR["active_experts"]

MAX_SHARE = max(s["max_share"] for s in RF)
MAX_RATIO = MAX_SHARE * CFG["E"]
DEAD = sum(s["dead"] for s in RF)
ENTROPY = sum(s["entropy"] for s in RF) / len(RF)
TOP8 = sum(s["top8_mass"] for s in RF) / len(RF)
LB = sum(s["lb"] for s in RF) / len(RF)
Z = TR["history"]["z"][-1]

CE_FINAL = FINAL["eval_ce"]
CE_START = FIRST["eval_ce"]
CE_750 = MAIN750["eval_ce"]
MAIN750_MAX = max(s["max_share"] for s in MAIN750["routing"])
MAIN750_RATIO = MAIN750_MAX * CFG["E"]
MAIN750_DEAD = sum(s["dead"] for s in MAIN750["routing"])

NOAUX_CE = AB["eval_ce"]
NOAUX_MAX = max(s["max_share"] for s in AB["routing"])
NOAUX_RATIO = NOAUX_MAX * CFG["E"]
NOAUX_DEAD = sum(s["dead"] for s in AB["routing"])
NOAUX_ENT = sum(s["entropy"] for s in AB["routing"]) / len(AB["routing"])

DEVICE_LABEL = M.get("device_name", "CPU")
if M.get("kaggle"):
    DEVICE_LABEL += " (Kaggle)"
GENERATED = M.get("generated_at", "")


def fmt_int(n):
    return f"{int(n):,}"


def fmt_k(n):
    return f"{n / 1000:.0f}k"


def fmt_duration(seconds):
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


def cards_html():
    items = [
        ("total parameters", fmt_k(TOTAL), f"{CFG['E']} experts x {CFG['L']} layers"),
        ("active per token", fmt_k(ACTIVE), f"{ACTIVE_PCT:.1f}% of total"),
        ("experts", str(CFG["E"]), f"top-{CFG['k']} per token"),
        ("final eval CE", f"{CE_FINAL:.4f}", "fixed eval batch"),
        ("max expert share", fmt_pct(MAX_SHARE), f"{MAX_RATIO:.2f}x uniform"),
        ("training", fmt_duration(TR["seconds"]),
         f"{TR['ms_per_step']:.0f} ms/step - {DEVICE_LABEL}"),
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
        ("Optimizer", f"AdamW, lr {TR['lr']:g}, eps 1e-8, batch "
                      f"{TR['batch']} x {TR['seq_len']} tokens, {TR['steps']:,} steps"),
        ("Data", f"{CORPUS['base_chars']:,}-character corpus repeated {CORPUS['repeats']}x "
                 f"({CORPUS['length']:,} characters total), character-level, "
                 f"vocab {CORPUS['unique']}"),
        ("Time", f"{fmt_duration(TR['seconds'])} "
                 f"({TR['ms_per_step']:.0f} ms/step, {DEVICE_LABEL})"),
    ])


def milestone_table():
    rows = []
    for m in TR["milestones"]:
        r = m["routing"]
        rows.append([
            f"{m['step']:,}",
            f"{m['eval_ce']:.4f}",
            f"{sum(x['lb'] for x in r) / len(r):.3f}",
            fmt_pct(max(x["max_share"] for x in r)),
            f"{sum(x['entropy'] for x in r) / len(r):.3f}",
            f"{sum(x['top8_mass'] for x in r) / len(r):.3f}",
        ])
    return table(["step", "eval CE", "LB loss", "max share", "norm. entropy",
                  "top-8 mass"], rows)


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
    def row(label, ce, routing):
        return [
            label, f"{ce:.4f}",
            fmt_pct(max(x["max_share"] for x in routing)),
            f"{max(x['max_share'] for x in routing) * CFG['E']:.2f}x",
            f"{sum(x['cv'] for x in routing) / len(routing):.3f}",
            str(sum(x["dead"] for x in routing)),
            f"{sum(x['entropy'] for x in routing) / len(routing):.3f}",
        ]
    return table(["run at step 750", "eval CE", "max share", "vs uniform", "CV",
                  "dead", "norm. entropy"], [
        row("with LB loss (0.01)", CE_750, MAIN750["routing"]),
        row("without LB loss", NOAUX_CE, AB["routing"]),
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
        ("context length", f"{TR['seq_len']} (training)", "4,096"),
        ("training tokens", f"{TR['tokens_seen'] / 1e6:.2f}M", "5T"),
        ("auxiliary weights", "0.01 LB + 0.001 z", "same"),
        ("hardware", DEVICE_LABEL, "GPU cluster"),
    ]
    return table(["property", "toy (this repo)", "OLMoE-1B-7B"], rows)


def sample_cards(items):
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
         f'Helvetica,Arial,sans-serif" role="img" aria-label="Toy OLMoE architecture">']
    p.append("""<defs>
<marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" style="fill:var(--muted)"/></marker>
<marker id="arrow-blue" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" style="fill:var(--accent)"/></marker>
<marker id="arrow-orange" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" style="fill:var(--s2)"/></marker>
</defs>""")

    # left column: the whole model
    p.append(svg_text(185, 20, "the model", size=10, fill="var(--muted)"))
    p.append(svg_box(60, 30, 250, 44, "token ids", "[B, T]"))
    p.append(svg_arrow(185, 74, 185, 100))
    p.append(svg_box(60, 100, 250, 52, "Embedding", f"vocab {CORPUS['unique']} x {CFG['dim']}"))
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
                     f"{CFG['dim']} x {CORPUS['unique']}"))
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
    p.append(svg_text(670, 78, "x   [B, T, 64]", size=12, weight="600"))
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
                     "softmax, no renormalization",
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
    token = GRID["token"]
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
                          f"token '{token}' at position {pos}", size=10,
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
    if NOAUX_RATIO > MAX_RATIO * 1.15:
        ab = (f"A 750-step run without the load-balancing term pushes the largest "
              f"expert to {NOAUX_RATIO:.2f}x uniform, versus {MAIN750_RATIO:.2f}x with it.")
    else:
        ab = (f"At this scale, removing the load-balancing term for 750 steps changes "
              f"little ({NOAUX_RATIO:.2f}x vs {MAIN750_RATIO:.2f}x uniform), so the loss "
              f"is cheap insurance rather than a dramatic effect.")
    return (
        f"An {fmt_int(TOTAL)}-parameter sparse mixture of experts - {CFG['E']} fine-grained "
        f"SwiGLU experts, top-{CFG['k']} routing, QK-Norm and RoPE - trained for "
        f"{TR['steps']:,} steps on {DEVICE_LABEL}. Every token activates exactly "
        f"{CFG['k']} experts; routing stays within {MAX_RATIO:.2f}x of uniform, and the "
        f"final fixed-batch cross-entropy is {CE_FINAL:.4f} on a corpus the model has "
        f"effectively memorized. {ab}")


def build_meta():
    return (f"Companion to <code>RESULTS.md</code> &middot; every number is in "
            f"<code>eval/metrics.json</code> &middot; every graph is in "
            f"<code>eval/graphs/</code> (embedded below) &middot; generated "
            f"{GENERATED}")


def ablation_verdict():
    delta = NOAUX_RATIO - MAIN750_RATIO
    if delta > 0.25:
        return (f"Without the term, the same run drifts to {NOAUX_RATIO:.2f}x uniform "
                f"versus {MAIN750_RATIO:.2f}x with it, so the auxiliary loss is doing "
                f"real work at this scale.")
    if delta < -0.25:
        return (f"Without the term, the same run is slightly more balanced "
                f"({NOAUX_RATIO:.2f}x vs {MAIN750_RATIO:.2f}x uniform), so at this "
                f"scale the term is not what keeps the router balanced.")
    return (f"Without the term, the same run lands at {NOAUX_RATIO:.2f}x uniform versus "
            f"{MAIN750_RATIO:.2f}x with it, so at this scale the term is cheap insurance "
            f"rather than a dramatic effect.")


def ablation_interview():
    delta = NOAUX_RATIO - MAIN750_RATIO
    if delta > 0.25:
        return (f"A same-seed ablation without the load-balancing term drifts to "
                f"{fmt_pct(NOAUX_MAX)} ({NOAUX_RATIO:.2f}x uniform) versus "
                f"{fmt_pct(MAIN750_MAX)} ({MAIN750_RATIO:.2f}x) with it, which is what "
                f"the auxiliary loss prevents.")
    if delta < -0.25:
        return (f"A same-seed ablation without the load-balancing term is slightly more "
                f"balanced ({fmt_pct(NOAUX_MAX)}, {NOAUX_RATIO:.2f}x uniform, versus "
                f"{fmt_pct(MAIN750_MAX)}, {MAIN750_RATIO:.2f}x), so at this scale the "
                f"term is cheap insurance rather than the main balancing force.")
    return (f"A same-seed ablation without the load-balancing term lands at "
            f"{fmt_pct(NOAUX_MAX)} ({NOAUX_RATIO:.2f}x uniform) versus "
            f"{fmt_pct(MAIN750_MAX)} ({MAIN750_RATIO:.2f}x) with it, so at this scale "
            f"the term is cheap insurance rather than a dramatic effect.")


def build_mapping():
    return {
        "LEDE": build_lede(),
        "META": build_meta(),
        "ABLATION_TAKEAWAY": ablation_verdict(),
        "ABLATION_INTERVIEW": ablation_interview(),
        "CARDS": cards_html(),
        "SEC1_TABLE": sec1_table(),
        "ARCH_SVG": build_arch_svg(),
        "EXPERT_GRID_SVG": build_expert_grid_svg(),
        "G01": data_uri("g01_training_curves.png"),
        "G02": data_uri("g02_expert_utilization.png"),
        "G03": data_uri("g03_routing_entropy.png"),
        "G04": data_uri("g04_routing_heatmap.png"),
        "G05": data_uri("g05_aux_ablation.png"),
        "G06": data_uri("g06_parameter_budget.png"),
        "MILESTONE_TABLE": milestone_table(),
        "ROUTING_TABLE": routing_table(),
        "ABLATION_TABLE": ablation_table(),
        "PARAM_TABLE": param_table(),
        "COMPARE_TABLE": compare_table(),
        "SAMPLES_PROGRESSION": sample_cards(SAMPLES["progression"]),
        "SAMPLES_FINAL": sample_cards(SAMPLES["final"]),
        "CHECKS_TABLE": checks_table(),
        "CHECKS_SUMMARY": f"{sum(c['pass'] for c in CHECKS)}/{len(CHECKS)} checks passed.",
        "TOTAL_PARAMS": fmt_int(TOTAL),
        "ACTIVE_PARAMS": fmt_int(ACTIVE),
        "ACTIVE_PCT": f"{ACTIVE_PCT:.1f}%",
        "TOTAL_K": fmt_k(TOTAL),
        "ACTIVE_K": fmt_k(ACTIVE),
        "EXPERT_PARAMS": fmt_int(EXPERT_PARAMS),
        "EXPERT_SHARE": f"{EXPERT_SHARE:.1f}%",
        "ACTIVE_EXPERTS": fmt_int(ACTIVE_EXPERTS),
        "N_STEPS": f"{TR['steps']:,}",
        "ABLATION_STEPS": f"{AB['steps']:,}",
        "TOKENS_SEEN": f"{TR['tokens_seen'] / 1e6:.2f}M",
        "TRAIN_SECONDS": fmt_duration(TR["seconds"]),
        "MS_PER_STEP": f"{TR['ms_per_step']:.0f}",
        "DEVICE_LABEL": DEVICE_LABEL,
        "CE_START": f"{CE_START:.4f}",
        "CE_FINAL": f"{CE_FINAL:.4f}",
        "CE_RATIO": f"{CE_START / CE_FINAL:.1f}",
        "LB_FINAL": f"{LB:.3f}",
        "Z_FINAL": f"{Z:.2f}",
        "MAX_SHARE": fmt_pct(MAX_SHARE),
        "MAX_RATIO": f"{MAX_RATIO:.2f}",
        "DEAD_FINAL": str(DEAD),
        "ENTROPY_FINAL": f"{ENTROPY:.3f}",
        "TOP8_FINAL": f"{TOP8:.3f}",
        "MAIN750_CE": f"{CE_750:.4f}",
        "MAIN750_MAX_SHARE": fmt_pct(MAIN750_MAX),
        "MAIN750_RATIO": f"{MAIN750_RATIO:.2f}",
        "MAIN750_DEAD": str(MAIN750_DEAD),
        "NOAUX_CE": f"{NOAUX_CE:.4f}",
        "NOAUX_MAX_SHARE": fmt_pct(NOAUX_MAX),
        "NOAUX_RATIO": f"{NOAUX_RATIO:.2f}",
        "NOAUX_DEAD": str(NOAUX_DEAD),
        "NOAUX_ENTROPY": f"{NOAUX_ENT:.3f}",
        "VOCAB": str(CORPUS["unique"]),
        "CORPUS_CHARS": fmt_int(CORPUS["chars"]),
        "CORPUS_LEN": fmt_int(CORPUS["length"]),
        "CORPUS_REPEATS": str(CORPUS["repeats"]),
        "E": str(CFG["E"]),
        "K": str(CFG["k"]),
        "DIM": str(CFG["dim"]),
        "H": str(CFG["h"]),
        "NH": str(CFG["nh"]),
        "L": str(CFG["L"]),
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


def render_md():
    lines = [
        "# OLMoE on a tiny corpus - results",
        "",
        f"An {fmt_int(TOTAL)}-parameter sparse mixture of experts with {CFG['E']} "
        f"fine-grained SwiGLU experts and top-{CFG['k']} routing, trained for "
        f"{TR['steps']:,} steps on {DEVICE_LABEL}. Every token activates exactly "
        f"{CFG['k']} experts; the largest expert receives {fmt_pct(MAX_SHARE)} of "
        f"assignments ({MAX_RATIO:.2f}x uniform), and final fixed-batch cross-entropy "
        f"is **{CE_FINAL:.4f}**.",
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
        f"| Data | {CORPUS['base_chars']:,} chars repeated {CORPUS['repeats']}x "
        f"({CORPUS['length']:,} total), char-level, vocab {CORPUS['unique']} |",
        f"| Time | {fmt_duration(TR['seconds'])} ({TR['ms_per_step']:.0f} ms/step, "
        f"{DEVICE_LABEL}) |",
        "",
        "## 2. Training",
        "",
        f"Cross-entropy falls from {CE_START:.4f} to {CE_FINAL:.4f} "
        f"({CE_START / CE_FINAL:.1f}x). The load-balancing loss stays near 1.0 and the "
        f"router z-loss falls to {Z:.2f}. The corpus is repeated {CORPUS['repeats']}x, so "
        "this is memorization, not generalization.",
        "",
        "![training curves](eval/graphs/g01_training_curves.png)",
        "",
        "## 3. Routing",
        "",
        f"Uniform expert share is {100 / CFG['E']:.2f}%. The largest expert gets "
        f"{fmt_pct(MAX_SHARE)} ({MAX_RATIO:.2f}x uniform); {DEAD} experts fall below a "
        f"quarter of uniform share. Mean normalized routing entropy is {ENTROPY:.3f} "
        f"(1.0 = uniform over {CFG['E']}, 0.5 = uniform over the chosen {CFG['k']}); "
        f"mean top-{CFG['k']} mass is {TOP8:.3f}.",
        "",
        "![expert utilization](eval/graphs/g02_expert_utilization.png)",
        "",
        "![routing entropy](eval/graphs/g03_routing_entropy.png)",
        "",
        "![routing heatmap](eval/graphs/g04_routing_heatmap.png)",
        "",
        "## 4. Does the load-balancing loss matter?",
        "",
        f"At step {AB['steps']:,}, with LB the model reaches CE {CE_750:.4f} and a maximum "
        f"share of {fmt_pct(MAIN750_MAX)} ({MAIN750_RATIO:.2f}x uniform). Without LB it "
        f"reaches CE {NOAUX_CE:.4f} and a maximum share of {fmt_pct(NOAUX_MAX)} "
        f"({NOAUX_RATIO:.2f}x uniform), with {NOAUX_DEAD} dead experts versus "
        f"{MAIN750_DEAD}.",
        "",
        "![aux ablation](eval/graphs/g05_aux_ablation.png)",
        "",
        "## 5. Parameter budget",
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
        "## 6. Samples",
        "",
        "Same prompt and seed across the four checkpoints (temperature 0.8):",
        "",
    ]
    for s in SAMPLES["progression"]:
        lines += [f"**step {s['step']:,}**", "", "```text", s["text"], "```", ""]
    lines += ["Final checkpoint, four decoding settings:", ""]
    for s in SAMPLES["final"]:
        lines += [f"**{s['label']}**", "", "```text", s["text"], "```", ""]
    lines += [
        "The corpus is five sentences repeated four times, so by 1,500 steps the model "
        "reproduces it. That is expected and not a language-model quality claim.",
        "",
        "## 7. Checks",
        "",
        f"{sum(c['pass'] for c in CHECKS)}/{len(CHECKS)} implementation checks passed:",
        "",
    ]
    for c in CHECKS:
        mark = "PASS" if c["pass"] else "FAIL"
        lines.append(f"- **{mark}** {c['name']}: {c['observed']}")
    lines += [
        "",
        "## 8. Where everything is",
        "",
        "```text",
        "eval/metrics.json          all numbers (source of truth)",
        "eval/graphs/g01..g06.png   six figures",
        "checkpoints/olmoe_final.pt final state_dict (main run)",
        "checkpoints/olmoe_noaux.pt final state_dict (no-LB ablation)",
        "make_results.py            train + evaluate + plot",
        "make_report.py             metrics.json -> RESULTS.html / RESULTS.md",
        "results_template.html      HTML template",
        "```",
        "",
        "## 9. What I do not claim",
        "",
        "- Not a reproduction of OLMoE-1B-7B: this is ~1/8,000th the parameter count, "
        "character-level, and trained for 1.5M tokens instead of 5T.",
        "- No downstream benchmarks and no held-out generalization: the corpus is repeated.",
        "- No expert-specialization or throughput/FLOPs analysis; parameter counts only.",
        "- The no-LB ablation is one seed at 750 steps, not a scaling study.",
        "",
    ]
    (BASE / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {BASE / 'RESULTS.md'}")


if __name__ == "__main__":
    render_html()
    render_md()


