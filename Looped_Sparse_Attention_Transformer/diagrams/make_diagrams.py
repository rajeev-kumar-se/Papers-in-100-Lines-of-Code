import os

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = os.path.dirname(os.path.abspath(__file__))
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)


def box(ax, x, y, w, h, text, face, fs=10, weight="normal"):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.02,rounding_size=0.12",
            linewidth=1.5,
            edgecolor="#37474F",
            facecolor=face,
        )
    )
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        fontweight=weight,
        linespacing=1.3,
    )


def arrow(ax, p1, p2, color="#37474F", lw=1.6, rad=0.0):
    ax.add_patch(
        FancyArrowPatch(
            p1,
            p2,
            arrowstyle="-|>",
            mutation_scale=15,
            linewidth=lw,
            color=color,
            connectionstyle=f"arc3,rad={rad}",
            shrinkA=0,
            shrinkB=0,
        )
    )


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", path)


def architecture():
    fig, ax = plt.subplots(figsize=(11.5, 3.2))
    ax.set_xlim(0, 11.4)
    ax.set_ylim(0, 3.3)
    ax.axis("off")

    boxes = [
        (0.15, 1.0, 1.45, 1.1, "tokens\nx", "#E3F2FD"),
        (2.0, 1.0, 1.6, 1.1, "embedding\nE", "#E8F5E9"),
        (4.05, 1.0, 2.1, 1.1, "shared block\nattention + FFN", "#FFF3E0"),
        (6.65, 1.0, 1.45, 1.1, "RMSNorm", "#F3E5F5"),
        (8.55, 1.0, 1.85, 1.1, "LM head\nW_out", "#FFEBEE"),
    ]

    for x, y, w, h, label, color in boxes:
        box(ax, x, y, w, h, label, color)

    for i in range(len(boxes) - 1):
        x1 = boxes[i][0] + boxes[i][2]
        x2 = boxes[i + 1][0]
        y = boxes[i][1] + boxes[i][3] / 2
        arrow(ax, (x1 + 0.04, y), (x2 - 0.04, y))

    bx, by, bw, bh, _, _ = boxes[2]
    arrow(
        ax,
        (bx + bw * 0.82, by + bh + 0.02),
        (bx + bw * 0.18, by + bh + 0.02),
        color="#D84315",
        lw=1.8,
        rad=-0.45,
    )
    ax.text(
        bx + bw / 2,
        by + bh + 0.82,
        "repeat T times\n(shared weights)",
        ha="center",
        va="center",
        fontsize=9,
        color="#D84315",
        linespacing=1.3,
    )

    ax.text(
        11.0,
        1.55,
        "logits",
        ha="left",
        va="center",
        fontsize=9,
        color="#455A64",
    )
    arrow(ax, (10.44, 1.55), (10.82, 1.55))

    ax.text(
        5.4,
        0.28,
        "same block, more loops  ->  larger effective receptive field",
        ha="center",
        fontsize=9,
        style="italic",
        color="#455A64",
    )

    save(fig, "architecture.png")


def shared_block():
    fig, ax = plt.subplots(figsize=(7.6, 8.4))
    ax.set_xlim(0, 8)
    ax.set_ylim(-0.1, 8.6)
    ax.axis("off")

    cx, w, h = 3.55, 3.4, 0.72
    left = cx - w / 2
    add1_y, add2_y = 4.5, 1.5

    box(ax, left, 7.5, w, h, "input  x", "#E3F2FD")
    box(ax, left, 6.45, w, h, "RMSNorm", "#F3E5F5")
    box(ax, left, 5.35, w, h, "sliding-window attention\n(window W)", "#FFF3E0")
    box(ax, left, 3.45, w, h, "RMSNorm", "#F3E5F5")
    box(ax, left, 2.35, w, h, "SwiGLU FFN", "#E8F5E9")
    box(ax, left, 0.35, w, h, "output", "#E3F2FD")

    for y in (add1_y, add2_y):
        ax.add_patch(
            plt.Circle((cx, y), 0.22, facecolor="#ECEFF1", edgecolor="#37474F", linewidth=1.5)
        )
        ax.text(cx, y, "+", ha="center", va="center", fontsize=14, color="#37474F")

    arrow(ax, (cx, 7.5), (cx, 7.19))
    arrow(ax, (cx, 6.45), (cx, 6.09))
    arrow(ax, (cx, 5.35), (cx, 4.74))
    arrow(ax, (cx, 4.28), (cx, 4.19))
    arrow(ax, (cx, 3.45), (cx, 3.09))
    arrow(ax, (cx, 2.35), (cx, 1.74))
    arrow(ax, (cx, 1.28), (cx, 1.09))

    bus_x = 6.35
    ax.plot([left + w, bus_x], [7.86, 7.86], color="#546E7A", linewidth=1.5)
    ax.plot([bus_x, bus_x], [7.86, add2_y], color="#546E7A", linewidth=1.5)
    arrow(ax, (bus_x, add1_y), (cx + 0.24, add1_y), color="#546E7A")
    arrow(ax, (bus_x, add2_y), (cx + 0.24, add2_y), color="#546E7A")
    ax.plot([bus_x], [add1_y], marker="o", markersize=5, color="#546E7A")
    ax.plot([bus_x], [add2_y], marker="o", markersize=5, color="#546E7A")
    ax.text(
        bus_x + 0.22,
        (7.86 + add2_y) / 2,
        "residual stream",
        rotation=90,
        ha="left",
        va="center",
        fontsize=9,
        color="#546E7A",
    )

    ax.text(
        cx,
        8.35,
        "Inside the shared block (pre-norm residuals)",
        ha="center",
        fontsize=11,
        fontweight="bold",
        color="#263238",
    )

    save(fig, "shared_block.png")


def loop_unrolled():
    fig, ax = plt.subplots(figsize=(10.8, 2.9))
    ax.set_xlim(0, 10.8)
    ax.set_ylim(0, 2.9)
    ax.axis("off")

    xs = [1.45, 4.35, 7.25]
    w, h, y = 2.3, 1.1, 0.95

    for x in xs:
        box(ax, x, y, w, h, "Block\n(same weights)", "#FFF3E0")

    arrow(ax, (xs[0] + w, y + h / 2), (xs[1], y + h / 2))
    arrow(ax, (xs[1] + w, y + h / 2), (xs[2], y + h / 2))

    ax.text(xs[0] - 0.4, y + h / 2, "h(0)", ha="right", va="center", fontsize=10)
    ax.text(xs[2] + w + 0.55, y + h / 2, "h(T)", ha="left", va="center", fontsize=10)

    ax.add_patch(
        FancyBboxPatch(
            (1.2, 0.55),
            8.7,
            1.85,
            boxstyle="round,pad=0.02,rounding_size=0.1",
            fill=False,
            linestyle="--",
            edgecolor="#D84315",
            linewidth=1.5,
        )
    )
    ax.text(
        5.55,
        0.28,
        "one block, applied T times (T = 3 shown)",
        ha="center",
        fontsize=9,
        style="italic",
        color="#D84315",
    )

    save(fig, "looped_recurrence.png")


def masks():
    n = 24
    rows = np.arange(n)[:, None]
    cols = np.arange(n)[None, :]
    masks = {
        "full": np.ones((n, n)),
        "causal": (rows >= cols).astype(float),
        "sliding-window (W=8)": ((rows >= cols) & (rows - cols < 8)).astype(float),
    }

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, (name, m) in zip(axes, masks.items()):
        ax.imshow(m, cmap="Blues", origin="upper", vmin=0, vmax=1)
        ax.set_title(name)
        ax.set_xlabel("key position j")
        ax.set_ylabel("query position i")
        ax.grid(False)
    fig.suptitle("Allowed attention positions (blue = visible)", y=1.03)
    fig.tight_layout()

    save(fig, "attention_masks.png")


def receptive_field():
    n, W = 24, 8
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.set_xlim(0, n + 2.6)
    ax.set_ylim(0, 4)
    ax.axis("off")

    for i, T in enumerate(range(1, 5)):
        lo = max(0, (n - 1) - T * W + 1)
        ax.broken_barh([(0, lo)], (i, 0.7), facecolors="#ECEFF1")
        ax.broken_barh([(lo, n - lo)], (i, 0.7), facecolors="#1E88E5", alpha=0.9)
        ax.text(n + 0.4, i + 0.35, f"T={T}", va="center", fontsize=9)

    ax.set_xlabel("token position (last token = 23)")
    ax.set_title("Tokens visible at the last position (W = 8)")
    ax.text(
        n / 2,
        -0.45,
        "more loops  ->  longer blue bar  ->  larger receptive field",
        ha="center",
        fontsize=9,
        style="italic",
        color="#455A64",
    )

    save(fig, "receptive_field.png")


architecture()
shared_block()
loop_unrolled()
masks()
receptive_field()
