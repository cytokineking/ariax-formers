#!/usr/bin/env python3
# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Generate publication-grade benchmark charts for README.md and docs/.

Usage:
    MPLBACKEND=Agg python docs/assets/generate_charts.py
    # or via uv without modifying the project environment:
    MPLBACKEND=Agg uv run --no-project --with matplotlib python docs/assets/generate_charts.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(__file__).resolve().parent

# GitHub-friendly dark-slate editorial palette (crisp on both light and dark modes).
BG = "#0D1117"
PANEL_BG = "#131923"
GRID = "#263040"
BORDER = "#30363D"
TEXT = "#E6EDF3"
MUTED = "#94A3B8"
SUBTLE = "#64748B"

CYAN = "#38BDF8"
EMERALD = "#34D399"
CORAL = "#FB923C"
VIOLET = "#A78BFA"
SLATE = "#64748B"
ROSE = "#F87171"


def _fmt_1dp(val: float) -> str:
    """Half-up 1-decimal formatter avoiding Python banker's rounding surprises."""
    rounded = int(val * 10.0 + 0.5) / 10.0
    return f"{rounded:.1f}×"


def _apply_rc() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial", "sans-serif"],
            "axes.edgecolor": BORDER,
            "axes.linewidth": 0.9,
            "xtick.color": MUTED,
            "ytick.color": TEXT,
            "text.color": TEXT,
            "figure.facecolor": BG,
            "axes.facecolor": PANEL_BG,
            "savefig.facecolor": BG,
            "savefig.edgecolor": BG,
        }
    )


def generate_speedups_overview() -> Path:
    """Two-panel figure: live speedups (top) + FP32 error reduction vs stock BF16 (bottom)."""
    groups = [
        (
            "Structure Prediction & Trunks (NVIDIA CUDA)",
            CYAN,
            [
                ("Pairformer F  (H100 sm_90a, C=128)", 13.11, "trunk · 1.20 ms · exact BF16"),
                ("OpenFold3 48-blk Pairformer  (RTX PRO 6000, L=384)", 9.45, "trunk · 772.8 → 81.7 ms"),
                ("Boltz-2 64-blk Pairformer  (RTX PRO 6000, L=384)", 8.46, "trunk · 921.5 → 109.0 ms"),
                ("AF2 Monomer End-to-End  (RTX 5090, L=457)", 6.61, "fold · 0.41 Å Cα RMSD"),
                ("Protenix v2.0.0 Warm Fold  (RTX PRO 6000)", 3.91, "fold · 20.22 → 5.17 s"),
                ("HF ESMFold End-to-End  (Blackwell)", 3.26, "fold · 0.01–0.08 Å RMSD"),
            ],
        ),
        (
            "Differentiable Design & Gradients F+B (NVIDIA CUDA)",
            EMERALD,
            [
                ("BindCraft2 End-to-End F+B  (RTX 5090, L=195)", 26.39, "loop · 2,462 → 93.3 ms"),
                ("AtomWindowAttn F+B  (RTX 5090, frozen-wt)", 23.76, "op · all-atom local window"),
                ("Flash-IPA nopair F+B  (H100 sm_90a, N=256)", 22.15, "op · exact FP32 · det=0.0"),
                ("JAX Binder-Design Loop F+B  (RTX 5090, L=457)", 12.18, "loop · 6,408 → 526 ms"),
                ("DiffusionTransformer F+B  (H100 sm_90a)", 7.72, "trunk · native autograd"),
                ("Sparse Edge-Attention F+B  (RTX 5090)", 6.84, "op · 10.3× forward"),
                ("ESMC-600M F+B  (RTX PRO 6000, L=339)", 3.95, "PLM · 31.3 → 7.9 ms"),
            ],
        ),
        (
            "Sequence Design & Protein Language Models (NVIDIA CUDA)",
            CORAL,
            [
                ("ProteinMPNN / SolubleMPNN  (PyTorch, RTX 5090)", 8.40, "loop · 29.5 ms · 1.0000 tok"),
                ("ESM3 48-Layer Stack F  (RTX 5090, L=339)", 3.37, "PLM · 15.8 → 4.7 ms"),
            ],
        ),
        (
            "Multi-Accelerator: Apple Silicon & Cloud TPU",
            VIOLET,
            [
                ("Apple M5 Max — TriAttn F  (JAX Metal, L=384)", 27.10, "op · 24.2 → 0.89 ms"),
                ("Apple M5 Max — TriAttn F+B  (JAX Metal, L=384)", 9.97, "op · 49.2 → 4.93 ms"),
                ("Cloud TPU v6e-1 — AF3 48-blk Pairformer F+B", 4.05, "trunk · L=640 · 2.94× L=1024"),
            ],
        ),
    ]

    y_positions: list[float] = []
    labels: list[str] = []
    values: list[float] = []
    notes: list[str] = []
    colors: list[str] = []
    group_headers: list[tuple[float, str, str]] = []

    cursor = 0.0
    for g_idx, (g_title, g_color, items) in enumerate(groups):
        if g_idx > 0:
            cursor += 0.62
        group_headers.append((cursor, g_title, g_color))
        cursor += 0.72
        for lbl, val, note in items:
            y_positions.append(cursor)
            labels.append(lbl)
            values.append(val)
            notes.append(note)
            colors.append(g_color)
            cursor += 0.86

    fig, (ax, ax_acc) = plt.subplots(
        2,
        1,
        figsize=(13.0, 12.6),
        dpi=240,
        gridspec_kw={"height_ratios": [2.25, 1.0], "hspace": 0.27},
    )
    fig.patch.set_facecolor(BG)

    # ------------------------------------------------------------------
    # TOP PANEL: Speedups across folding, design, sequence, accelerators
    # ------------------------------------------------------------------
    ax.set_facecolor(PANEL_BG)
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, linestyle="--", linewidth=0.7, color=GRID, alpha=0.85)
    ax.yaxis.grid(False)
    ax.axvline(1.0, color=SUBTLE, linestyle=":", linewidth=1.1, alpha=0.85, zorder=2)

    bar_h = 0.56
    for y, val, col, note in zip(y_positions, values, colors, notes):
        ax.barh(y, val, height=bar_h, color=col, alpha=0.92, edgecolor="none", zorder=3)
        val_txt = _fmt_1dp(val)
        ax.text(
            val + 0.42,
            y,
            val_txt,
            va="center",
            ha="left",
            fontsize=9.3,
            fontweight="bold",
            color=TEXT,
            zorder=4,
        )
        val_width = 2.95 if len(val_txt) >= 5 else 2.30
        ax.text(
            val + 0.42 + val_width,
            y,
            f"({note})",
            va="center",
            ha="left",
            fontsize=8.0,
            color=MUTED,
            zorder=4,
        )

    for idx, (hy, g_title, g_color) in enumerate(group_headers):
        if idx > 0:
            ax.axhline(hy - 0.36, color=BORDER, linewidth=0.8, alpha=0.85, zorder=1)
        ax.text(
            0.35,
            hy + 0.04,
            g_title.upper(),
            va="center",
            ha="left",
            fontsize=8.3,
            fontweight="bold",
            color=g_color,
            zorder=5,
        )

    # Dedicated capacity callout in the open right region (OOM has no finite speedup ratio).
    cap_text = (
        "CAPACITY UNBLOCKED (no finite speedup ratio)\n"
        "• Boltz-2 64×C128 L=384 F+B (RTX PRO 6000):\n"
        "   703 ms / 6.43 GiB auto tape (5.20 GiB min)\n"
        "   vs. Stock BF16 OOM at 92.95 / 95.03 GiB\n"
        "• TPU v6e-1 AF3 48-blk L=1024 F+B:\n"
        "   6.57 s / 21.31 GiB est. HBM vs.\n"
        "   19.29 s / 40.82 GiB ckpt XLA (unckpt OOM)"
    )
    ax.text(
        0.985,
        0.815,
        cap_text,
        transform=ax.transAxes,
        va="center",
        ha="right",
        fontsize=7.35,
        color=TEXT,
        linespacing=1.34,
        bbox=dict(
            boxstyle="round,pad=0.48",
            facecolor="#0D1420",
            edgecolor=CYAN,
            linewidth=1.0,
            alpha=0.97,
        ),
        zorder=6,
    )

    ax.set_yticks(y_positions)
    ax.set_yticklabels(labels, fontsize=9.0, color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 44.0)
    ax.set_ylim(cursor + 0.40, -0.55)
    ax.set_xticks([0, 5, 10, 15, 20, 25, 30])
    ax.set_xticklabels(["0×", "5×", "10×", "15×", "20×", "25×", "30×"], fontsize=9.0, color=MUTED)
    ax.set_xlabel("Speedup over unmodified PyTorch / JAX baseline (higher is better)", fontsize=9.4, color=MUTED, labelpad=7)

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color(BORDER)
    ax.spines["bottom"].set_color(BORDER)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.tick_params(axis="x", colors=MUTED)

    # ------------------------------------------------------------------
    # BOTTOM PANEL: Closer to IEEE-FP32 than stock BF16 across 3 platforms
    # ------------------------------------------------------------------
    ax_acc.set_facecolor(PANEL_BG)
    ax_acc.set_axisbelow(True)
    ax_acc.xaxis.grid(True, linestyle="--", linewidth=0.7, color=GRID, alpha=0.85)
    ax_acc.yaxis.grid(False)

    acc_items = [
        ("AF2/BC2 L=192–768 max spike (TurboCraft2 v2.0.0, n=15 d0)", 4.913 / 40.671 * 100.0, EMERALD, "8.28× lower  (40.67 → 4.91 · 10/15 wins)"),
        ("ESM2-3B L=339 F+B dX (RTX PRO 6000, +1.37× faster)", 0.282496 / 1.187613 * 100.0, CYAN, "4.20× lower  (1.188 → 0.282)"),
        ("ESM2-3B L=384 downstr. dX (RTX PRO 6000, 35/36 VJP)", 0.131034 / 0.370022 * 100.0, CYAN, "2.82× lower  (0.370 → 0.131)"),
        ("ESM2-3B L=384 mean_loss dX (RTX PRO 6000, 35/36 VJP)", 0.170337 / 0.432095 * 100.0, CYAN, "2.54× lower  (0.432 → 0.170)"),
        ("TriAttn start L=256 F (M5 Max JAX Metal, +8.68× faster)", 0.00307654 / 0.00446222 * 100.0, VIOLET, "1.45× lower  (0.00446 → 0.00308 · 12/12 ops)"),
        ("Boltz-2 64×C128 L=384 pair z (RTX PRO 6000, 3 windows)", 0.494739 / 0.542532 * 100.0, CYAN, "1.10× lower  (0.543 → 0.495)"),
        ("SwiGLU L=640 F+B dX (TPU v6e-1 Pallas, +4.05× faster)", 0.00278260 / 0.00293817 * 100.0, CORAL, "1.06× lower  (0.00294 → 0.00278 · 4/4 lengths)"),
    ]
    ya = np.arange(len(acc_items))
    pcts = [p for _, p, _, _ in acc_items]
    acols = [c for _, _, c, _ in acc_items]

    ax_acc.axvline(100.0, color=ROSE, linestyle="--", linewidth=1.4, alpha=0.92, zorder=2)
    ax_acc.text(100.8, -0.58, "Stock BF16 = 100% error", fontsize=8.0, fontweight="bold", color=ROSE, va="center", ha="left")

    for y, pct, col, (_, _, _, note) in zip(ya, pcts, acols, acc_items):
        ax_acc.barh(y, pct, height=0.58, color=col, alpha=0.92, edgecolor="none", zorder=3)
        ax_acc.text(
            pct + 1.6,
            y,
            f"{pct:.0f}%   ({note})",
            va="center",
            ha="left",
            fontsize=8.0,
            color=TEXT,
            bbox=dict(boxstyle="square,pad=0.14", facecolor=PANEL_BG, edgecolor="none", alpha=0.90),
            zorder=4,
        )

    ax_acc.set_yticks(ya)
    ax_acc.set_yticklabels([lbl for lbl, _, _, _ in acc_items], fontsize=8.7, color=TEXT)
    ax_acc.invert_yaxis()
    ax_acc.set_xlim(0.0, 172.0)
    ax_acc.set_xticks([0, 25, 50, 75, 100])
    ax_acc.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=9.0, color=MUTED)
    ax_acc.set_xlabel("Relative L2 error vs. IEEE-FP32 as % of Stock BF16 error (lower is better)", fontsize=9.4, color=MUTED, labelpad=7)
    ax_acc.set_title(
        "Faster AND Closer to IEEE-FP32 Than Stock BF16 (CUDA · Metal · TPU)",
        fontsize=10.3,
        fontweight="bold",
        color=TEXT,
        loc="left",
        pad=11,
    )

    for spine in ("top", "right"):
        ax_acc.spines[spine].set_visible(False)
    ax_acc.spines["left"].set_color(BORDER)
    ax_acc.spines["bottom"].set_color(BORDER)
    ax_acc.tick_params(axis="y", length=0, pad=8)
    ax_acc.tick_params(axis="x", colors=MUTED)

    fig.text(
        0.028,
        0.966,
        "ariax-formers — Live Speedups & IEEE-FP32 Numerical Fidelity Across 3 Accelerators",
        fontsize=14.0,
        fontweight="bold",
        color=TEXT,
    )
    fig.text(
        0.028,
        0.942,
        "v1.0.0 live-silicon benchmark series · default exact BF16 → FP32 accumulation & IEEE-FP32 3D geometry (dropout-on d1 mixed; numerical fidelity only)",
        fontsize=9.1,
        color=MUTED,
    )
    fig.text(
        0.028,
        0.015,
        "Beyond 30× speedup scale (live-certified): Apple M5 Max native MPS MPNN 90.8×  ·  JAX XLA FFI MPNN 65–156×  ·  A100 AtomWindowAttn 54.1×",
        fontsize=8.2,
        color=MUTED,
    )

    fig.subplots_adjust(left=0.370, right=0.975, top=0.916, bottom=0.075)

    out_path = OUT_DIR / "speedups_overview.png"
    fig.savefig(out_path, dpi=240)
    plt.close(fig)
    return out_path


def generate_protein_hunter_campaign() -> Path:
    """Two-panel Protein-Hunter RTX 5090 campaign & A100 Boltz-2 vs. stock PyTorch bakeoff."""
    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(13.8, 6.5),
        dpi=240,
        gridspec_kw={"width_ratios": [1.10, 1.0], "wspace": 0.27},
    )
    fig.patch.set_facecolor(BG)

    # ------------------------------------------------------------------
    # LEFT PANEL: RTX 5090 10x8 Design Loop (excl. startup)
    # ------------------------------------------------------------------
    ax1.set_facecolor(PANEL_BG)
    ax1.set_axisbelow(True)
    ax1.xaxis.grid(True, linestyle="--", linewidth=0.7, color=GRID, alpha=0.85)
    ax1.yaxis.grid(False)

    left_labels = [
        "Stock Protein-Hunter\n(proj. from 2×4 · FP32)",
        "ProteinHunters-CUDA\n--exact (~6.7 MB C++/CUDA)",
        "ariax-formers\n(+84 LOC Python · exact BF16)",
    ]
    left_times = [739.0, 182.7, 174.5]
    left_vrams = ["6.0 GiB VRAM", "5.4 GiB VRAM", "4.0 GiB (-25% VRAM)"]
    left_colors = [SLATE, CORAL, CYAN]
    y1 = np.array([0.0, 1.0, 2.0])

    bars1 = ax1.barh(y1, left_times, height=0.52, color=left_colors, alpha=0.92, zorder=3)
    # Mark projected Stock bar distinctly with dashed edge + subtle hatch.
    bars1[0].set_hatch("///")
    bars1[0].set_edgecolor("#CBD5E1")
    bars1[0].set_linewidth(1.1)

    for bar, t_sec, vram_lbl, is_afm in zip(bars1, left_times, left_vrams, [False, False, True]):
        y_mid = bar.get_y() + bar.get_height() / 2.0
        if t_sec > 600:
            ax1.text(
                t_sec - 16,
                y_mid,
                f"~{t_sec:.0f} s (projected)  ·  {vram_lbl}",
                va="center",
                ha="right",
                fontsize=8.9,
                fontweight="bold",
                color="#F8FAFC",
                bbox=dict(boxstyle="round,pad=0.22", facecolor=SLATE, edgecolor="none", alpha=0.88),
                zorder=4,
            )
        else:
            ax1.text(
                t_sec + 18,
                y_mid,
                f"{t_sec:.1f} s   |   {vram_lbl}",
                va="center",
                ha="left",
                fontsize=9.1,
                fontweight="bold" if is_afm else "normal",
                color=CYAN if is_afm else TEXT,
                zorder=4,
            )

    ax1.set_yticks(y1)
    ax1.set_yticklabels(left_labels, fontsize=9.0, color=TEXT)
    ax1.set_xlim(0, 825)
    ax1.set_ylim(3.95, -0.58)
    ax1.set_xlabel("Campaign Design Loop Time in Seconds, excl. startup (lower is better)", fontsize=9.0, color=MUTED, labelpad=7)
    ax1.set_title(
        "RTX 5090 — 10×8 Campaign (90 Folds + 80 MPNN, excl. startup)",
        fontsize=10.5,
        fontweight="bold",
        color=TEXT,
        loc="left",
        pad=11,
    )

    callout_text = (
        "Same-code +84 LOC Python ablation (2×4, Arm 3-Exact vs. NoAFM):\n"
        "• 2.40× faster loop (47.67 → 19.84 s) · 4.96× MPNN (245.7 → 49.5 ms)\n"
        "• 1.99 s/cycle · 0 declines · 0.0618 Å Cα RMSD · 1.0000 token agree\n"
        "• Startup caveat (single 90-fold run): ~13.5 s Py vs. 1.37 s C++ (~188 vs. 184 s)"
    )
    ax1.text(
        0.025,
        0.035,
        callout_text,
        transform=ax1.transAxes,
        va="bottom",
        ha="left",
        fontsize=7.65,
        color=TEXT,
        linespacing=1.42,
        bbox=dict(
            boxstyle="round,pad=0.52",
            facecolor="#0D1420",
            edgecolor=CYAN,
            linewidth=1.0,
            alpha=0.96,
        ),
        zorder=5,
    )

    for spine in ("top", "right"):
        ax1.spines[spine].set_visible(False)
    ax1.spines["left"].set_color(BORDER)
    ax1.spines["bottom"].set_color(BORDER)
    ax1.tick_params(axis="y", length=0, pad=8)

    # ------------------------------------------------------------------
    # RIGHT PANEL: A100 80 GB Boltz-2 64-Block Pairformer vs. Stock PyTorch
    # ------------------------------------------------------------------
    ax2.set_facecolor(PANEL_BG)
    ax2.set_axisbelow(True)
    ax2.yaxis.grid(True, linestyle="--", linewidth=0.7, color=GRID, alpha=0.85)
    ax2.xaxis.grid(False)

    categories = ["Forward (F)", "Differentiable (F+B)"]
    x = np.array([0.0, 1.20])
    w = 0.29

    stock_ms = [477.4, 1111.2]
    afm_ms = [109.7, 502.9]

    b_stock = ax2.bar(x - w / 2.0, stock_ms, width=w, color=SLATE, alpha=0.92, zorder=3)
    b_afm = ax2.bar(x + w / 2.0, afm_ms, width=w, color=EMERALD, alpha=0.94, zorder=3)

    for bar, val in zip(b_stock, stock_ms):
        lbl = f"{val:,.1f} ms\n(58.0 GiB)" if val > 1000 else f"{val:,.1f} ms"
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 26,
            lbl,
            ha="center",
            va="bottom",
            fontsize=8.4,
            color=MUTED,
            linespacing=1.18,
            zorder=4,
        )

    for bar, val, mult in zip(b_afm, afm_ms, ["4.35×\nfaster", "2.21×\n5.45 GiB"]):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 26,
            f"{val:.1f} ms\n{mult}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            color=EMERALD,
            fontweight="bold",
            linespacing=1.18,
            zorder=4,
        )

    legend_handles = [
        mpatches.Patch(color=SLATE, label="Stock PyTorch BF16 (OOMs L=286)"),
        mpatches.Patch(color=EMERALD, label="ariax-formers (Python autograd · det=0.0)"),
    ]
    ax2.legend(
        handles=legend_handles,
        loc="upper left",
        bbox_to_anchor=(0.015, 0.985),
        frameon=True,
        facecolor="#0D1420",
        edgecolor=BORDER,
        fontsize=7.8,
        labelcolor=TEXT,
    )

    vram_note = (
        "vs. Stock PyTorch (A100, zero FP8):\n"
        "• 4.35× F (477.4 → 109.7 ms)\n"
        "• 2.21× F+B (1,111.2 → 502.9 ms)\n"
        "• 10.6–20.6× less VRAM (5.45 / 2.82\n"
        "  vs. 58.0 GiB) · diff 2.57→2.26 s"
    )
    ax2.text(
        0.022,
        0.800,
        vram_note,
        transform=ax2.transAxes,
        va="top",
        ha="left",
        fontsize=7.45,
        color=TEXT,
        linespacing=1.36,
        bbox=dict(
            boxstyle="round,pad=0.45",
            facecolor="#0D1420",
            edgecolor=EMERALD,
            linewidth=1.0,
            alpha=0.96,
        ),
        zorder=5,
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(categories, fontsize=9.8, fontweight="bold", color=TEXT)
    ax2.set_xlim(-0.52, 1.72)
    ax2.set_ylim(0, 1380)
    ax2.set_ylabel("Latency in Milliseconds (lower is better)", fontsize=9.2, color=MUTED, labelpad=6)
    ax2.set_title(
        "A100 80 GB — Boltz-2 Pairformer (64×C128, L=234)",
        fontsize=10.3,
        fontweight="bold",
        color=TEXT,
        loc="left",
        pad=11,
    )

    for spine in ("top", "right"):
        ax2.spines[spine].set_visible(False)
    ax2.spines["left"].set_color(BORDER)
    ax2.spines["bottom"].set_color(BORDER)

    fig.text(
        0.022,
        0.946,
        "Stay in Python: Protein-Hunter Campaign & A100 Boltz-2 Stock Bakeoff",
        fontsize=13.8,
        fontweight="bold",
        color=TEXT,
    )
    fig.text(
        0.022,
        0.903,
        "Unmodified PyTorch autograd, custom biophysical losses, and arbitrary checkpoints — zero C++ forks (v0.1.0 / v1.0.0 series)",
        fontsize=9.3,
        color=MUTED,
    )

    fig.subplots_adjust(left=0.180, right=0.975, top=0.822, bottom=0.125)

    out_path = OUT_DIR / "protein_hunter_campaign.png"
    fig.savefig(out_path, dpi=240)
    plt.close(fig)
    return out_path


def main() -> None:
    _apply_rc()
    p1 = generate_speedups_overview()
    p2 = generate_protein_hunter_campaign()
    print(f"Generated: {p1}")
    print(f"Generated: {p2}")


if __name__ == "__main__":
    main()
