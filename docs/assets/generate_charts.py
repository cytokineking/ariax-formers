#!/usr/bin/env python3
# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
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
    """Horizontal grouped bar chart of measured headline speedups on live silicon."""
    groups = [
        (
            "Structure Prediction & Trunks (NVIDIA CUDA)",
            CYAN,
            [
                ("Pairformer F  (H100 sm_90a, C=128)", 13.11, "1.20 ms · exact BF16"),
                ("OpenFold3 48-blk Pairformer  (RTX 5090, L=384)", 9.45, "772.8 → 81.7 ms"),
                ("Boltz-2 64-blk Pairformer  (RTX 5090, L=384)", 8.46, "921.5 → 109.0 ms"),
                ("AF2 Monomer End-to-End  (RTX 5090, L=457)", 6.61, "0.41 Å Cα RMSD"),
                ("Protenix v2.0.0 Warm Fold  (Blackwell)", 3.91, "20.22 → 5.17 s"),
                ("HF ESMFold End-to-End  (Blackwell)", 3.26, "0.01–0.08 Å RMSD"),
            ],
        ),
        (
            "Differentiable Design & Gradients F+B (NVIDIA CUDA)",
            EMERALD,
            [
                ("BindCraft2 End-to-End F+B  (RTX 5090, L=195)", 26.39, "2,462 → 93.3 ms"),
                ("AtomWindowAttn F+B  (RTX 5090, frozen)", 23.76, "all-atom local window"),
                ("Flash-IPA nopair F+B  (H100 sm_90a, N=256)", 22.15, "exact FP32 · det = 0.0"),
                ("JAX Binder-Design Loop F+B  (RTX 5090, L=457)", 12.18, "6,408 → 526 ms"),
                ("DiffusionTransformer F+B  (H100 sm_90a)", 7.72, "native autograd"),
                ("Sparse Edge-Attention F+B  (RTX 5090)", 6.84, "10.3× forward"),
                ("ESMC-600M F+B  (RTX 5090, L=339)", 3.95, "31.3 → 7.9 ms"),
            ],
        ),
        (
            "Sequence Design & Protein Language Models (NVIDIA CUDA)",
            CORAL,
            [
                ("ProteinMPNN / SolubleMPNN  (PyTorch, RTX 5090)", 8.40, "29.5 ms · 1.0000 tok"),
                ("ESM3 48-Layer Stack F  (RTX 5090, L=339)", 3.37, "15.8 → 4.7 ms"),
            ],
        ),
        (
            "Multi-Accelerator: Apple Silicon & Cloud TPU",
            VIOLET,
            [
                ("Apple M5 Max — TriAttn F  (JAX Metal, L=384)", 27.10, "24.2 → 0.89 ms"),
                ("Apple M5 Max — TriAttn F+B  (JAX Metal, L=384)", 9.97, "49.2 → 4.93 ms"),
                ("Cloud TPU v6e-1 — AF3 48-blk Pairformer F+B", 4.05, "L=640 · fits L=1024 in 32 GiB"),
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
            cursor += 0.65
        group_headers.append((cursor, g_title, g_color))
        cursor += 0.72
        for lbl, val, note in items:
            y_positions.append(cursor)
            labels.append(lbl)
            values.append(val)
            notes.append(note)
            colors.append(g_color)
            cursor += 0.88

    fig, ax = plt.subplots(figsize=(12.4, 9.4), dpi=240)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL_BG)

    ax.set_axisbelow(True)
    ax.xaxis.grid(True, linestyle="--", linewidth=0.7, color=GRID, alpha=0.85)
    ax.yaxis.grid(False)
    ax.axvline(1.0, color=SUBTLE, linestyle=":", linewidth=1.1, alpha=0.85, zorder=2)

    bar_h = 0.58
    for y, val, col, note in zip(y_positions, values, colors, notes):
        ax.barh(y, val, height=bar_h, color=col, alpha=0.92, edgecolor="none", zorder=3)
        val_txt = _fmt_1dp(val)
        ax.text(
            val + 0.45,
            y,
            val_txt,
            va="center",
            ha="left",
            fontsize=9.6,
            fontweight="bold",
            color=TEXT,
            zorder=4,
        )
        # Offset note based on formatted string length so "10.0×" never crowds its note.
        val_width = 2.85 if len(val_txt) >= 5 else 2.25
        ax.text(
            val + 0.45 + val_width,
            y,
            f"({note})",
            va="center",
            ha="left",
            fontsize=8.3,
            color=MUTED,
            zorder=4,
        )

    for idx, (hy, g_title, g_color) in enumerate(group_headers):
        if idx > 0:
            ax.axhline(hy - 0.38, color=BORDER, linewidth=0.8, alpha=0.85, zorder=1)
        ax.text(
            0.35,
            hy + 0.04,
            g_title.upper(),
            va="center",
            ha="left",
            fontsize=8.6,
            fontweight="bold",
            color=g_color,
            zorder=5,
        )

    ax.set_yticks(y_positions)
    ax.set_yticklabels(labels, fontsize=9.3, color=TEXT)
    ax.invert_yaxis()

    ax.set_xlim(0.0, 40.5)
    ax.set_ylim(cursor + 0.35, -0.55)
    ax.set_xticks([0, 5, 10, 15, 20, 25, 30])
    ax.set_xticklabels(["0×", "5×", "10×", "15×", "20×", "25×", "30×"], fontsize=9.2, color=MUTED)
    ax.set_xlabel("Speedup over unmodified PyTorch / JAX baseline (higher is better)", fontsize=9.8, color=MUTED, labelpad=8)

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color(BORDER)
    ax.spines["bottom"].set_color(BORDER)
    ax.tick_params(axis="y", length=0, pad=9)
    ax.tick_params(axis="x", colors=MUTED)

    fig.text(
        0.032,
        0.956,
        "ariax-formers — Live Speedups Across Folding, Design (F+B), Sequence & Accelerators",
        fontsize=13.8,
        fontweight="bold",
        color=TEXT,
    )
    fig.text(
        0.032,
        0.925,
        "Measured on live NVIDIA Blackwell/Hopper, Apple M5 Max, and Cloud TPU v6e-1 using exact BF16 → FP32 accumulation (default)",
        fontsize=9.5,
        color=MUTED,
    )
    fig.text(
        0.032,
        0.020,
        "Also live-certified (beyond 30× scale): Apple M5 Max native MPS MPNN 90.8×  ·  JAX XLA FFI MPNN 65–156×  ·  A100 AtomWindowAttn 54.1×  ·  Boltz-2 L=384 F+B unblocked (stock OOMs 96 GB)",
        fontsize=8.2,
        color=MUTED,
    )

    fig.subplots_adjust(left=0.355, right=0.975, top=0.893, bottom=0.102)

    out_path = OUT_DIR / "speedups_overview.png"
    fig.savefig(out_path, dpi=240)
    plt.close(fig)
    return out_path


def generate_protein_hunter_campaign() -> Path:
    """Two-panel Protein-Hunter RTX 5090 campaign & A100 Boltz-2 Pairformer bakeoff."""
    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(13.8, 6.4),
        dpi=240,
        gridspec_kw={"width_ratios": [1.08, 1.0], "wspace": 0.27},
    )
    fig.patch.set_facecolor(BG)

    # ------------------------------------------------------------------
    # LEFT PANEL: RTX 5090 10x8 Campaign (90 Folds + 80 MPNN)
    # ------------------------------------------------------------------
    ax1.set_facecolor(PANEL_BG)
    ax1.set_axisbelow(True)
    ax1.xaxis.grid(True, linestyle="--", linewidth=0.7, color=GRID, alpha=0.85)
    ax1.yaxis.grid(False)

    left_labels = [
        "Stock Protein-Hunter\n(0 LOC · FP32)",
        "ProteinHunters-CUDA\n--exact (~6.7 MB C++/CUDA)",
        "ariax-formers\n(+84 LOC Python · exact BF16)",
    ]
    left_times = [739.0, 182.7, 174.5]
    left_vrams = ["6.0 GiB VRAM", "5.4 GiB VRAM", "4.0 GiB (-25% VRAM)"]
    left_colors = [SLATE, CORAL, CYAN]
    y1 = np.array([0.0, 1.0, 2.0])

    bars1 = ax1.barh(y1, left_times, height=0.52, color=left_colors, alpha=0.93, zorder=3)
    for bar, t_sec, vram_lbl, is_afm in zip(bars1, left_times, left_vrams, [False, False, True]):
        y_mid = bar.get_y() + bar.get_height() / 2.0
        if t_sec > 600:
            ax1.text(
                t_sec - 16,
                y_mid,
                f"~{t_sec:.0f} s  ·  {vram_lbl}",
                va="center",
                ha="right",
                fontsize=9.3,
                fontweight="bold",
                color="#F8FAFC",
                zorder=4,
            )
        else:
            ax1.text(
                t_sec + 18,
                y_mid,
                f"{t_sec:.1f} s   |   {vram_lbl}",
                va="center",
                ha="left",
                fontsize=9.3,
                fontweight="bold" if is_afm else "normal",
                color=CYAN if is_afm else TEXT,
                zorder=4,
            )

    ax1.set_yticks(y1)
    ax1.set_yticklabels(left_labels, fontsize=9.1, color=TEXT)
    ax1.set_xlim(0, 815)
    # Extra space below y=2.0 dedicated cleanly to the callout box (zero overlap).
    ax1.set_ylim(3.75, -0.58)
    ax1.set_xlabel("Campaign Design Loop Time in Seconds (lower is better)", fontsize=9.2, color=MUTED, labelpad=7)
    ax1.set_title(
        "RTX 5090 — 10×8 Campaign (90 Folds + 80 MPNN)",
        fontsize=10.8,
        fontweight="bold",
        color=TEXT,
        loc="left",
        pad=11,
    )

    callout_text = (
        "+84 LOC Python vs. ~6.7 MB C++/CUDA\n"
        "• Beats --exact: 174.5 s vs. 182.7 s (-25% peak VRAM)\n"
        "• 1.99 s/cycle · 0 declines · 0.06 Å Cα RMSD\n"
        "• MPNN: 49.6 ms e2e (32.7 ms kernel) vs. 123.7 ms (2.5–3.8×)"
    )
    ax1.text(
        0.03,
        0.04,
        callout_text,
        transform=ax1.transAxes,
        va="bottom",
        ha="left",
        fontsize=8.2,
        color=TEXT,
        linespacing=1.45,
        bbox=dict(
            boxstyle="round,pad=0.58",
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
    # RIGHT PANEL: A100 80 GB Boltz-2 64-Block Pairformer (F and F+B)
    # ------------------------------------------------------------------
    ax2.set_facecolor(PANEL_BG)
    ax2.set_axisbelow(True)
    ax2.yaxis.grid(True, linestyle="--", linewidth=0.7, color=GRID, alpha=0.85)
    ax2.xaxis.grid(False)

    categories = ["Forward (F)", "Differentiable (F+B)"]
    x = np.array([0.0, 1.15])
    w = 0.27

    stock_ms = [477.4, 1111.2]
    cuda_ms = [199.0, 673.0]
    afm_ms = [109.7, 502.9]

    b_stock = ax2.bar(x - w, stock_ms, width=w, color=SLATE, alpha=0.92, zorder=3)
    b_cuda = ax2.bar(x, cuda_ms, width=w, color=CORAL, alpha=0.92, zorder=3)
    b_afm = ax2.bar(x + w, afm_ms, width=w, color=EMERALD, alpha=0.94, zorder=3)

    # Crisp, compact single-column labels directly centered over each bar.
    for bar, val in zip(b_stock, stock_ms):
        lbl = f"{val:,.0f} ms\n(58 GiB)" if val > 1000 else f"{val:,.0f} ms"
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 24,
            lbl,
            ha="center",
            va="bottom",
            fontsize=8.3,
            color=MUTED,
            linespacing=1.18,
            zorder=4,
        )

    for bar, val in zip(b_cuda, cuda_ms):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 24,
            f"{val:,.0f} ms",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color=CORAL,
            fontweight="bold",
            zorder=4,
        )

    for bar, val, mult in zip(b_afm, afm_ms, ["1.81×", "1.34×"]):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 24,
            f"{val:.0f} ms\n({mult})",
            ha="center",
            va="bottom",
            fontsize=8.4,
            color=EMERALD,
            fontweight="bold",
            linespacing=1.18,
            zorder=4,
        )

    # Dedicated clean legend + VRAM highlight in the open upper-left space above Forward(F).
    legend_handles = [
        mpatches.Patch(color=SLATE, label="Stock PyTorch (OOMs L=286)"),
        mpatches.Patch(color=CORAL, label="Standalone C++/CUDA (PH-CUDA)"),
        mpatches.Patch(color=EMERALD, label="ariax-formers (Python autograd)"),
    ]
    ax2.legend(
        handles=legend_handles,
        loc="upper left",
        bbox_to_anchor=(0.015, 0.985),
        frameon=True,
        facecolor="#0D1420",
        edgecolor=BORDER,
        fontsize=8.0,
        labelcolor=TEXT,
    )

    vram_note = (
        "vs. Standalone C++/CUDA:\n"
        "• 1.81× faster Forward (109.7 vs 199 ms)\n"
        "• 1.34× faster F+B (502.9 vs 673 ms)\n"
        "• 10.6–20.6× less VRAM vs Stock\n"
        "  (5.45 / 2.82 GiB · zero FP8 · det=0.0)"
    )
    ax2.text(
        0.025,
        0.725,
        vram_note,
        transform=ax2.transAxes,
        va="top",
        ha="left",
        fontsize=7.9,
        color=TEXT,
        linespacing=1.38,
        bbox=dict(
            boxstyle="round,pad=0.50",
            facecolor="#0D1420",
            edgecolor=EMERALD,
            linewidth=1.0,
            alpha=0.96,
        ),
        zorder=5,
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(categories, fontsize=9.8, fontweight="bold", color=TEXT)
    ax2.set_xlim(-0.52, 1.65)
    ax2.set_ylim(0, 1340)
    ax2.set_ylabel("Latency in Milliseconds (lower is better)", fontsize=9.2, color=MUTED, labelpad=6)
    ax2.set_title(
        "A100 80 GB — Boltz-2 Pairformer (64×C128, L=234)",
        fontsize=10.8,
        fontweight="bold",
        color=TEXT,
        loc="left",
        pad=11,
    )

    for spine in ("top", "right"):
        ax2.spines[spine].set_visible(False)
    ax2.spines["left"].set_color(BORDER)
    ax2.spines["bottom"].set_color(BORDER)

    # Overall figure titles.
    fig.text(
        0.022,
        0.946,
        "Stay in Python, Beat C++/CUDA: Protein-Hunter Campaign & Boltz-2 Pairformer Bakeoff",
        fontsize=13.8,
        fontweight="bold",
        color=TEXT,
    )
    fig.text(
        0.022,
        0.903,
        "Unmodified PyTorch autograd, custom biophysical losses, and arbitrary checkpoints — zero C++ forks",
        fontsize=9.5,
        color=MUTED,
    )

    fig.subplots_adjust(left=0.175, right=0.975, top=0.822, bottom=0.125)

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
