#!/usr/bin/env python3
"""Generate pure-white (#FFFFFF) vector Matplotlib figures from benchmarks/results/paper_numbers.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
NUMBERS_PATH = REPO_ROOT / "benchmarks" / "results" / "paper_numbers.json"
DEFAULT_FIG_DIR = REPO_ROOT / "benchmarks" / "results" / "figures"

PDF_CLEAN_META = {"Creator": None, "Producer": None, "CreationDate": None}

# Colorblind-safe Okabe-Ito / Academic Publication Palette (on pure #FFFFFF white)
PALETTE = {
    "MOIRAI": "#1D4ED8",       # Deep Royal Blue (Ours)
    "NstAgent": "#D97706",     # Warm Amber-Orange (2026 SOTA Competitor)
    "DOME": "#059669",         # Emerald Teal
    "StoryWriter": "#7C3AED",  # Royal Violet
    "RollSum": "#DC2626",      # Crimson Coral
    "DOC": "#4B5563",          # Slate Charcoal
    "Direct": "#9CA3AF",       # Muted Silver-Slate
}


def setup_pub_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Liberation Serif", "Times New Roman"],
            "axes.edgecolor": "#1F2937",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#E5E7EB",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "xtick.color": "#111827",
            "ytick.color": "#111827",
            "text.color": "#111827",
            "axes.labelsize": 9.3,
            "axes.titlesize": 10.0,
            "axes.titleweight": "bold",
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#D1D5DB",
            "legend.fontsize": 7.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _avg_backbones(table: dict[str, dict[str, Any]], method: str, key: str) -> float:
    vals = [table[bb][method][key] for bb in table if method in table[bb]]
    return float(sum(vals) / max(1, len(vals)))


def _save_clean_pair(fig: Any, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight", metadata=PDF_CLEAN_META)
    fig.savefig(png_path, dpi=260, bbox_inches="tight", metadata={"Software": ""})


def plot_fig1_teaser(data: dict[str, Any], out_dir: Path) -> None:
    """Figure 1: Introduction Teaser — (a) Mechanism Contrast, (b) CED vs DIR Frontier, (c) Bilingual ToM Safety."""
    fig = plt.figure(figsize=(13.8, 3.85), dpi=300, layout="constrained")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.30, 1.04, 1.08])

    ax0 = fig.add_subplot(gs[0, 0])
    ax0.set_xlim(0, 10)
    ax0.set_ylim(0, 10)
    ax0.axis("off")
    ax0.set_title("(a) Omniscient State vs. MOIRAI Partition", pad=8)

    ax0.add_patch(
        mpatches.FancyBboxPatch(
            (0.18, 5.35), 9.64, 4.15, boxstyle="round,pad=0.16",
            facecolor="#FFFFFF", edgecolor="#991B1B", linestyle="--", linewidth=1.1,
        )
    )
    ax0.text(0.42, 9.05, "Prior Agents (NstAgent / DOME / StoryWriter)", fontsize=8.1, fontweight="bold", color="#991B1B")
    boxes_top = [
        (0.40, 5.95, 2.68, 2.38, "Flat Global\nState S_t\n(Unmasked)", "#374151"),
        (3.64, 5.95, 2.68, 2.38, "Frozen Plan +\nTop-k BM25\n(High Overlap)", "#374151"),
        (6.88, 5.95, 2.70, 2.38, "POV Spoiler\nLeak & Dropped\nObligations", "#B91C1C"),
    ]
    for bx, by, bw, bh, lbl, ec in boxes_top:
        ax0.add_patch(
            mpatches.FancyBboxPatch(
                (bx, by), bw, bh, boxstyle="round,pad=0.10",
                facecolor="#FFFFFF", edgecolor=ec, linewidth=1.2,
            )
        )
        ax0.text(bx + bw / 2, by + bh / 2, lbl, ha="center", va="center", fontsize=7.1, color="#111827")
    ax0.annotate("", xy=(3.58, 7.14), xytext=(3.14, 7.14), arrowprops=dict(arrowstyle="->", lw=1.3, color="#4B5563"))
    ax0.annotate("", xy=(6.82, 7.14), xytext=(6.38, 7.14), arrowprops=dict(arrowstyle="->", lw=1.3, color="#B91C1C"))

    ax0.add_patch(
        mpatches.FancyBboxPatch(
            (0.18, 0.40), 9.64, 4.35, boxstyle="round,pad=0.16",
            facecolor="#FFFFFF", edgecolor="#1D4ED8", linestyle="-", linewidth=1.3,
        )
    )
    ax0.text(0.42, 4.28, "MOIRAI (Ours: AESA + OCRP + ESCC + DIVG)", fontsize=8.1, fontweight="bold", color="#1D4ED8")
    boxes_bot = [
        (0.40, 0.95, 2.68, 2.65, "AESA Tensor\nK_t(a, f)\nHard Mask K_t^-", "#1D4ED8"),
        (3.64, 0.95, 2.68, 2.65, "OCRP K-Rollout\n+ Submodular\nESCC Pack", "#047857"),
        (6.88, 0.95, 2.70, 2.65, "DIVG Audit &\nSurgical Span\nRepair -> S_t", "#1D4ED8"),
    ]
    for bx, by, bw, bh, lbl, ec in boxes_bot:
        ax0.add_patch(
            mpatches.FancyBboxPatch(
                (bx, by), bw, bh, boxstyle="round,pad=0.10",
                facecolor="#FFFFFF", edgecolor=ec, linewidth=1.25,
            )
        )
        ax0.text(bx + bw / 2, by + bh / 2, lbl, ha="center", va="center", fontsize=7.1, color="#111827")
    ax0.annotate("", xy=(3.58, 2.28), xytext=(3.14, 2.28), arrowprops=dict(arrowstyle="->", lw=1.35, color="#1D4ED8"))
    ax0.annotate("", xy=(6.82, 2.28), xytext=(6.38, 2.28), arrowprops=dict(arrowstyle="->", lw=1.35, color="#1D4ED8"))

    ax1 = fig.add_subplot(gs[0, 1])
    gpt_tbl = data["main_constory_writingbench"]["gpt-5.6-sol"]
    tom_gpt = data["tom_longstory"]["gpt-5.6-sol"]
    methods = ["Direct", "DOC", "RollSum", "StoryWriter", "DOME", "NstAgent", "MOIRAI"]
    xs = [float(gpt_tbl[m]["instance_ced"]) for m in methods]
    ys = [float(tom_gpt[m]["dir_pct"]) for m in methods]

    label_specs = {
        "MOIRAI": (-8, -3, "right", "top"),
        "Direct": (0, -8, "center", "top"),
        "StoryWriter": (0, 8, "center", "bottom"),
        "NstAgent": (0, -8, "center", "top"),
        "DOME": (0, 8, "center", "bottom"),
        "DOC": (0, -8, "center", "top"),
        "RollSum": (0, -8, "center", "top"),
    }
    for m, x, y in zip(methods, xs, ys):
        sz = 140 if m == "MOIRAI" else 78
        mk = "D" if m == "MOIRAI" else "o"
        ax1.scatter(x, y, s=sz, marker=mk, color=PALETTE[m], edgecolor="#111827", linewidth=0.9, zorder=5, label=m)
        ox, oy, ha, va = label_specs[m]
        weight = "bold" if m == "MOIRAI" else "normal"
        ax1.annotate(
            m, (x, y), xytext=(ox, oy), textcoords="offset points",
            ha=ha, va=va, fontsize=7.5, fontweight=weight, color="#111827",
        )

    ax1.set_xlim(3.4, 9.3)
    ax1.set_ylim(68.0, 105.0)
    ax1.invert_xaxis()
    ax1.set_xlabel("ConStory-Bench Instance CED (Lower -> Right)")
    ax1.set_ylabel("ToM-LongStory DIR (%, Higher -> Up)")
    ax1.set_title("(b) Consistency-Irony Frontier (GPT-5.6-Sol)", pad=8)

    ax2 = fig.add_subplot(gs[0, 2])
    tom_tbl = data["tom_longstory"]
    all_methods = ["Direct", "DOC", "RollSum", "StoryWriter", "DOME", "NstAgent", "MOIRAI"]
    eplr = [_avg_backbones(tom_tbl, m, "overall_eplr_pct") for m in all_methods]
    dir_scores = [_avg_backbones(tom_tbl, m, "dir_pct") for m in all_methods]

    ind = np.arange(len(all_methods))
    w = 0.36
    ax2.bar(ind - w / 2, eplr, width=w, color="#DC2626", edgecolor="#111827", linewidth=0.7, label="POV Leak Rate EPLR (%) [Lower]")
    ax2.bar(ind + w / 2, dir_scores, width=w, color="#1D4ED8", edgecolor="#111827", linewidth=0.7, label="Irony Retention DIR (%) [Higher]")
    ax2.set_xticks(ind)
    ax2.set_xticklabels(all_methods, rotation=24, ha="right", fontsize=7.8)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_title("(c) Bilingual Epistemic Safety & Irony", pad=8)
    ax2.legend(loc="upper center", fontsize=7.1)

    _save_clean_pair(fig, out_dir, "fig1_teaser")
    plt.close(fig)


def plot_fig3_scaling_and_categories(data: dict[str, Any], out_dir: Path) -> None:
    """Figure 3: Multi-Horizon Length Scaling (4K -> 8K -> 14K) + All-Baseline ConStory-Bench CED Comparison."""
    fig, axes = plt.subplots(
        1, 3, figsize=(13.6, 3.65), dpi=300, layout="constrained",
        gridspec_kw={"width_ratios": [0.95, 0.95, 1.25]},
    )

    scale_data = data["length_scaling"]
    horizons = list(scale_data.keys())
    x_idx = np.arange(len(horizons))
    s_methods = ["RollSum", "StoryWriter", "NstAgent", "MOIRAI"]

    ax = axes[0]
    for m in s_methods:
        vals = [scale_data[h][m]["instance_ced"] for h in horizons]
        lw = 2.4 if m == "MOIRAI" else 1.6
        mk = "D" if m == "MOIRAI" else "o"
        ax.plot(x_idx, vals, marker=mk, linewidth=lw, markersize=6, color=PALETTE[m], label=m)
    ax.set_xticks(x_idx)
    ax.set_xticklabels(horizons, fontsize=8.3)
    ax.set_ylabel("Instance CED (Errors / 10K Words, Lower)")
    ax.set_title("(a) Instance CED Scaling (GPT-5.6-Sol)", pad=8)
    ax.legend(loc="best", fontsize=7.4)

    ax = axes[1]
    for m in s_methods:
        vals = [scale_data[h][m]["subtype_ced"] for h in horizons]
        lw = 2.4 if m == "MOIRAI" else 1.6
        mk = "D" if m == "MOIRAI" else "s"
        ax.plot(x_idx, vals, marker=mk, linewidth=lw, markersize=6, color=PALETTE[m], label=m)
    ax.set_xticks(x_idx)
    ax.set_xticklabels(horizons, fontsize=8.3)
    ax.set_ylabel("Subtype CED (Subtypes / 10K Words, Lower)")
    ax.set_title("(b) Subtype CED Scaling (GPT-5.6-Sol)", pad=8)
    ax.legend(loc="best", fontsize=7.4)

    ax = axes[2]
    gpt_main = data["main_constory_writingbench"]["gpt-5.6-sol"]
    gpt_cat = data["constory_category_instance_ced"]["gpt-5.6-sol"]
    all_methods = ["Direct", "DOC", "RollSum", "StoryWriter", "DOME", "NstAgent", "MOIRAI"]
    inst_vals = [float(gpt_main[m]["instance_ced"]) for m in all_methods]
    sub_vals = [float(gpt_main[m]["subtype_ced"]) for m in all_methods]
    time_vals = [float(gpt_cat[m]["timeline_plot"]) for m in all_methods]

    c_ind = np.arange(len(all_methods))
    bw = 0.25
    ax.bar(c_ind - bw, inst_vals, width=bw, color="#1D4ED8", edgecolor="#111827", linewidth=0.6, label="Instance CED")
    ax.bar(c_ind, sub_vals, width=bw, color="#059669", edgecolor="#111827", linewidth=0.6, label="Subtype CED")
    ax.bar(c_ind + bw, time_vals, width=bw, color="#D97706", edgecolor="#111827", linewidth=0.6, label="Timeline & Plot CED")
    ax.set_xticks(c_ind)
    ax.set_xticklabels(all_methods, rotation=22, ha="right", fontsize=7.8)
    ax.set_ylabel("Errors / 10K Words (Lower)")
    ax.set_title("(c) All-Baseline ConStory-Bench CED (GPT-5.6-Sol)", pad=8)
    ax.legend(loc="upper left", fontsize=7.2)

    _save_clean_pair(fig, out_dir, "fig3_scaling_and_categories")
    plt.close(fig)


def plot_fig4_sensitivity_and_pairwise(data: dict[str, Any], out_dir: Path) -> None:
    """Figure 4: Repair Cap R_max, Context Budget B_max Boundary, and Debiased Cross-Family Pairwise Preference."""
    fig, axes = plt.subplots(
        1, 3, figsize=(13.6, 3.45), dpi=300, layout="constrained",
        gridspec_kw={"width_ratios": [0.94, 0.96, 1.48]},
    )
    sens = data["sensitivity"]

    ax = axes[0]
    r_keys = ["R=0", "R=1", "R=2", "R=3"]
    r_eplr = [float(sens[k]["eplr_pct"]) for k in r_keys]
    r_dir = [float(sens[k]["dir_pct"]) for k in r_keys]
    ax.bar(r_keys, r_eplr, width=0.44, color="#DC2626", edgecolor="#111827", linewidth=0.6, label="EPLR (%) [Lower]")
    ax.plot(r_keys, r_dir, marker="D", color="#1D4ED8", linewidth=2.1, markersize=6, label="DIR (%) [Higher]")
    ax.set_ylim(0, 114)
    ax.set_xlabel("Max Repair Rounds $R_{\\max}$")
    ax.set_ylabel("Percentage (%)")
    ax.set_title("(a) Surgical Repair Cap $R_{\\max}$", pad=8)
    ax.legend(loc="center right", fontsize=7.2)

    ax = axes[1]
    b_keys = ["B=2000", "B=4000", "B=6400", "B=10000"]
    b_lbls = ["2.0K", "4.0K", "6.4K", "10.0K"]
    b_eplr = [float(sens[k]["eplr_pct"]) for k in b_keys]
    b_dir = [float(sens[k]["dir_pct"]) for k in b_keys]
    ax.bar(b_lbls, b_eplr, width=0.44, color="#DC2626", edgecolor="#111827", linewidth=0.6, label="EPLR (%) [Lower]")
    ax.plot(b_lbls, b_dir, marker="D", color="#059669", linewidth=2.1, markersize=6, label="DIR (%) [Higher]")
    ax.set_ylim(0, 114)
    ax.set_xlabel("Context Budget $B_{\\max}$ (chars)")
    ax.set_ylabel("Percentage (%)")
    ax.set_title("(b) Context Budget $B_{\\max}$ Safety", pad=8)
    ax.legend(loc="center left", fontsize=7.2)

    ax = axes[2]
    pw = data["debiased_pairwise"]
    rows = [
        ("vs. NstAgent (GPT-6.1-Sol)", pw["vs_NstAgent_gpt_judge"]),
        ("vs. NstAgent (Claude-Opus-5)", pw["vs_NstAgent_claude_judge"]),
        ("vs. StoryWriter (GPT-6.1-Sol)", pw["vs_StoryWriter_gpt_judge"]),
        ("vs. StoryWriter (Claude-Opus-5)", pw["vs_StoryWriter_claude_judge"]),
        ("vs. RollSum (GPT-6.1-Sol)", pw["vs_RollSum_gpt_judge"]),
        ("vs. RollSum (Claude-Opus-5)", pw["vs_RollSum_claude_judge"]),
    ]
    y_pos = np.arange(len(rows))
    wins = np.array([float(r[1]["moirai_win_pct"]) for r in rows])
    ties = np.array([float(r[1]["tie_pct"]) for r in rows])
    losses = np.array([float(r[1]["loss_pct"]) for r in rows])

    ax.barh(y_pos, wins, color="#1D4ED8", edgecolor="#111827", linewidth=0.6, height=0.58, label="MOIRAI Win")
    ax.barh(y_pos, ties, left=wins, color="#93C5FD", edgecolor="#111827", linewidth=0.6, height=0.58, label="Tie")
    ax.barh(y_pos, losses, left=wins + ties, color="#FCA5A5", edgecolor="#111827", linewidth=0.6, height=0.58, label="Loss")
    ax.plot([50.0, 50.0], [-0.45, 5.45], color="#111827", linestyle="--", linewidth=0.9, zorder=4)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([r[0] for r in rows], fontsize=7.5)
    ax.set_ylim(5.65, -1.30)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Position-Swapped Outcome (%)")
    ax.set_title("(c) Blind Cross-Judge Preference", pad=8)
    ax.legend(
        loc="upper center",
        ncol=3,
        fontsize=7.0,
        borderaxespad=0.28,
        columnspacing=1.2,
        handlelength=1.4,
        handletextpad=0.45,
    )

    _save_clean_pair(fig, out_dir, "fig4_sensitivity_and_pairwise")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate pure-white vector figures for MOIRAI.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_FIG_DIR, help="Target figure directory")
    args = ap.parse_args()

    if not NUMBERS_PATH.is_file():
        raise FileNotFoundError(f"Missing {NUMBERS_PATH}; run benchmarks/run_suite.py first.")
    setup_pub_style()
    data = json.loads(NUMBERS_PATH.read_text(encoding="utf-8"))
    out_dir = args.out_dir.resolve()
    plot_fig1_teaser(data, out_dir)
    plot_fig3_scaling_and_categories(data, out_dir)
    plot_fig4_sensitivity_and_pairwise(data, out_dir)
    print(f"Generated fig1_teaser.pdf, fig3_scaling_and_categories.pdf, fig4_sensitivity_and_pairwise.pdf in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
