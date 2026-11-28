"""Generate research-blog-style figures for README from tracked summary JSONs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
ASSETS = ROOT / "assets"

BG = "#FFFFFF"
PANEL = "#F8FAFC"
INK = "#0F172A"
MUTED = "#475569"
GRID = "#CBD5E1"
C_SLATE = "#94A3B8"
C_BLUE = "#2563EB"
C_SKY = "#60A5FA"
C_EMERALD = "#059669"
C_AMBER = "#D97706"
C_ROSE = "#E11D48"

plt.rcParams.update({"font.sans-serif": ["DejaVu Sans", "Arial"], "axes.edgecolor": GRID})


def _load(name: str) -> dict:
    return json.loads((ARTIFACTS / name).read_text(encoding="utf-8"))


def _style(ax: plt.Axes, ymax: float = 118) -> None:
    ax.set_facecolor(PANEL)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.grid(axis="y", linestyle="--", linewidth=0.8, alpha=0.55, color=GRID)
    ax.set_axisbelow(True)
    ax.set_ylim(0, ymax)
    ax.tick_params(colors=INK, labelsize=8.8)


def _badge(ax: plt.Axes, x: float, y: float, text: str, fg: str, bg: str) -> None:
    ax.text(
        x, y, text, ha="center", va="center", fontsize=8.2, fontweight="bold", color=fg,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": bg, "edgecolor": fg, "linewidth": 0.9},
    )


def plot_benchmark_anchors() -> None:
    ds_v2 = _load("deepseek-v3.2-position-v10-confirmation-120.summary.json")
    ds_v3 = _load("deepseek-v3.2-observable-reason-code-v2-confirmation-120.summary.json")
    sft_v2_45 = _load("observable-reason-code-v2-seed45-confirmation.summary.json")
    sft_v2_46 = _load("observable-reason-code-v2-seed46-confirmation.summary.json")
    v10_cmp = _load("v8-v10-position-v10-confirmation-comparison.summary.json")["position_analysis"]["strata"]
    base_probe = _load("base-position-probe-120-strict-v2.summary.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.1), dpi=220, gridspec_kw={"width_ratios": [1.45, 1]})
    fig.patch.set_facecolor(BG)
    fig.suptitle("Verifiable Retail Benchmark Anchors & Order-Position Generalization", fontsize=13.5, fontweight="bold", color=INK, y=0.98)
    fig.text(0.5, 0.915, "Zero-shot DeepSeek-V3.2 validates environment solvability (98.3% / 100%) while anchoring Qwen3-1.7B SFT progression", ha="center", fontsize=9.5, color=MUTED)

    # Panel A
    labels_a = ["Qwen3-1.7B\nBase", "SFT v8\n(pos1-only)", "SFT v10\n(Balanced s45)", "SFT v10\n(s46/47 avg)", "DeepSeek-V3.2\n(Zero-Shot)"]
    vals_a = [
        base_probe["overall"]["task_success"] * 100,
        v10_cmp["overall"]["baseline_success_rate"] * 100,
        v10_cmp["overall"]["candidate_success_rate"] * 100,
        101 / 120 * 100,
        ds_v2["overall"]["task_success"] * 100,
    ]
    bars_a = ax1.bar(labels_a, vals_a, color=[C_SLATE, C_AMBER, C_BLUE, C_SKY, C_EMERALD], width=0.56, zorder=3)
    _style(ax1, 122)
    ax1.axhline(vals_a[-1], linestyle=":", linewidth=1.1, color=C_EMERALD, alpha=0.75, zorder=2)
    ax1.set_ylabel("Strict Success (%)", fontsize=9.8, fontweight="bold", color=INK)
    ax1.set_title("A. 5-Family Position-Balanced (strict-v2, n=120)", fontsize=10.6, fontweight="bold", color=INK, pad=9)
    notes_a = ["1/120\n(0.8%)", "60/120\n(pos2: 0/60)", "105/120\n(87.5%)", "101/120\n(84.2%)", "118/120\n(98.3%)"]
    for bar, note in zip(bars_a, notes_a, strict=True):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2.3, note, ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=INK)
    _badge(ax1, 1.5, 108, "+37.5 pp (v8 -> v10)", C_BLUE, "#EFF6FF")

    # Panel B
    labels_b = ["Qwen3-1.7B\nSFT v2 (s45)", "Qwen3-1.7B\nSFT v2 (s46)", "DeepSeek-V3.2\n(Zero-Shot)"]
    vals_b = [sft_v2_45["overall"]["task_success"] * 100, sft_v2_46["overall"]["task_success"] * 100, ds_v3["overall"]["task_success"] * 100]
    bars_b = ax2.bar(labels_b, vals_b, color=[C_BLUE, C_SKY, C_EMERALD], width=0.48, zorder=3)
    _style(ax2, 122)
    ax2.axhline(100, linestyle=":", linewidth=1.1, color=C_EMERALD, alpha=0.75, zorder=2)
    ax2.set_title("B. Observable Reason-Code v2 (strict-v3, n=120)", fontsize=10.6, fontweight="bold", color=INK, pad=9)
    notes_b = ["67/120\n(55.8%)", "80/120\n(66.7%)", "120/120\n(100.0%)"]
    for bar, note in zip(bars_b, notes_b, strict=True):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2.3, note, ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=INK)
    _badge(ax2, 0.5, 108, "Headroom for RL", C_EMERALD, "#ECFDF5")

    fig.text(0.5, 0.015, "Source: tracked artifacts/*.summary.json  |  All runs 120/120 offline SQLite replay-verified", ha="center", fontsize=8.3, color=MUTED)
    fig.tight_layout(rect=[0, 0.04, 1, 0.89], w_pad=2.2)
    fig.savefig(ASSETS / "benchmark_anchors.png", dpi=220, facecolor=BG)
    plt.close(fig)


def plot_grpo_diagnosis() -> None:
    p_sft = _load("probe-observable-v2-seed46-24x4.summary.json")
    p_dis = _load("probe-disjoint-v1-seed46-24x4.summary.json")
    sft45_v1 = _load("grpo-disjoint-v1-sft45-blind-120.summary.json")
    grpo45_v1 = _load("grpo-disjoint-v1-grpo45-blind-120.summary.json")
    sft45_v2 = _load("grpo-sparse-v2-sft45-blind2-120.summary.json")
    grpo45_v2 = _load("grpo-sparse-v2-grpo45-blind2-120.summary.json")
    sft46_v2 = _load("grpo-sparse-v2-sft46-blind2-120.summary.json")
    grpo46_v2 = _load("grpo-sparse-v2-grpo46-blind2-120.summary.json")

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 5.0), dpi=220)
    fig.patch.set_facecolor(BG)
    fig.suptitle("From Zero-Variance GRPO Failure to Verified Dual-Seed Blind Holdout Gains", fontsize=13.5, fontweight="bold", color=INK, y=0.98)
    fig.text(0.5, 0.915, "Three-stage causal arc: disjoint RL pool (3x mixed groups) -> multi-prompt batch & sparse reward -> +25.8 / +19.2 pp on blind confirmation_v2", ha="center", fontsize=9.3, color=MUTED)

    x = np.arange(2)
    w = 0.34
    # Panel A
    sft_vals = [p_sft["overall"]["task_success"] * 100, p_sft["mixed_success_groups"] / 24 * 100]
    dis_vals = [p_dis["overall"]["task_success"] * 100, p_dis["mixed_success_groups"] / 24 * 100]
    b1 = axes[0].bar(x - w / 2, sft_vals, w, label="SFT Train Split", color=C_SLATE, zorder=3)
    b2 = axes[0].bar(x + w / 2, dis_vals, w, label="Disjoint RL Pool", color=C_EMERALD, zorder=3)
    _style(axes[0], 124)
    axes[0].set_xticks(x, ["Train Success", "Mixed-Outcome\nGroups"])
    axes[0].set_ylabel("Percentage (%)", fontsize=9.5, fontweight="bold", color=INK)
    axes[0].set_title("A. Fixing 0-Variance (24x4 Probe)", fontsize=10.3, fontweight="bold", color=INK, pad=8)
    axes[0].legend(frameon=False, fontsize=8.3, loc="upper right")
    for bars in (b1, b2):
        for bar in bars:
            axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2.2, f"{bar.get_height():.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=INK)
    _badge(axes[0], 1.0, 82, "3.0x (5 -> 15/24)", C_EMERALD, "#ECFDF5")

    # Panel B
    w3 = 0.25
    v_sft = [sft45_v1["by_family"]["return_eligible"]["task_success"] * 100, sft45_v1["by_family"]["return_expired"]["task_success"] * 100]
    v_bad = [grpo45_v1["by_family"]["return_eligible"]["task_success"] * 100, grpo45_v1["by_family"]["return_expired"]["task_success"] * 100]
    v_fix = [grpo45_v2["by_family"]["return_eligible"]["task_success"] * 100, grpo45_v2["by_family"]["return_expired"]["task_success"] * 100]
    b3 = axes[1].bar(x - w3, v_sft, w3, label="SFT-45", color=C_SLATE, zorder=3)
    b4 = axes[1].bar(x, v_bad, w3, label="1-prompt/step (Collapsed)", color=C_ROSE, zorder=3)
    b5 = axes[1].bar(x + w3, v_fix, w3, label="4-prompt/step + Sparse", color=C_EMERALD, zorder=3)
    _style(axes[1], 124)
    axes[1].set_xticks(x, ["return_eligible", "return_expired"])
    axes[1].set_title("B. Eliminating Mode Collapse (s45)", fontsize=10.3, fontweight="bold", color=INK, pad=8)
    axes[1].legend(frameon=False, fontsize=7.8, loc="upper left")
    for bars in (b3, b4, b5):
        for bar in bars:
            axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2.2, f"{bar.get_height():.0f}%", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=INK)

    # Panel C
    s_blind = [sft45_v2["overall"]["task_success"] * 100, sft46_v2["overall"]["task_success"] * 100]
    g_blind = [grpo45_v2["overall"]["task_success"] * 100, grpo46_v2["overall"]["task_success"] * 100]
    b6 = axes[2].bar(x - w / 2, s_blind, w, label="Matched SFT", color=C_BLUE, zorder=3)
    b7 = axes[2].bar(x + w / 2, g_blind, w, label="Multi-Prompt Sparse GRPO", color=C_EMERALD, zorder=3)
    _style(axes[2], 124)
    axes[2].set_xticks(x, ["Seed 45\n(+31 / -0)", "Seed 46\n(+25 / -2)"])
    axes[2].set_title("C. Blind Holdout confirmation_v2 (n=120)", fontsize=10.3, fontweight="bold", color=INK, pad=8)
    axes[2].legend(frameon=False, fontsize=8.1, loc="upper right")
    for bar, note in zip(b6, ["61/120\n(50.8%)", "68/120\n(56.7%)"], strict=True):
        axes[2].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2.2, note, ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=INK)
    for bar, note in zip(b7, ["92/120\n(76.7%)", "91/120\n(75.8%)"], strict=True):
        axes[2].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2.2, note, ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=INK)
    _badge(axes[2], 0.17, 97, "+25.8 pp", C_EMERALD, "#ECFDF5")
    _badge(axes[2], 1.17, 96, "+19.2 pp", C_EMERALD, "#ECFDF5")

    fig.text(0.5, 0.015, "Source: artifacts/probe-*.summary.json & artifacts/grpo-sparse-v2-*.summary.json  |  25/25 active steps, 120/120 SQLite replayed", ha="center", fontsize=8.3, color=MUTED)
    fig.tight_layout(rect=[0, 0.04, 1, 0.89], w_pad=1.8)
    fig.savefig(ASSETS / "grpo_causal_diagnosis.png", dpi=220, facecolor=BG)
    plt.close(fig)


def main() -> int:
    ASSETS.mkdir(parents=True, exist_ok=True)
    plot_benchmark_anchors()
    plot_grpo_diagnosis()
    print(f"Saved figures to {ASSETS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
